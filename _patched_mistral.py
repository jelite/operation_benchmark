# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral adaptation of the LLaMA architecture."""

import atexit
import json
import os
import time
from collections.abc import Iterable
from pathlib import Path
from threading import Lock

import torch
from torch import nn
from transformers import LlamaConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType

from .utils import AutoWeightsLoader

_TIMING_METRICS = (
    "decode_total_ms",
    "layer_ms",
    "qkv_proj_ms",
    "attention_ms",
    "o_proj_ms",
    "cgbench_layer_ms",
    "cgbench_qkv_proj_ms",
    "cgbench_attention_ms",
    "cgbench_o_proj_ms",
)
_TIMING_ENABLED = os.environ.get("VLLM_MISTRAL_TIMING_ENABLE") == "1"
_TIMING_SYNC = os.environ.get("VLLM_MISTRAL_TIMING_SYNC", "1") == "1"
_TIMING_DIR = os.environ.get("VLLM_MISTRAL_TIMING_DIR")
_TIMING_STATE: dict[str, list[float]] = {name: [] for name in _TIMING_METRICS}
_TIMING_LOCK = Lock()
_COMP_CGBENCH_ENABLED = os.environ.get("VLLM_MISTRAL_COMPONENT_CGBENCH") == "1"
_COMP_CGBENCH_DONE = False
_COMP_CGBENCH_RUNNING = False
_COMP_CGBENCH_LAYER_IDX = int(os.environ.get("VLLM_MISTRAL_COMPONENT_CGBENCH_LAYER_IDX", "0"))
_COMP_CGBENCH_WARMUP = int(os.environ.get("VLLM_MISTRAL_COMPONENT_CGBENCH_WARMUP", "5"))
_COMP_CGBENCH_ITERS = int(os.environ.get("VLLM_MISTRAL_COMPONENT_CGBENCH_ITERS", "50"))


def _timing_in_compile() -> bool:
    try:
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling"):
            return bool(torch.compiler.is_compiling())
    except Exception:
        pass
    try:
        return bool(torch._dynamo.is_compiling())  # type: ignore[attr-defined]
    except Exception:
        return False


def _timing_sync(tensor: torch.Tensor | None = None) -> None:
    if not _TIMING_ENABLED or not _TIMING_SYNC or _timing_in_compile():
        return
    try:
        if tensor is not None and getattr(tensor, "is_cuda", False):
            torch.cuda.synchronize(tensor.device)
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        # Profiling must never break model execution.
        pass


def _timing_start(tensor: torch.Tensor | None = None) -> float:
    if _timing_in_compile():
        return 0.0
    _timing_sync(tensor)
    return time.perf_counter()


def _timing_end(metric: str, start_ts: float, tensor: torch.Tensor | None = None) -> None:
    if _timing_in_compile() or start_ts == 0.0:
        return
    _timing_sync(tensor)
    try:
        elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
        with _TIMING_LOCK:
            _TIMING_STATE[metric].append(elapsed_ms)
    except Exception:
        pass


def _dump_timing_state() -> None:
    if not _TIMING_ENABLED or not _TIMING_DIR:
        return
    try:
        out_dir = Path(_TIMING_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        with _TIMING_LOCK:
            metrics = {
                name: list(values) for name, values in _TIMING_STATE.items() if values
            }
        payload = {
            "pid": os.getpid(),
            "module": __name__,
            "metrics": metrics,
        }
        out_path = out_dir / f"mistral_timing_{os.getpid()}.json"
        out_path.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


atexit.register(_dump_timing_state)


def _append_metric(metric: str, values_ms: list[float]) -> None:
    if not values_ms:
        return
    try:
        with _TIMING_LOCK:
            _TIMING_STATE[metric].extend(values_ms)
    except Exception:
        pass


def _cudagraph_bench_replay(fn, *args) -> list[float]:
    if not torch.cuda.is_available():
        return []
    graph = torch.cuda.CUDAGraph()
    # Warmup before capture.
    for _ in range(max(0, _COMP_CGBENCH_WARMUP)):
        fn(*args)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        fn(*args)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    latencies_ms: list[float] = []
    for _ in range(max(1, _COMP_CGBENCH_ITERS)):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        latencies_ms.append(float(start.elapsed_time(end)))
    return latencies_ms


def _maybe_run_component_cgbench(
    layer: "MistralDecoderLayer",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    t_cond: torch.Tensor | None,
) -> None:
    global _COMP_CGBENCH_DONE, _COMP_CGBENCH_RUNNING
    if (
        not _COMP_CGBENCH_ENABLED
        or _COMP_CGBENCH_DONE
        or _COMP_CGBENCH_RUNNING
        or _timing_in_compile()
        or getattr(layer, "layer_idx", -1) != _COMP_CGBENCH_LAYER_IDX
        or not getattr(hidden_states, "is_cuda", False)
    ):
        return

    try:
        _COMP_CGBENCH_RUNNING = True
        cuda_rng_state = None
        cpu_rng_state = None
        if torch.cuda.is_available():
            try:
                cpu_rng_state = torch.random.get_rng_state()
                cuda_rng_state = torch.cuda.get_rng_state(hidden_states.device)
            except Exception:
                cpu_rng_state = None
                cuda_rng_state = None

        # Reproduce the layer's normalized hidden states exactly before self-attn.
        if residual is None:
            residual0 = hidden_states
            hs_norm = layer.input_layernorm(hidden_states)
        else:
            hs_norm, residual0 = layer.input_layernorm(hidden_states, residual)

        self_attn = layer.self_attn

        def _qkv_only(x: torch.Tensor):
            return self_attn.qkv_proj(x)

        qkv, _ = _qkv_only(hs_norm)
        q, k, v = qkv.split([self_attn.q_size, self_attn.kv_size, self_attn.kv_size], dim=-1)
        q, k = self_attn.rotary_emb(positions, q, k)
        if getattr(self_attn, "do_llama_4_scaling", False):
            attn_scale = self_attn._get_llama_4_attn_scale(positions)
            q = (q * attn_scale).to(q.dtype)

        def _attn_only(q_: torch.Tensor, k_: torch.Tensor, v_: torch.Tensor):
            return self_attn.attn(q_, k_, v_)

        attn_out = _attn_only(q, k, v)

        def _oproj_only(x: torch.Tensor):
            return self_attn.o_proj(x)

        def _layer_only(
            p: torch.Tensor,
            hs: torch.Tensor,
            res: torch.Tensor | None,
            tc: torch.Tensor | None,
        ):
            # Re-enter forward, but guard prevents recursive benchmarking.
            return layer.forward(p, hs, res, tc)

        qkv_ms = _cudagraph_bench_replay(_qkv_only, hs_norm)
        attn_ms = _cudagraph_bench_replay(_attn_only, q, k, v)
        oproj_ms = _cudagraph_bench_replay(_oproj_only, attn_out)
        layer_ms = _cudagraph_bench_replay(_layer_only, positions, hidden_states, residual, t_cond)

        _append_metric("cgbench_qkv_proj_ms", qkv_ms)
        _append_metric("cgbench_attention_ms", attn_ms)
        _append_metric("cgbench_o_proj_ms", oproj_ms)
        _append_metric("cgbench_layer_ms", layer_ms)
        _COMP_CGBENCH_DONE = True
    except Exception:
        # Keep inference alive if benchmark capture fails.
        pass
    finally:
        try:
            if cpu_rng_state is not None:
                torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, device=hidden_states.device)
        except Exception:
            pass
        _COMP_CGBENCH_RUNNING = False


class MistralMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        bias: bool = False,
        gate_up_proj_bias: bool | None = None,
        prefix: str = "",
        reduce_results: bool = True,
        disable_tp: bool = False,
    ) -> None:
        super().__init__()
        gate_up_proj_bias = bias if gate_up_proj_bias is None else gate_up_proj_bias
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size] * 2,
            bias=gate_up_proj_bias,
            quant_config=quant_config,
            disable_tp=disable_tp,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=bias,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=disable_tp,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()

    def forward(self, x):
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


class MistralAttention(LlamaAttention):
    def __init__(
        self,
        config: LlamaConfig,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position_embeddings: int = 8192,
        quant_config: QuantizationConfig | None = None,
        bias: bool = False,
        bias_o_proj: bool = False,
        cache_config: CacheConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
    ) -> None:
        super().__init__(
            config=config,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            bias=bias,
            bias_o_proj=bias_o_proj,
            cache_config=cache_config,
            prefix=prefix,
            attn_type=attn_type,
        )

        llama_4_scaling_config: dict[str, int | float | str] | None = getattr(
            config, "llama_4_scaling", None
        )
        self.do_llama_4_scaling = llama_4_scaling_config is not None
        if self.do_llama_4_scaling:
            assert llama_4_scaling_config is not None
            self.llama_4_scaling_original_max_position_embeddings = (
                llama_4_scaling_config["original_max_position_embeddings"]
            )
            self.llama_4_scaling_beta = llama_4_scaling_config["beta"]

    def _get_llama_4_attn_scale(self, positions: torch.Tensor) -> torch.Tensor:
        # Llama4 scaling
        scaling = 1 + self.llama_4_scaling_beta * torch.log(
            1
            + torch.floor(
                positions / self.llama_4_scaling_original_max_position_embeddings
            )
        )
        # Broadcast over head_dim
        return scaling.unsqueeze(-1)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv_t0 = _timing_start(hidden_states) if _TIMING_ENABLED else 0.0
        qkv, _ = self.qkv_proj(hidden_states)
        if _TIMING_ENABLED:
            _timing_end("qkv_proj_ms", qkv_t0, qkv)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        if self.do_llama_4_scaling:
            attn_scale = self._get_llama_4_attn_scale(positions)
            q = (q * attn_scale).to(q.dtype)
        attn_t0 = _timing_start(q) if _TIMING_ENABLED else 0.0
        attn_output = self.attn(q, k, v)
        if _TIMING_ENABLED:
            _timing_end("attention_ms", attn_t0, attn_output)
        oproj_t0 = _timing_start(attn_output) if _TIMING_ENABLED else 0.0
        output, _ = self.o_proj(attn_output)
        if _TIMING_ENABLED:
            _timing_end("o_proj_ms", oproj_t0, output)
        return output


class MistralDecoderLayer(LlamaDecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        config: LlamaConfig | None = None,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            config=config,
            attn_layer_type=MistralAttention,
        )

        self.layer_idx = int(prefix.split(sep=".")[-1])
        quant_config = self.get_quant_config(vllm_config)
        config = config or vllm_config.model_config.hf_config

        do_fusion = getattr(
            quant_config, "enable_quantization_scaling_fusion", False
        ) and vllm_config.cache_config.cache_dtype.startswith("fp8")
        if do_fusion:
            self.input_layernorm.quant_scaling_from = self.self_attn.qkv_proj
            self.post_attention_layernorm.quant_scaling_from = self.mlp.gate_up_proj

        if getattr(config, "ada_rms_norm_t_cond", False):
            self.ada_rms_norm_t_cond = nn.Sequential(
                ColumnParallelLinear(
                    input_size=config.hidden_size,
                    output_size=config.ada_rms_norm_t_cond_dim,
                    bias=False,
                    return_bias=False,
                ),
                nn.GELU(),
                RowParallelLinear(
                    input_size=config.ada_rms_norm_t_cond_dim,
                    output_size=config.hidden_size,
                    bias=False,
                    return_bias=False,
                ),
            )
        else:
            self.ada_rms_norm_t_cond = None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        t_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _maybe_run_component_cgbench(self, positions, hidden_states, residual, t_cond)
        layer_t0 = _timing_start(hidden_states) if _TIMING_ENABLED else 0.0
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        if self.ada_rms_norm_t_cond is not None:
            assert t_cond is not None
            hidden_states = hidden_states * (1 + self.ada_rms_norm_t_cond(t_cond))

        hidden_states = self.mlp(hidden_states)
        if _TIMING_ENABLED:
            _timing_end("layer_ms", layer_t0, hidden_states)
        return hidden_states, residual


@support_torch_compile
class MistralModel(LlamaModel):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = MistralDecoderLayer,
    ):
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=layer_type)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        t_cond: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        total_t0 = _timing_start(inputs_embeds if inputs_embeds is not None else positions) if _TIMING_ENABLED else 0.0
        output = super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds, t_cond=t_cond
        )
        if _TIMING_ENABLED:
            tensor_hint = None
            if isinstance(output, torch.Tensor):
                tensor_hint = output
            _timing_end("decode_total_ms", total_t0, tensor_hint)
        return output


class MistralForCausalLM(LlamaForCausalLM):
    # Mistral: We don't support LoRA on the embedding layers.
    embedding_modules: dict[str, str] = {}

    # Mistral/Llama models can also be loaded with --load-format mistral
    # from consolidated.safetensors checkpoints
    mistral_mapping = {
        "layers": "model.layers",
        "attention": "self_attn",
        "qscale_act": "input_scale",
        "qscale_weight": "weight_scale",
        "kv_fake_quantizer.qscale_act": "kv_scale",
        "q_fake_quantizer.qscale_act": "attn.q_scale",
        "k_fake_quantizer.qscale_act": "k_scale",
        "v_fake_quantizer.qscale_act": "v_scale",
        "wq": "q_proj",
        "wk": "k_proj",
        "wv": "v_proj",
        "wo": "o_proj",
        "attention_norm": "input_layernorm",
        "feed_forward": "mlp",
        "w1": "gate_proj",
        "w2": "down_proj",
        "w3": "up_proj",
        "ffn_norm": "post_attention_layernorm",
        "tok_embeddings": "model.embed_tokens",
        "output": "lm_head",
        "norm": "model.norm",
    }

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = MistralDecoderLayer,
    ):
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=layer_type)

    def _init_model(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = MistralDecoderLayer,
    ):
        return MistralModel(
            vllm_config=vllm_config, prefix=prefix, layer_type=layer_type
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
        )
        return loader.load_weights(
            self.maybe_remap_mistral(name, loaded_weight)
            for name, loaded_weight in weights
        )

    def maybe_remap_mistral(
        self,
        name: str,
        loaded_weight: torch.Tensor,
    ) -> tuple[str, torch.Tensor]:
        def permute(w: torch.Tensor, n_heads: int, attn_out: int):
            attn_in = self.config.head_dim * n_heads

            return (
                w.view(n_heads, attn_in // n_heads // 2, 2, attn_out)
                .transpose(1, 2)
                .reshape(attn_in, attn_out)
            )

        mapping = self.mistral_mapping
        modules = name.split(".")

        # rotary embeds should be sliced
        # If using quantized model in mistral format,
        # quantization scales (qscale_weight) also need to be sliced
        if "wk" in modules and modules[-1] == "weight":
            loaded_weight = permute(
                loaded_weight, self.config.num_key_value_heads, self.config.hidden_size
            )
        elif (
            "wk" in modules
            and modules[-1] == "qscale_weight"
            and loaded_weight.numel() > 1
        ):
            loaded_weight = permute(loaded_weight, self.config.num_key_value_heads, 1)
        elif "wq" in modules and modules[-1] == "weight":
            loaded_weight = permute(
                loaded_weight, self.config.num_attention_heads, self.config.hidden_size
            )
        elif (
            "wq" in modules
            and modules[-1] == "qscale_weight"
            and loaded_weight.numel() > 1
        ):
            loaded_weight = permute(loaded_weight, self.config.num_attention_heads, 1)

        num_modules = len(modules)
        for i in range(num_modules):
            item = modules[i]
            next_item = modules[i + 1] if i < num_modules - 1 else None

            combined_item = f"{item}.{next_item}" if next_item is not None else None

            if combined_item in mapping:
                name = name.replace(combined_item, mapping[combined_item])
            elif item in mapping and mapping[item] not in name:
                name = name.replace(item, mapping[item])

        return name, loaded_weight
