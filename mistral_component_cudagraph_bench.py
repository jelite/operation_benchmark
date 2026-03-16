#!/usr/bin/env python3
"""
Microbenchmark Mistral components with CUDA Graph replay + CUDA Event timing.

This is a standalone component benchmark (not full vLLM runtime path). It loads
the Mistral model via `transformers`, extracts one decoder layer, and measures:
  - transformer_layer (full decoder layer forward)
  - qkv_proj (q_proj + k_proj + v_proj)
  - attn (attention core only; no qkv/o_proj)
  - o_proj
"""

import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F


def _percentile(values: list[float], p: float) -> float:
    xs = sorted(values)
    if not xs:
        raise ValueError("empty values")
    if len(xs) == 1:
        return xs[0]
    idx = (len(xs) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(xs) - 1)
    frac = idx - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _stats_row(name: str, values_ms: list[float]) -> dict[str, float | int | str]:
    p50 = _percentile(values_ms, 0.50)
    return {
        "metric": name,
        "n": len(values_ms),
        "p25_ms": _percentile(values_ms, 0.25),
        "p50_ms": p50,
        "p75_ms": _percentile(values_ms, 0.75),
        "mean_ms": p50,
    }


def _print_stats_text(row: dict[str, float | int | str]) -> None:
    print(
        f"{row['metric']}: n={row['n']} "
        f"p25={float(row['p25_ms']):.3f}ms "
        f"p50={float(row['p50_ms']):.3f}ms "
        f"p75={float(row['p75_ms']):.3f}ms "
        f"mean={float(row['mean_ms']):.3f}ms"
    )


def _kv_dist_meta(args) -> tuple[str, float]:
    if args.kv_beta > 0:
        return "beta", float(args.kv_beta)
    if args.kv_gamma > 0:
        return "gamma", float(args.kv_gamma)
    if args.kv_delta > 0:
        return "delta", float(args.kv_delta)
    return "none", 0.0


def _append_metric_csvs(
    rows: list[dict[str, float | int | str]],
    *,
    out_dir: str,
    kv_len: int,
    kv_max_len: int,
    batch: int,
    seq_len_max: int,
    dtype: str,
    kv_dist_type: str,
    kv_dist_value: float,
) -> None:
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mean_ms",
        "batch",
        "seq_len_max",
        "kv_len",
        "kv_len_max",
        "dtype",
        "kv_dist_type",
        "kv_dist_value",
    ]
    for row in rows:
        metric = str(row["metric"])
        path = base / f"{metric}.csv"
        write_header = not path.exists() or path.stat().st_size == 0
        payload = {
            "mean_ms": float(row["mean_ms"]),
            "batch": int(batch),
            "seq_len_max": int(seq_len_max),
            "kv_len": int(kv_len),
            "kv_len_max": int(kv_max_len),
            "dtype": dtype,
            "kv_dist_type": kv_dist_type,
            "kv_dist_value": float(kv_dist_value),
        }
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(payload)


def _repeat_kv(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    # x: [B, kv_heads, S, D]
    kv_heads = x.shape[1]
    if kv_heads == num_heads:
        return x
    if num_heads % kv_heads != 0:
        raise ValueError(f"num_heads={num_heads} not divisible by kv_heads={kv_heads}")
    n_rep = num_heads // kv_heads
    return x.repeat_interleave(n_rep, dim=1)


def make_linear_samples(n: int, total: int, delta: int) -> tuple[int, ...]:
    avg = total / n
    start = int(avg - delta * (n - 1) / 2)
    if start <= 0:
        raise ValueError("delta too large for positive sequence lengths")
    samples = [start + i * delta for i in range(n)]
    if sum(samples) != total:
        raise ValueError("invalid linear sample construction")
    return tuple(samples)


def make_exponential_samples(n: int, total: int, gamma: float) -> tuple[int, ...]:
    if n <= 0 or total <= 0 or gamma <= 0:
        raise ValueError("invalid exponential sample args")
    if n == 1:
        return (total,)
    if gamma == 1.0:
        base = total // n
        rem = total - base * n
        vals = [base] * n
        for i in range(rem):
            vals[i] += 1
        return tuple(vals)
    weights = [gamma**i for i in range(n)]
    scale = total / sum(weights)
    raw = [w * scale for w in weights]
    ints = [int(math.floor(x)) for x in raw]
    diff = total - sum(ints)
    if diff > 0:
        order = sorted(range(n), key=lambda i: raw[i] - ints[i], reverse=True)
        for idx in order[:diff]:
            ints[idx] += 1
    if any(v <= 0 for v in ints):
        raise ValueError("gamma too large for positive sequence lengths")
    return tuple(ints)


def make_beta_samples(n: int, total: int, beta_percent: float) -> tuple[int, ...]:
    if n <= 0 or total <= 0:
        raise ValueError("invalid beta sample args")
    if not (0.0 < beta_percent < 100.0):
        raise ValueError("--kv-beta must be within (0, 100)")
    hot_count = max(1, int(round(n * 0.10)))
    cold_count = n - hot_count
    if cold_count <= 0:
        hot_count = n - 1
        cold_count = 1
    if n == 1:
        return (total,)
    
    hot_total = int(round(total * (beta_percent / 100.0)))
    hot_total = max(hot_count, min(total - cold_count, hot_total))
    cold_total = total - hot_total
    hot_base, hot_rem = divmod(hot_total, hot_count)
    cold_base, cold_rem = divmod(cold_total, cold_count)
    hot = [hot_base] * hot_count
    cold = [cold_base] * cold_count
    for i in range(hot_rem):
        hot[i] += 1
    for i in range(cold_rem):
        cold[i] += 1
    vals = hot + cold
    if any(v <= 0 for v in vals) or sum(vals) != total:
        raise ValueError("invalid --kv-beta distribution")
    return tuple(vals)


def build_lengths(
    batch: int,
    prompt_tokens: int,
    existing_kv: int,
    *,
    prefill: bool,
    mixed_decode_count: int,
    decode_q_len: int,
    kv_delta: int,
    kv_gamma: float,
    kv_beta: float,
    kv_custom: list[int] | None = None,
) -> tuple[list[int], list[int], str]:
    # Handle custom KV cache sizes if provided
    if kv_custom is not None:
        if len(kv_custom) != batch:
            raise ValueError(f"--kv-custom length ({len(kv_custom)}) must match batch size ({batch})")
        if any(x <= 0 for x in kv_custom):
            raise ValueError("All --kv-custom values must be positive")
        q = [max(prompt_tokens, 1)] * batch
        return q, kv_custom, "custom"
    
    if mixed_decode_count < 0 or mixed_decode_count > batch:
        raise ValueError("--mixed-decode-count must be within [0, batch]")
    use_kv_gamma = kv_gamma > 0.0
    use_kv_beta = kv_beta > 0.0
    if use_kv_gamma and kv_gamma <= 1.0:
        raise ValueError("--kv-gamma must be > 1")
    if use_kv_beta and use_kv_gamma:
        raise ValueError("--kv-beta and --kv-gamma are mutually exclusive")

    def _make_kv(count: int, base_kv: int) -> list[int]:
        total = base_kv * count
        if count == 0:
            return []
        if base_kv <= 0:
            return [1] * count
        if use_kv_beta:
            return list(make_beta_samples(count, total, kv_beta))
        if use_kv_gamma:
            return list(make_exponential_samples(count, total, kv_gamma))
        if kv_delta > 0:
            return list(make_linear_samples(count, total, kv_delta))
        return [base_kv] * count

    if mixed_decode_count > 0:
        prefill_count = batch - mixed_decode_count
        q_prefill = [max(prompt_tokens, 1)] * prefill_count
        kv_prefill = q_prefill if existing_kv <= 0 else _make_kv(prefill_count, existing_kv)
        q_decode = [max(decode_q_len, 1)] * mixed_decode_count
        kv_decode = _make_kv(mixed_decode_count, max(existing_kv, 1))
        return q_prefill + q_decode, kv_prefill + kv_decode, "mixed"

    q = [max(prompt_tokens, 1)] * batch
    if prefill:
        kv = q if existing_kv <= 0 else _make_kv(batch, existing_kv)
        return q, kv, "prefill"
    kv = _make_kv(batch, max(existing_kv, 1))
    return q, kv, "decode"


class QKVProjWrapper(torch.nn.Module):
    def __init__(self, attn: torch.nn.Module):
        super().__init__()
        self.q_proj = attn.q_proj
        self.k_proj = attn.k_proj
        self.v_proj = attn.v_proj

    def forward(self, hidden_states: torch.Tensor):
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        return q, k, v


class OProjWrapper(torch.nn.Module):
    def __init__(self, attn: torch.nn.Module):
        super().__init__()
        self.o_proj = attn.o_proj

    def forward(self, hidden_states: torch.Tensor):
        return self.o_proj(hidden_states)


class AttnCoreWrapper(torch.nn.Module):
    def __init__(self, num_heads: int, backend: str = "sdpa"):
        super().__init__()
        self.num_heads = num_heads
        self.backend = backend
        self._flashinfer = None
        self.query_lens_list: list[int] | None = None
        self.kv_lens_list: list[int] | None = None
        if backend == "flashinfer":
            import flashinfer  # type: ignore

            self._flashinfer = flashinfer

    def set_lengths(self, query_lens: Sequence[int] | None, kv_lens: Sequence[int] | None) -> None:
        self.query_lens_list = [int(x) for x in query_lens] if query_lens is not None else None
        self.kv_lens_list = [int(x) for x in kv_lens] if kv_lens is not None else None

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor,
    ):
        # q: [B, H, S, D], k/v: [B, KVH, S, D]
        if self.backend == "flashinfer":
            outs = []
            for b in range(q.shape[0]):
                q_len = self.query_lens_list[b] if self.query_lens_list is not None else q.shape[2]
                kv_len = self.kv_lens_list[b] if self.kv_lens_list is not None else k.shape[2]
                qb = q[b, :, :q_len, :].transpose(0, 1).contiguous()  # [Q, Hq, D]
                kb = k[b, :, :kv_len, :].transpose(0, 1).contiguous()  # [K, Hkv, D]
                vb = v[b, :, :kv_len, :].transpose(0, 1).contiguous()  # [K, Hkv, D]
                ob = self._flashinfer.single_prefill_with_kv_cache(
                    qb,
                    kb,
                    vb,
                    causal=True,
                    kv_layout="NHD",
                    pos_encoding_mode="NONE",
                    backend="auto",
                )
                out_pad = torch.zeros_like(q[b])
                out_pad[:, :q_len, :] = ob.transpose(0, 1).contiguous()
                outs.append(out_pad)
            return torch.stack(outs, dim=0)

        k = _repeat_kv(k, self.num_heads)
        v = _repeat_kv(v, self.num_heads)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        return out


class TransformerLayerWrapper(torch.nn.Module):
    def __init__(self, layer: torch.nn.Module, rotary_emb: torch.nn.Module):
        super().__init__()
        self.layer = layer
        self.rotary_emb = rotary_emb

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
    ):
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        return self.layer(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )


class BenchSelfAttnWrapper(torch.nn.Module):
    """Replace HF MistralAttention core with the standalone benchmark attn core."""

    def __init__(
        self,
        attn: torch.nn.Module,
        attn_core: AttnCoreWrapper,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        bench_k: torch.Tensor,
        bench_v: torch.Tensor,
    ):
        super().__init__()
        self.q_proj = attn.q_proj
        self.k_proj = attn.k_proj
        self.v_proj = attn.v_proj
        self.o_proj = attn.o_proj
        self.attn_core = attn_core
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.bench_k = bench_k
        self.bench_v = bench_v

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        bsz, seqlen, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        # Keep q/k/v projections in the layer path, but route the attention core through the same
        # standalone benchmark implementation and identical dummy KV tensors.
        _ = self.k_proj(hidden_states)
        _ = self.v_proj(hidden_states)
        attn_out = self.attn_core(q, self.bench_k, self.bench_v, attention_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        attn_out = self.o_proj(attn_out)
        return attn_out, None


@dataclass
class GraphBench:
    graph: torch.cuda.CUDAGraph
    outputs: object


def capture_graph(fn, *args) -> GraphBench:
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outputs = fn(*args)
    return GraphBench(graph=g, outputs=outputs)


def bench_graph_replay(graph: torch.cuda.CUDAGraph, iters: int, name: str) -> list[float]:

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    lat_ms: list[float] = []
    for i in range(iters):
        torch.cuda.nvtx.range_push(f"{name}/replay_iter_{i}")
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        lat_ms.append(start.elapsed_time(end))
        torch.cuda.nvtx.range_pop()
    return lat_ms


def main():
    parser = argparse.ArgumentParser(description="Mistral component CUDA graph microbenchmark")
    parser.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--layer_idx", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--batch", type=int, default=None, help="Flashinfer-style batch size override")
    parser.add_argument("--prefill", type=int, default=1, help="1=prefill-like queries, 0=decode-like")
    parser.add_argument("--decode-q-len", type=int, default=1)
    parser.add_argument("--prompt", type=int, default=None, help="Flashinfer-style prompt/query length")
    parser.add_argument("--kv", type=int, default=0, help="Existing KV length per request")
    parser.add_argument("--kv-delta", type=int, default=0)
    parser.add_argument("--kv-gamma", type=float, default=0.0)
    parser.add_argument("--kv-beta", type=float, default=0.0)
    parser.add_argument(
        "--kv-custom",
        type=str,
        default=None,
        help="Custom KV cache sizes as comma-separated list (e.g., '128,256,512'). Overrides other KV distribution options.",
    )
    parser.add_argument("--mixed-decode-count", type=int, default=0)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attn_impl", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument(
        "--attn_backend",
        choices=["sdpa", "flashinfer"],
        default="flashinfer",
        help="Backend for the standalone attn microbenchmark component",
    )
    parser.add_argument(
        "--dummy_params",
        action="store_true",
        help="Instantiate model from config with random params (no checkpoint weight load)",
    )
    parser.add_argument("--csv_output", default=None, help="Optional CSV output path")
    parser.add_argument(
        "--csv_stdout",
        action="store_true",
        help="Print final results in CSV format to stdout (instead of text summary)",
    )
    parser.add_argument(
        "--metric_csv_dir",
        default=str(Path(__file__).resolve().parent / "metric_csv"),
        help="Directory to append per-metric CSV files",
    )
    args = parser.parse_args()

    if args.device != "cuda":
        raise SystemExit("This script is intended for CUDA.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available.")

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.mistral.modeling_mistral import (
        MistralDecoderLayer,
        MistralForCausalLM,
        MistralRotaryEmbedding,
    )

    print(f"Preparing model: {args.model}")
    t0 = time.time()
    if args.dummy_params:
        cfg = AutoConfig.from_pretrained(args.model)
        cfg._attn_implementation = args.attn_impl
        # Build only what this benchmark needs: one decoder layer + rotary emb.
        layer = MistralDecoderLayer(cfg, layer_idx=args.layer_idx)
        rotary_emb = MistralRotaryEmbedding(cfg)
        layer = layer.to(dtype=dtype, device=args.device).eval()
        rotary_emb = rotary_emb.to(dtype=dtype, device=args.device).eval()
        core_model = None
        model = None
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=dtype,
            attn_implementation=args.attn_impl,
            low_cpu_mem_usage=True,
        )
        model.to(args.device)
        model.eval()
    dt = time.time() - t0
    print(f"Ready in {dt:.1f}s (dummy_params={args.dummy_params})")

    if args.dummy_params:
        assert layer is not None and rotary_emb is not None
        attn = layer.self_attn
        config_obj = cfg
    else:
        assert model is not None
        core_model = model.model
        layer = core_model.layers[args.layer_idx]
        attn = layer.self_attn
        rotary_emb = core_model.rotary_emb
        config_obj = core_model.config

    hidden_size = config_obj.hidden_size
    num_heads = config_obj.num_attention_heads
    num_kv_heads = config_obj.num_key_value_heads
    head_dim = hidden_size // num_heads
    # Parse custom KV cache sizes if provided
    kv_custom_list: list[int] | None = None
    if args.kv_custom is not None:
        try:
            kv_custom_list = [int(x.strip()) for x in args.kv_custom.split(",")]
        except ValueError as e:
            raise ValueError(f"Invalid --kv-custom format: {e}") from e
    
    if args.batch is not None or args.prompt is not None or kv_custom_list is not None:
        batch_for_layout = args.batch if args.batch is not None else args.batch_size
        if kv_custom_list is not None:
            batch_for_layout = len(kv_custom_list)
        prompt_for_layout = args.prompt if args.prompt is not None else args.seq_len
        query_lens_list, kv_lens_list, mode = build_lengths(
            batch_for_layout,
            prompt_for_layout,
            args.kv,
            prefill=bool(args.prefill),
            mixed_decode_count=args.mixed_decode_count,
            decode_q_len=args.decode_q_len,
            kv_delta=args.kv_delta,
            kv_gamma=args.kv_gamma,
            kv_beta=args.kv_beta,
            kv_custom=kv_custom_list,
        )
    else:
        mode = "uniform"
        query_lens_list = [args.seq_len] * args.batch_size
        kv_lens_list = [args.seq_len] * args.batch_size

    bsz = len(query_lens_list)
    seqlen = max(query_lens_list)
    kv_max_len = max(kv_lens_list)
    device = torch.device(args.device)

    print(
        f"Config: layer={args.layer_idx} B={bsz} S={seqlen} H={hidden_size} "
        f"num_heads={num_heads} num_kv_heads={num_kv_heads} head_dim={head_dim} "
        f"dtype={args.dtype} attn_backend={args.attn_backend} mode={mode} kv_max={kv_max_len}"
    )

    # Static inputs for graph capture.
    hidden_states = torch.randn(bsz, seqlen, hidden_size, device=device, dtype=dtype)
    position_ids = torch.arange(seqlen, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    cache_position = position_ids
    # Causal mask for SDPA path: [B, 1, S, S]
    causal = torch.triu(torch.ones(seqlen, seqlen, device=device, dtype=torch.bool), diagonal=1)
    attn_mask = torch.zeros((bsz, 1, seqlen, seqlen), device=device, dtype=dtype)
    attn_mask = attn_mask.masked_fill(causal.view(1, 1, seqlen, seqlen), torch.finfo(dtype).min)

    qkv_proj = QKVProjWrapper(attn).to(device).eval()
    o_proj = OProjWrapper(attn).to(device).eval()
    attn_core = AttnCoreWrapper(num_heads=num_heads, backend=args.attn_backend).to(device).eval()
    attn_core.set_lengths(query_lens_list, kv_lens_list)
    layer_wrap = TransformerLayerWrapper(layer, rotary_emb).to(device).eval()

    with torch.no_grad():
        # Precompute q/k/v and o_proj input shapes using real modules.
        q_lin, _, _ = qkv_proj(hidden_states)
        q = q_lin.view(bsz, seqlen, num_heads, head_dim).transpose(1, 2).contiguous()
        # Dummy KV generated from flashinfer_test-style lengths (delta/gamma/beta).
        k = torch.randn(bsz, num_kv_heads, kv_max_len, head_dim, device=device, dtype=dtype)
        v = torch.randn(bsz, num_kv_heads, kv_max_len, head_dim, device=device, dtype=dtype)
        layer.self_attn = BenchSelfAttnWrapper(
            attn,
            attn_core,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            bench_k=k,
            bench_v=v,
        ).to(device).eval()
        attn_out = attn_core(q, k, v, attn_mask)
        o_proj_in = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, hidden_size)

        # Warmup before capture (allocator/kernel init).
        for _ in range(max(args.warmup, 0)):
            _ = qkv_proj(hidden_states)
            _ = attn_core(q, k, v, attn_mask)
            _ = o_proj(o_proj_in)
            _ = layer_wrap(hidden_states, attn_mask, position_ids, cache_position)
        torch.cuda.synchronize()

        qkv_bench = capture_graph(qkv_proj, hidden_states)
        attn_bench = capture_graph(attn_core, q, k, v, attn_mask)
        oproj_bench = capture_graph(o_proj, o_proj_in)
        layer_bench = capture_graph(layer_wrap, hidden_states, attn_mask, position_ids, cache_position)
        torch.cuda.synchronize()

        qkv_ms = bench_graph_replay(qkv_bench.graph, args.iters, "qkv_proj")
        attn_ms = bench_graph_replay(attn_bench.graph, args.iters, "attn")
        oproj_ms = bench_graph_replay(oproj_bench.graph, args.iters,    "o_proj")
        layer_ms = bench_graph_replay(layer_bench.graph, args.iters, "transformer_layer")

    rows = [
        _stats_row("qkv_proj", qkv_ms),
        _stats_row("attn", attn_ms),
        _stats_row("o_proj", oproj_ms),
        _stats_row("transformer_layer", layer_ms),
    ]
    for row in rows:
        row.update(
            {
                "batch": bsz,
                "seq_len_max": seqlen,
                "kv_len_max": kv_max_len,
                "dtype": args.dtype,
                "attn_backend": args.attn_backend,
                "dummy_params": int(bool(args.dummy_params)),
                "mode": mode,
            }
        )

    if args.csv_stdout:
        fieldnames = [
            "metric",
            "n",
            "p25_ms",
            "p50_ms",
            "p75_ms",
            "mean_ms",
            "batch",
            "seq_len_max",
            "kv_len_max",
            "dtype",
            "attn_backend",
            "dummy_params",
            "mode",
        ]
        writer = csv.DictWriter(__import__("sys").stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    else:
        print("\n=== CUDA Graph Replay Timing (CUDA Event) ===")
        for row in rows:
            _print_stats_text(row)

    kv_dist_type, kv_dist_value = _kv_dist_meta(args)
    _append_metric_csvs(
        rows,
        out_dir=args.metric_csv_dir,
        kv_len=args.kv,
        kv_max_len=kv_max_len,
        batch=bsz,
        seq_len_max=seqlen,
        dtype=args.dtype,
        kv_dist_type=kv_dist_type,
        kv_dist_value=kv_dist_value,
    )
    if not args.csv_stdout:
        print(f"Appended per-metric CSVs under: {args.metric_csv_dir}")

    if args.csv_output:
        fieldnames = list(rows[0].keys())
        with open(args.csv_output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved CSV: {args.csv_output}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
