#!/usr/bin/env python3
"""QKV -> FlashInfer paged attention -> O-projection timing driver."""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from typing import Sequence

import torch

# Avoid permission issues on environments where $HOME is read-only for flashinfer cache.
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", "/tmp")
import flashinfer  # noqa: E402
from flashinfer.attention import BatchAttention  # noqa: E402


MISTRAL_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
MISTRAL_NUM_Q_HEADS = 32
MISTRAL_NUM_KV_HEADS = 8
MISTRAL_HEAD_DIM = 128
MISTRAL_HIDDEN_SIZE = MISTRAL_NUM_Q_HEADS * MISTRAL_HEAD_DIM
MISTRAL_BLOCK_SIZE = 16


def summary(tag: str, durations_ms: list[float]) -> str:
    durations_ms_wo_outliner = durations_ms[3:]
    return (
        f"{tag}: avg={sum(durations_ms_wo_outliner) / len(durations_ms_wo_outliner):.3f} ms, "
        f"min={min(durations_ms_wo_outliner):.3f} ms, max={max(durations_ms_wo_outliner):.3f} ms"
    )


def make_linear_samples(n: int, total: int, delta: int) -> tuple[int, ...]:
    avg = total / n
    start = int(avg - delta * (n - 1) / 2)
    if start <= 0:
        raise ValueError("delta too large for positive sequence lengths")
    samples = [start + i * delta for i in range(n)]
    assert sum(samples) == total
    return tuple(samples)


def make_exponential_samples(n: int, total: int, gamma: float) -> tuple[int, ...]:
    if n <= 0:
        raise ValueError("n must be > 0")
    if total <= 0:
        raise ValueError("total must be > 0")
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    if n == 1:
        return (total,)
    if gamma == 1.0:
        base = total // n
        remainder = total - base * n
        samples = [base] * n
        for i in range(remainder):
            samples[i] += 1
        return tuple(samples)

    weights = [gamma**i for i in range(n)]
    scale = total / sum(weights)
    raw = [w * scale for w in weights]
    ints = [int(math.floor(value)) for value in raw]
    diff = total - sum(ints)
    if diff < 0:
        raise ValueError("internal error while building exponential samples")
    if diff:
        order = sorted(range(n), key=lambda i: raw[i] - ints[i], reverse=True)
        for idx in order[:diff]:
            ints[idx] += 1
    if any(value <= 0 for value in ints):
        raise ValueError("gamma too large for positive sequence lengths")
    return tuple(ints)


def make_beta_samples(n: int, total: int, beta_percent: float) -> tuple[int, ...]:
    """10% of requests own beta% of total KV, remaining 90% own the rest."""
    if n <= 0:
        raise ValueError("n must be > 0")
    if total <= 0:
        raise ValueError("total must be > 0")
    if not (0.0 < beta_percent < 100.0):
        raise ValueError("--kv-beta must be within (0, 100)")

    if n == 1:
        return (total,)
    
    hot_count = max(1, int(round(n * 0.10)))
    cold_count = n - hot_count
    if cold_count <= 0:
        hot_count = n - 1
        cold_count = 1

    hot_total = int(round(total * (beta_percent / 100.0)))
    hot_total = max(hot_count, min(total - cold_count, hot_total))
    cold_total = total - hot_total

    hot_base, hot_rem = divmod(hot_total, hot_count)
    cold_base, cold_rem = divmod(cold_total, cold_count)

    hot_vals = [hot_base] * hot_count
    cold_vals = [cold_base] * cold_count
    for i in range(hot_rem):
        hot_vals[i] += 1
    for i in range(cold_rem):
        cold_vals[i] += 1

    vals = hot_vals + cold_vals
    if any(v <= 0 for v in vals):
        raise ValueError("invalid --kv-beta distribution produces non-positive KV lengths")
    if sum(vals) != total:
        raise ValueError("internal error while building beta samples")
    return tuple(vals)


@dataclass(frozen=True)
class BatchLayout:
    batch_size: int
    block_size: int
    query_lens: list[int]
    kv_lens: list[int]
    total_q_tokens: int
    total_kv_tokens: int
    max_query_len: int
    max_kv_len: int
    max_blocks_per_seq: int
    num_blocks_total: int

    @classmethod
    def build(
        cls,
        query_lens: Sequence[int],
        kv_lens: Sequence[int],
        block_size: int,
    ) -> "BatchLayout":
        if len(query_lens) != len(kv_lens):
            raise ValueError("query_lens and kv_lens must have identical batch size")
        batch_size = len(query_lens)
        if batch_size == 0:
            raise ValueError("batch size must be > 0")
        total_q = int(sum(query_lens))
        total_kv = int(sum(kv_lens))
        max_q = int(max(query_lens, default=0))
        max_kv = int(max(kv_lens, default=0))
        max_blocks = max(1, math.ceil(max(max_kv, 1) / block_size))
        num_blocks_total = batch_size * max_blocks
        return cls(
            batch_size=batch_size,
            block_size=block_size,
            query_lens=[int(x) for x in query_lens],
            kv_lens=[int(x) for x in kv_lens],
            total_q_tokens=total_q,
            total_kv_tokens=total_kv,
            max_query_len=max_q,
            max_kv_len=max(max_kv, 1),
            max_blocks_per_seq=max_blocks,
            num_blocks_total=num_blocks_total,
        )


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
) -> tuple[list[int], list[int], str]:
    if mixed_decode_count < 0 or mixed_decode_count > batch:
        raise ValueError("--mixed-decode-count must be within [0, batch]")
    if decode_q_len <= 0:
        raise ValueError("--decode-q-len must be > 0")
    if kv_delta < 0:
        raise ValueError("--kv-delta must be >= 0")
    if kv_gamma < 0:
        raise ValueError("--kv-gamma must be >= 0")
    if kv_beta < 0:
        raise ValueError("--kv-beta must be >= 0")
    use_kv_gamma = kv_gamma > 0.0
    use_kv_beta = kv_beta > 0.0
    if use_kv_gamma and kv_gamma <= 1.0:
        raise ValueError("--kv-gamma must be > 1 to create exponential spacing")
    if use_kv_beta and use_kv_gamma:
        raise ValueError("--kv-beta and --kv-gamma are mutually exclusive")

    if mixed_decode_count > 0:
        prefill_count = batch - mixed_decode_count
        if prefill_count > 0:
            query_prefill = [max(prompt_tokens, 1)] * prefill_count
            if existing_kv <= 0:
                kv_prefill = query_prefill
            elif use_kv_beta:
                kv_prefill = list(make_beta_samples(prefill_count, existing_kv * prefill_count, kv_beta))
            elif use_kv_gamma:
                kv_prefill = list(
                    make_exponential_samples(prefill_count, existing_kv * prefill_count, kv_gamma)
                )
            elif kv_delta > 0:
                kv_prefill = list(
                    make_linear_samples(prefill_count, existing_kv * prefill_count, kv_delta)
                )
            else:
                kv_prefill = [existing_kv] * prefill_count
        else:
            query_prefill = []
            kv_prefill = []
        query_decode = [decode_q_len] * mixed_decode_count
        decode_kv = max(existing_kv, 1)
        if use_kv_beta:
            kv_decode = list(make_beta_samples(mixed_decode_count, decode_kv * mixed_decode_count, kv_beta))
        elif use_kv_gamma:
            kv_decode = list(
                make_exponential_samples(mixed_decode_count, decode_kv * mixed_decode_count, kv_gamma)
            )
        elif kv_delta > 0:
            kv_decode = list(make_linear_samples(mixed_decode_count, decode_kv * mixed_decode_count, kv_delta))
        else:
            kv_decode = [decode_kv] * mixed_decode_count
        return query_prefill + query_decode, kv_prefill + kv_decode, "mixed"

    query_lens = [max(prompt_tokens, 1)] * batch
    if prefill:
        if existing_kv <= 0:
            kv_lens = query_lens
        elif use_kv_beta:
            kv_lens = list(make_beta_samples(batch, existing_kv * batch, kv_beta))
        elif use_kv_gamma:
            kv_lens = list(make_exponential_samples(batch, existing_kv * batch, kv_gamma))
        elif kv_delta > 0:
            kv_lens = list(make_linear_samples(batch, existing_kv * batch, kv_delta))
        else:
            kv_lens = [existing_kv] * batch
        return query_lens, kv_lens, "prefill"

    decode_kv = max(existing_kv, 1)
    if use_kv_beta:
        kv_lens = list(make_beta_samples(batch, decode_kv * batch, kv_beta))
    elif use_kv_gamma:
        kv_lens = list(make_exponential_samples(batch, decode_kv * batch, kv_gamma))
    elif kv_delta > 0:
        kv_lens = list(make_linear_samples(batch, decode_kv * batch, kv_delta))
    else:
        kv_lens = [decode_kv] * batch
    return query_lens, kv_lens, "decode"


class MistralFlashInferPipeline:
    def __init__(
        self,
        layout: BatchLayout,
        dtype: torch.dtype,
        *,
        kv_cache_init: str,
        num_colocated_ctas: int,
        wrapper_kind: str,
        holistic_workspace_mb: int,
        enable_profiler: bool,
        profiler_buffer_entries: int,
        split_short_long: bool,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required for flashinfer benchmark")
        self.layout = layout
        self.dtype = dtype
        self.device = torch.device("cuda")
        self.kv_cache_init = kv_cache_init
        self.num_colocated_ctas = num_colocated_ctas
        self.wrapper_kind = wrapper_kind
        self.holistic_workspace_mb = holistic_workspace_mb
        self.enable_profiler = enable_profiler
        self.profiler_buffer_entries = profiler_buffer_entries
        self.split_short_long = split_short_long
        self.softmax_scale = 1.0 / math.sqrt(MISTRAL_HEAD_DIM)
        self._init_buffers()
        self._build_flashinfer_wrapper()

    def _init_buffers(self) -> None:
        hidden = MISTRAL_HIDDEN_SIZE
        q_out = MISTRAL_NUM_Q_HEADS * MISTRAL_HEAD_DIM
        kv_out = MISTRAL_NUM_KV_HEADS * MISTRAL_HEAD_DIM
        qkv_out = q_out + 2 * kv_out
        total_heads = MISTRAL_NUM_Q_HEADS + 2 * MISTRAL_NUM_KV_HEADS
        device = self.device
        dtype = self.dtype

        self.hidden_q = torch.randn(self.layout.total_q_tokens, hidden, dtype=dtype, device=device)
        self.qkv_weight = torch.randn(qkv_out, hidden, dtype=dtype, device=device)
        self.o_weight = torch.randn(hidden, hidden, dtype=dtype, device=device)

        self.qkv_flat = torch.empty(self.layout.total_q_tokens, qkv_out, dtype=dtype, device=device)
        self.qkv_tokens = self.qkv_flat.view(self.layout.total_q_tokens, total_heads, MISTRAL_HEAD_DIM)
        self.q_tensor = self.qkv_tokens[:, :MISTRAL_NUM_Q_HEADS, :]

        self.kv_cache = torch.zeros(
            (
                self.layout.num_blocks_total,
                2,
                self.layout.block_size,
                MISTRAL_NUM_KV_HEADS,
                MISTRAL_HEAD_DIM,
            ),
            dtype=dtype,
            device=device,
        )
        if self.kv_cache_init == "random":
            self.kv_cache.normal_()
        elif self.kv_cache_init != "zero":
            raise ValueError(f"Unsupported kv_cache_init mode: {self.kv_cache_init}")

        self.attn_out = torch.empty(
            self.layout.total_q_tokens,
            MISTRAL_NUM_Q_HEADS,
            MISTRAL_HEAD_DIM,
            dtype=dtype,
            device=device,
        )
        self.attn_lse = torch.empty(
            self.layout.total_q_tokens,
            MISTRAL_NUM_Q_HEADS,
            dtype=torch.float32,
            device=device,
        )
        self.o_proj_out = torch.empty(self.layout.total_q_tokens, MISTRAL_HIDDEN_SIZE, dtype=dtype, device=device)
        self.decode_attn_out = torch.empty(
            self.layout.batch_size,
            MISTRAL_NUM_Q_HEADS,
            MISTRAL_HEAD_DIM,
            dtype=dtype,
            device=device,
        )
        self.decode_o_proj_out = torch.empty(
            self.layout.batch_size,
            MISTRAL_HIDDEN_SIZE,
            dtype=dtype,
            device=device,
        )
        if self.enable_profiler:
            self.profiler_buffer = torch.zeros(
                self.profiler_buffer_entries,
                dtype=torch.uint64,
                device=device,
            )
        else:
            self.profiler_buffer = None

    def _build_flashinfer_wrapper(self) -> None:
        batch = self.layout.batch_size
        block_size = self.layout.block_size

        block_table = (
            torch.arange(self.layout.max_blocks_per_seq, dtype=torch.int32)
            .unsqueeze(0)
            .repeat(batch, 1)
        )
        block_table += (
            torch.arange(batch, dtype=torch.int32).unsqueeze(1) * self.layout.max_blocks_per_seq
        )
        self.block_table = block_table

        qo_indptr = [0]
        kv_indptr = [0]
        kv_indices = []
        kv_last_page_lens = []
        for i in range(batch):
            q_len = int(self.layout.query_lens[i])
            kv_len = int(self.layout.kv_lens[i])
            num_blocks = (kv_len + block_size - 1) // block_size
            kv_indices.extend(self.block_table[i, :num_blocks].tolist())
            kv_indptr.append(kv_indptr[-1] + num_blocks)
            qo_indptr.append(qo_indptr[-1] + q_len)
            last_page = kv_len % block_size
            kv_last_page_lens.append(last_page if last_page != 0 else block_size)

        self.qo_indptr = torch.tensor(qo_indptr, dtype=torch.int32)
        self.kv_indptr = torch.tensor(kv_indptr, dtype=torch.int32)
        self.kv_indices = torch.tensor(kv_indices, dtype=torch.int32)
        self.kv_last_page_lens = torch.tensor(kv_last_page_lens, dtype=torch.int32)
        self.decode_query_indices = torch.tensor(qo_indptr[:-1], dtype=torch.int64, device=self.device)

        self.workspace_buffer = torch.empty(128 * 1024 * 1024, dtype=torch.int8, device=self.device)
        if self.wrapper_kind == "holistic":
            self.wrapper = BatchAttention(kv_layout="NHD", device=str(self.device))
            self.wrapper.float_workspace_buffer = torch.empty(
                int(self.holistic_workspace_mb) * 1024 * 1024,
                dtype=torch.uint8,
                device=self.device,
            )
            kv_lens_arr = torch.tensor(self.layout.kv_lens, dtype=torch.int32, device=self.device)
            self.wrapper.plan(
                self.qo_indptr.to(self.device),
                self.kv_indptr.to(self.device),
                self.kv_indices.to(self.device),
                kv_lens_arr,
                MISTRAL_NUM_Q_HEADS,
                MISTRAL_NUM_KV_HEADS,
                MISTRAL_HEAD_DIM,
                MISTRAL_HEAD_DIM,
                block_size,
                causal=False,
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
                use_profiler=self.enable_profiler,
            )
            if self.split_short_long:
                self._build_split_wrappers()
        elif self.wrapper_kind == "decode":
            self.wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self.workspace_buffer,
                "NHD",
                use_tensor_cores=True,
            )
            self.wrapper.plan(
                self.kv_indptr,
                self.kv_indices,
                self.kv_last_page_lens,
                MISTRAL_NUM_Q_HEADS,
                MISTRAL_NUM_KV_HEADS,
                MISTRAL_HEAD_DIM,
                block_size,
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
            )
        else:
            self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace_buffer,
                "NHD",
                backend="fa2",
            )
            self.wrapper.plan(
                self.qo_indptr,
                self.kv_indptr,
                self.kv_indices,
                self.kv_last_page_lens,
                MISTRAL_NUM_Q_HEADS,
                MISTRAL_NUM_KV_HEADS,
                MISTRAL_HEAD_DIM,
                block_size,
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
            )
        if self.wrapper_kind != "holistic":
            self._force_persistent_cta_plan()

    def _build_split_wrappers(self) -> None:
        avg_kv_len = sum(self.layout.kv_lens) / max(len(self.layout.kv_lens), 1)
        self.short_seq_ids = [i for i, kv_len in enumerate(self.layout.kv_lens) if kv_len <= avg_kv_len]
        self.long_seq_ids = [i for i, kv_len in enumerate(self.layout.kv_lens) if kv_len > avg_kv_len]
        if not self.short_seq_ids or not self.long_seq_ids:
            # Keep mode enabled but effectively bypass split path if one group is empty.
            self.short_seq_ids = list(range(self.layout.batch_size))
            self.long_seq_ids = []

        (
            self.short_token_indices,
            self.short_qo_indptr,
            self.short_kv_indptr,
            self.short_kv_indices,
            self.short_kv_lens,
        ) = self._build_subset_plan_inputs(self.short_seq_ids)
        (
            self.long_token_indices,
            self.long_qo_indptr,
            self.long_kv_indptr,
            self.long_kv_indices,
            self.long_kv_lens,
        ) = self._build_subset_plan_inputs(self.long_seq_ids)

        self.short_wrapper = None
        self.long_wrapper = None

        if len(self.short_seq_ids) > 0:
            self.short_wrapper = BatchAttention(kv_layout="NHD", device=str(self.device))
            self.short_wrapper.float_workspace_buffer = torch.empty(
                int(self.holistic_workspace_mb) * 1024 * 1024,
                dtype=torch.uint8,
                device=self.device,
            )
            self.short_wrapper.plan(
                self.short_qo_indptr,
                self.short_kv_indptr,
                self.short_kv_indices,
                self.short_kv_lens,
                MISTRAL_NUM_Q_HEADS,
                MISTRAL_NUM_KV_HEADS,
                MISTRAL_HEAD_DIM,
                MISTRAL_HEAD_DIM,
                self.layout.block_size,
                causal=False,
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
                use_profiler=False,
            )
            self.short_attn_out = torch.empty(
                int(self.short_token_indices.numel()),
                MISTRAL_NUM_Q_HEADS,
                MISTRAL_HEAD_DIM,
                dtype=self.dtype,
                device=self.device,
            )
            self.short_attn_lse = torch.empty(
                int(self.short_token_indices.numel()),
                MISTRAL_NUM_Q_HEADS,
                dtype=torch.float32,
                device=self.device,
            )
            self.short_q_tensor = torch.empty_like(self.short_attn_out)
            self.short_o_proj_out = torch.empty(
                int(self.short_token_indices.numel()),
                MISTRAL_HIDDEN_SIZE,
                dtype=self.dtype,
                device=self.device,
            )
        else:
            self.short_attn_out = None
            self.short_attn_lse = None
            self.short_q_tensor = None
            self.short_o_proj_out = None

        if len(self.long_seq_ids) > 0:
            self.long_wrapper = BatchAttention(kv_layout="NHD", device=str(self.device))
            self.long_wrapper.float_workspace_buffer = torch.empty(
                int(self.holistic_workspace_mb) * 1024 * 1024,
                dtype=torch.uint8,
                device=self.device,
            )
            self.long_wrapper.plan(
                self.long_qo_indptr,
                self.long_kv_indptr,
                self.long_kv_indices,
                self.long_kv_lens,
                MISTRAL_NUM_Q_HEADS,
                MISTRAL_NUM_KV_HEADS,
                MISTRAL_HEAD_DIM,
                MISTRAL_HEAD_DIM,
                self.layout.block_size,
                causal=False,
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
                use_profiler=False,
            )
            self.long_attn_out = torch.empty(
                int(self.long_token_indices.numel()),
                MISTRAL_NUM_Q_HEADS,
                MISTRAL_HEAD_DIM,
                dtype=self.dtype,
                device=self.device,
            )
            self.long_attn_lse = torch.empty(
                int(self.long_token_indices.numel()),
                MISTRAL_NUM_Q_HEADS,
                dtype=torch.float32,
                device=self.device,
            )
            self.long_q_tensor = torch.empty_like(self.long_attn_out)
            self.long_o_proj_out = torch.empty(
                int(self.long_token_indices.numel()),
                MISTRAL_HIDDEN_SIZE,
                dtype=self.dtype,
                device=self.device,
            )
        else:
            self.long_attn_out = None
            self.long_attn_lse = None
            self.long_q_tensor = None
            self.long_o_proj_out = None

        print(
            f"split_short_long: avg_kv={avg_kv_len:.2f} short_seqs={len(self.short_seq_ids)} "
            f"long_seqs={len(self.long_seq_ids)} short_tokens={int(self.short_token_indices.numel())} "
            f"long_tokens={int(self.long_token_indices.numel())}"
        )

    def _build_subset_plan_inputs(self, seq_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        token_indices: list[int] = []
        qo_indptr = [0]
        kv_indptr = [0]
        kv_indices: list[int] = []
        kv_lens: list[int] = []
        for seq_id in seq_ids:
            q_start = int(self.qo_indptr[seq_id].item())
            q_end = int(self.qo_indptr[seq_id + 1].item())
            q_len = q_end - q_start
            token_indices.extend(range(q_start, q_end))
            qo_indptr.append(qo_indptr[-1] + q_len)
            kv_len = int(self.layout.kv_lens[seq_id])
            kv_lens.append(kv_len)
            num_blocks = (kv_len + self.layout.block_size - 1) // self.layout.block_size
            kv_indices.extend(self.block_table[seq_id, :num_blocks].tolist())
            kv_indptr.append(kv_indptr[-1] + num_blocks)
        return (
            torch.tensor(token_indices, dtype=torch.int64, device=self.device),
            torch.tensor(qo_indptr, dtype=torch.int32, device=self.device),
            torch.tensor(kv_indptr, dtype=torch.int32, device=self.device),
            torch.tensor(kv_indices, dtype=torch.int32, device=self.device),
            torch.tensor(kv_lens, dtype=torch.int32, device=self.device),
        )

    def _force_persistent_cta_plan(self) -> None:
        if self.num_colocated_ctas <= 0:
            return
        if self.wrapper._cached_module is None:
            raise RuntimeError("flashinfer cached module is not initialized")
        kv_lens_arr_host = torch.tensor(self.layout.kv_lens, dtype=torch.int32)
        total_num_rows = int(self.layout.total_q_tokens if self.wrapper_kind == "prefill" else self.layout.batch_size)
        qo_indptr_host = self.qo_indptr if self.wrapper_kind == "prefill" else torch.arange(
            self.layout.batch_size + 1, dtype=torch.int32
        )
        self.wrapper._plan_info = self.wrapper._cached_module.plan(
            self.wrapper._float_workspace_buffer,
            self.wrapper._int_workspace_buffer,
            self.wrapper._pin_memory_int_workspace_buffer,
            qo_indptr_host,
            self.kv_indptr,
            kv_lens_arr_host,
            total_num_rows,
            self.layout.batch_size,
            MISTRAL_NUM_Q_HEADS,
            MISTRAL_NUM_KV_HEADS,
            self.layout.block_size,
            self.wrapper.is_cuda_graph_enabled,
            MISTRAL_HEAD_DIM,
            MISTRAL_HEAD_DIM,
            False,  # causal
            -1,  # window_left
            -1,  # fixed_split_size
            False,  # disable_split_kv
            int(self.num_colocated_ctas),
        )

    def print_plan_debug(self) -> None:
        if self.wrapper_kind == "holistic":
            backend = "holistic_attention"
            cached_module = getattr(self.wrapper, "module", None)
            plan_info = getattr(self.wrapper, "_plan_info", None)
        else:
            backend = getattr(self.wrapper, "_backend", "unknown")
            cached_module = getattr(self.wrapper, "_cached_module", None)
            plan_info = getattr(self.wrapper, "_plan_info", None)
        module_name = type(cached_module).__name__ if cached_module is not None else "None"
        print(
            f"flashinfer_debug wrapper={self.wrapper_kind} backend={backend} "
            f"num_colocated_ctas={self.num_colocated_ctas} cached_module={module_name}"
        )
        if plan_info is None:
            print("flashinfer_debug plan_info=None")
            return
        if isinstance(plan_info, (list, tuple)):
            sample = list(plan_info[: min(16, len(plan_info))])
            print(f"flashinfer_debug plan_info_len={len(plan_info)} sample={sample}")
            return
        print(f"flashinfer_debug plan_info_type={type(plan_info).__name__} value={plan_info}")

    @torch.inference_mode()
    def run_qkv_proj(self) -> None:
        torch.mm(self.hidden_q, self.qkv_weight.t(), out=self.qkv_flat)

    @torch.inference_mode()
    def run_flashinfer_attn(self) -> None:
        if self.wrapper_kind == "holistic":
            out, _lse = self.wrapper.run(
                self.q_tensor,
                self.kv_cache,
                out=self.attn_out,
                lse=self.attn_lse,
                profiler_buffer=self.profiler_buffer,
            )
            if out is not self.attn_out:
                self.attn_out.copy_(out)
        elif self.wrapper_kind == "decode":
            decode_q = self.q_tensor.index_select(0, self.decode_query_indices)
            out = self.wrapper.run(decode_q, self.kv_cache)
            if out is not self.decode_attn_out:
                self.decode_attn_out.copy_(out)
        else:
            out = self.wrapper.run(self.q_tensor, self.kv_cache)
            if out is not self.attn_out:
                self.attn_out.copy_(out)

    @torch.inference_mode()
    def run_flashinfer_attn_short(self) -> None:
        if (
            self.short_wrapper is None
            or self.short_attn_out is None
            or self.short_attn_lse is None
            or self.short_q_tensor is None
            or self.short_token_indices.numel() == 0
        ):
            return
        torch.index_select(self.q_tensor, 0, self.short_token_indices, out=self.short_q_tensor)
        out, _lse = self.short_wrapper.run(
            self.short_q_tensor,
            self.kv_cache,
            out=self.short_attn_out,
            lse=self.short_attn_lse,
        )
        if out is not self.short_attn_out:
            self.short_attn_out.copy_(out)
        self.attn_out.index_copy_(0, self.short_token_indices, self.short_attn_out)

    @torch.inference_mode()
    def run_flashinfer_attn_long(self) -> None:
        if (
            self.long_wrapper is None
            or self.long_attn_out is None
            or self.long_attn_lse is None
            or self.long_q_tensor is None
            or self.long_token_indices.numel() == 0
        ):
            return
        torch.index_select(self.q_tensor, 0, self.long_token_indices, out=self.long_q_tensor)
        out, _lse = self.long_wrapper.run(
            self.long_q_tensor,
            self.kv_cache,
            out=self.long_attn_out,
            lse=self.long_attn_lse,
        )
        if out is not self.long_attn_out:
            self.long_attn_out.copy_(out)
        self.attn_out.index_copy_(0, self.long_token_indices, self.long_attn_out)

    @torch.inference_mode()
    def run_o_proj(self) -> None:
        if self.wrapper_kind == "decode":
            attn_flat = self.decode_attn_out.view(self.layout.batch_size, MISTRAL_HIDDEN_SIZE)
            torch.mm(attn_flat, self.o_weight.t(), out=self.decode_o_proj_out)
        else:
            attn_flat = self.attn_out.view(self.layout.total_q_tokens, MISTRAL_HIDDEN_SIZE)
            torch.mm(attn_flat, self.o_weight.t(), out=self.o_proj_out)

    @torch.inference_mode()
    def run_o_proj_short(self) -> None:
        if self.short_attn_out is None or self.short_o_proj_out is None or self.short_token_indices.numel() == 0:
            return
        attn_flat = self.short_attn_out.view(int(self.short_token_indices.numel()), MISTRAL_HIDDEN_SIZE)
        torch.mm(attn_flat, self.o_weight.t(), out=self.short_o_proj_out)
        self.o_proj_out.index_copy_(0, self.short_token_indices, self.short_o_proj_out)

    @torch.inference_mode()
    def run_o_proj_long(self) -> None:
        if self.long_attn_out is None or self.long_o_proj_out is None or self.long_token_indices.numel() == 0:
            return
        attn_flat = self.long_attn_out.view(int(self.long_token_indices.numel()), MISTRAL_HIDDEN_SIZE)
        torch.mm(attn_flat, self.o_weight.t(), out=self.long_o_proj_out)
        self.o_proj_out.index_copy_(0, self.long_token_indices, self.long_o_proj_out)

    def current_result_tensor(self, run_pipeline: bool) -> torch.Tensor:
        if run_pipeline:
            if self.wrapper_kind == "decode":
                return self.decode_o_proj_out
            return self.o_proj_out
        if self.wrapper_kind == "decode":
            return self.decode_attn_out
        return self.attn_out

    def save_threadblock_csv(self, path: str) -> None:
        if not self.enable_profiler or self.profiler_buffer is None:
            raise RuntimeError("Profiler is not enabled")
        profiler_host = self.profiler_buffer.detach().cpu()
        header = profiler_host[:1].view(dtype=torch.int32)
        num_blocks = int(header[0].item())
        num_groups = int(header[1].item())
        if num_blocks <= 0 or num_groups <= 0:
            raise RuntimeError("Invalid profiler header, no block/group information")

        starts: dict[int, int] = {}
        ends: dict[int, int] = {}
        sm_ids: dict[int, int] = {}

        for value in profiler_host[1:].tolist():
            if value == 0:
                continue
            tag = value & 0xFFFFFFFF
            timestamp = (value >> 32) & 0xFFFFFFFF
            event_type = tag & 0x3
            block_group_idx = (tag >> 12) & 0xFFF
            sm_id = (tag >> 24) & 0xFF
            block_idx = block_group_idx // num_groups

            sm_ids[block_idx] = sm_id
            if event_type == 0:  # begin
                prev = starts.get(block_idx)
                starts[block_idx] = timestamp if prev is None else min(prev, timestamp)
            elif event_type == 1:  # end
                prev = ends.get(block_idx)
                ends[block_idx] = timestamp if prev is None else max(prev, timestamp)

        rows: list[tuple[int, int, int, int, int]] = []
        for block_idx in range(num_blocks):
            if block_idx in starts and block_idx in ends:
                start_ts = starts[block_idx]
                end_ts = ends[block_idx]
                rows.append(
                    (
                        block_idx,
                        sm_ids.get(block_idx, -1),
                        start_ts,
                        end_ts,
                        end_ts - start_ts,
                    )
                )

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["block_idx", "sm_id", "start_tick", "end_tick", "duration_tick"])
            writer.writerows(rows)
        print(
            f"saved_threadblock_csv: {path} rows={len(rows)} num_blocks={num_blocks} num_groups={num_groups}"
        )


class GraphBase:
    def __init__(
        self,
        pipeline: MistralFlashInferPipeline,
        *,
        pool: torch.cuda.graphs.CUDAGraphPoolState,  # type: ignore[name-defined]
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.pool = pool
        self.stream = stream or torch.cuda.Stream()
        self.graph = torch.cuda.CUDAGraph()
        self._captured = False

    def _run(self) -> None:
        raise NotImplementedError

    def warmup(self) -> None:
        torch.cuda.synchronize()
        self._run()
        torch.cuda.synchronize()

    def capture(self) -> None:
        torch.cuda.synchronize()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(self.graph, stream=self.stream, pool=self.pool):
            self._run()
        torch.cuda.synchronize()
        self._captured = True

    def replay(self) -> None:
        if not self._captured:
            raise RuntimeError("Graph has not been captured")
        with torch.cuda.stream(self.stream):
            self.graph.replay()


class QkvGraph(GraphBase):
    def _run(self) -> None:
        with torch.cuda.stream(self.stream):
            self.pipeline.run_qkv_proj()


class FlashInferGraph(GraphBase):
    def _run(self) -> None:
        with torch.cuda.stream(self.stream):
            self.pipeline.run_flashinfer_attn()


class OProjGraph(GraphBase):
    def _run(self) -> None:
        with torch.cuda.stream(self.stream):
            self.pipeline.run_o_proj()

class FlashInferShortGraph(GraphBase):
    def _run(self) -> None:
        with torch.cuda.stream(self.stream):
            self.pipeline.run_flashinfer_attn_short()


class FlashInferLongGraph(GraphBase):
    def _run(self) -> None:
        with torch.cuda.stream(self.stream):
            self.pipeline.run_flashinfer_attn_long()


class OProjShortGraph(GraphBase):
    def _run(self) -> None:
        with torch.cuda.stream(self.stream):
            self.pipeline.run_o_proj_short()


class OProjLongGraph(GraphBase):
    def _run(self) -> None:
        with torch.cuda.stream(self.stream):
            self.pipeline.run_o_proj_long()

class FullIterationGraph:
    def __init__(self, fn, *, pool: torch.cuda.graphs.CUDAGraphPoolState) -> None:  # type: ignore[name-defined]
        self.fn = fn
        self.pool = pool
        self.stream = torch.cuda.Stream()
        self.graph = torch.cuda.CUDAGraph()
        self._captured = False

    def warmup_capture(self) -> None:
        torch.cuda.synchronize()
        with torch.cuda.stream(self.stream):
            self.fn()
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph, stream=self.stream, pool=self.pool):
            self.fn()
        torch.cuda.synchronize()
        self._captured = True

    def replay(self) -> None:
        if not self._captured:
            raise RuntimeError("Graph has not been captured")
        with torch.cuda.stream(self.stream):
            self.graph.replay()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FlashInfer QKV + O-projection timing driver")
    parser.add_argument("--batch", type=int, default=1, required=True, help="Batch size / number of sequences")
    parser.add_argument("--prefill", type=int, default=1, help="1 for prefill-style batches, 0 for decode")
    parser.add_argument("--mixed-decode-count", type=int, default=0)
    parser.add_argument("--decode-q-len", type=int, default=1)
    parser.add_argument("--prompt", type=int, default=512, help="Query tokens per request")
    parser.add_argument("--kv", type=int, default=0, help="Existing KV length per request")
    parser.add_argument("--kv-delta", type=int, default=0)
    parser.add_argument("--kv-gamma", type=float, default=0.0)
    parser.add_argument(
        "--kv-beta",
        type=float,
        default=0.0,
        help="If >0, 10% requests take this percent of total KV; rest share the remainder equally",
    )
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducible tensors")
    parser.add_argument("--save-output", type=str, help="Path to save final output tensor")
    parser.add_argument(
        "--flashinfer-wrapper",
        choices=("holistic", "prefill", "decode"),
        default="holistic",
        help="flashinfer attention wrapper to use for comparison",
    )
    parser.add_argument(
        "--holistic-workspace-mb",
        type=int,
        default=1024,
        help="Float workspace size in MiB for flashinfer holistic wrapper",
    )
    parser.add_argument("--kv-cache-init", choices=("zero", "random"), default="zero")
    parser.add_argument(
        "--num-colocated-ctas",
        type=int,
        default=1,
        help="Force flashinfer fa2 plan with num_colocated_ctas (>0 to enable persistent CTA path)",
    )
    parser.add_argument(
        "--run-pipeline",
        action="store_true",
        help="Run QKV + attention + O each iteration (default: attention only)",
    )
    parser.add_argument(
        "--print-plan-debug",
        action="store_true",
        help="Print flashinfer backend/module/plan info after planning",
    )
    parser.add_argument(
        "--split-short-long",
        action="store_true",
        help="Split holistic attention into short/long request groups and run async overlap with split o_proj",
    )
    parser.add_argument(
        "--save-threadblock-csv",
        type=str,
        help="Save per-CTA profiler start/end ticks to CSV (holistic wrapper only)",
    )
    parser.add_argument(
        "--profiler-buffer-entries",
        type=int,
        default=8 * 1024 * 1024,
        help="Number of uint64 entries for flashinfer profiler buffer",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.iterations <= 0:
        raise ValueError("--iterations must be > 0")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    query_lens, kv_lens, mode = build_lengths(
        args.batch,
        args.prompt,
        args.kv,
        prefill=bool(args.prefill),
        mixed_decode_count=args.mixed_decode_count,
        decode_q_len=args.decode_q_len,
        kv_delta=args.kv_delta,
        kv_gamma=args.kv_gamma,
        kv_beta=args.kv_beta,
    )
    layout = BatchLayout.build(query_lens, kv_lens, MISTRAL_BLOCK_SIZE)
    enable_profiler = args.save_threadblock_csv is not None
    if enable_profiler and args.flashinfer_wrapper != "holistic":
        raise ValueError("--save-threadblock-csv currently supports --flashinfer-wrapper holistic only")
    if args.split_short_long and args.flashinfer_wrapper != "holistic":
        raise ValueError("--split-short-long currently supports --flashinfer-wrapper holistic only")
    if args.profiler_buffer_entries <= 0:
        raise ValueError("--profiler-buffer-entries must be > 0")
    pipeline = MistralFlashInferPipeline(
        layout,
        dtype,
        kv_cache_init=args.kv_cache_init,
        num_colocated_ctas=args.num_colocated_ctas,
        wrapper_kind=args.flashinfer_wrapper,
        holistic_workspace_mb=args.holistic_workspace_mb,
        enable_profiler=enable_profiler,
        profiler_buffer_entries=args.profiler_buffer_entries,
        split_short_long=args.split_short_long,
    )
    if args.print_plan_debug:
        pipeline.print_plan_debug()

    kv_min = min(layout.kv_lens)
    kv_max = max(layout.kv_lens)
    kv_ratio = float(kv_max) / kv_min if kv_min > 0 else float("inf")
    print(
        f"{MISTRAL_MODEL_NAME} [flashinfer:{mode}:{args.flashinfer_wrapper}] "
        f"B={layout.batch_size} total_q={layout.total_q_tokens} total_kv={layout.total_kv_tokens} "
        f"blocks={layout.num_blocks_total} block_sz={layout.block_size} "
        f"kv_min={kv_min} kv_max={kv_max} kv_ratio={kv_ratio:.3f}"
    )

    if args.split_short_long:
        stream_attn_short = torch.cuda.Stream()
        stream_attn_long = torch.cuda.Stream()
        stream_oproj_short = torch.cuda.Stream()
        stream_oproj_long = torch.cuda.Stream()

        if args.run_pipeline:
            def iteration_fn() -> None:
                # start_event.record(qkv_graph.stream)
                # qkv_graph.replay()
                # qkv_done.record(qkv_graph.stream)
                # attn_short_graph.stream.wait_event(qkv_done)
                # attn_long_graph.stream.wait_event(qkv_done)
                ctrl = torch.cuda.current_stream()

                # QKV projection excluded by request.
                # stream_qkv.wait_stream(ctrl)
                # with torch.cuda.stream(stream_qkv):
                #     pipeline.run_qkv_proj()

                stream_attn_short.wait_stream(ctrl)
                with torch.cuda.stream(stream_attn_short):
                    pipeline.run_flashinfer_attn_short()

                stream_attn_long.wait_stream(ctrl)
                with torch.cuda.stream(stream_attn_long):
                    pipeline.run_flashinfer_attn_long()

                stream_oproj_short.wait_stream(stream_attn_short)
                with torch.cuda.stream(stream_oproj_short):
                    pipeline.run_o_proj_short()

                stream_oproj_long.wait_stream(stream_attn_long)
                with torch.cuda.stream(stream_oproj_long):
                    pipeline.run_o_proj_long()

                ctrl.wait_stream(stream_oproj_short)
                ctrl.wait_stream(stream_oproj_long)
        else:
            def iteration_fn() -> None:
                ctrl = torch.cuda.current_stream()
                stream_attn_short.wait_stream(ctrl)
                with torch.cuda.stream(stream_attn_short):
                    pipeline.run_flashinfer_attn_short()
                stream_attn_long.wait_stream(ctrl)
                with torch.cuda.stream(stream_attn_long):
                    pipeline.run_flashinfer_attn_long()
                ctrl.wait_stream(stream_attn_short)
                ctrl.wait_stream(stream_attn_long)

        pool = torch.cuda.graph_pool_handle()
        iter_graph = FullIterationGraph(iteration_fn, pool=pool)
        iter_graph.warmup_capture()

        durations = []
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        for _ in range(args.iterations):
            start_event.record(iter_graph.stream)
            iter_graph.replay()
            end_event.record(iter_graph.stream)
            end_event.synchronize()
            durations.append(start_event.elapsed_time(end_event))
    else:
        if args.run_pipeline:
            def iteration_fn() -> None:
                # QKV projection excluded by request.
                # pipeline.run_qkv_proj()
                pipeline.run_flashinfer_attn()
                pipeline.run_o_proj()
        else:
            def iteration_fn() -> None:
                pipeline.run_flashinfer_attn()

        pool = torch.cuda.graph_pool_handle()
        iter_graph = FullIterationGraph(iteration_fn, pool=pool)
        iter_graph.warmup_capture()

        durations = []
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        for _ in range(args.iterations):
            start_event.record(iter_graph.stream)
            iter_graph.replay()
            end_event.record(iter_graph.stream)
            end_event.synchronize()
            durations.append(start_event.elapsed_time(end_event))

    tag = "Pipeline(QKV+Attn+O)" if args.run_pipeline else "AttentionOnly"
    print(summary(tag, durations))

    if args.save_output:
        result = pipeline.current_result_tensor(args.run_pipeline).detach().cpu()
        payload = {
            "tensor": result,
            "shape": list(result.shape),
            "dtype": str(result.dtype),
            "seed": int(args.seed),
            "wrapper": args.flashinfer_wrapper,
            "mode": mode,
            "run_pipeline": bool(args.run_pipeline),
            "args": vars(args),
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.save_output)), exist_ok=True)
        torch.save(payload, args.save_output)
        print(f"saved_output: {args.save_output}")

    if args.save_threadblock_csv:
        if args.split_short_long:
            raise ValueError("--save-threadblock-csv is not supported with --split-short-long")
        # Collect one fresh run to ensure profiler buffer contains current trace.
        if pipeline.profiler_buffer is not None:
            pipeline.profiler_buffer.zero_()
        iter_graph.replay()
        iter_graph.stream.synchronize()
        pipeline.save_threadblock_csv(args.save_threadblock_csv)


if __name__ == "__main__":
    main()