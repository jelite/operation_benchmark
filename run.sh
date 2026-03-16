#!/bin/bash

MODEL="mistralai/Mistral-7B-Instruct-v0.3"
SCRIPT="/workspace/workspace/gihyun/operation_benchmark/mistral_component_cudagraph_bench.py"
CSV_DIR="/workspace/workspace/gihyun/operation_benchmark/mistral_7b"

BATCH_LIST=(8 16 32 64 128 256)
PROMPT_LIST=(3 5 128)
KV_LIST=(250 500 1000 2000)
KV_BETA_LIST=(40 60 80)
DTYPE_LIST=(bf16 fp16)

for BATCH in "${BATCH_LIST[@]}"; do
for PROMPT in "${PROMPT_LIST[@]}"; do
for KV in "${KV_LIST[@]}"; do
for KV_BETA in "${KV_BETA_LIST[@]}"; do
for DTYPE in "${DTYPE_LIST[@]}"; do

echo "Running: batch=${BATCH}, prompt=${PROMPT}, kv=${KV}, kv_beta=${KV_BETA}, dtype=${DTYPE}"

python ${SCRIPT} \
  --model ${MODEL} \
  --dummy_params \
  --batch ${BATCH} \
  --prefill 1 \
  --prompt ${PROMPT} \
  --kv ${KV} \
  --kv-beta ${KV_BETA} \
  --dtype ${DTYPE} \
  --attn_backend flashinfer \
  --metric_csv_dir ${CSV_DIR}

done
done
done
done
done