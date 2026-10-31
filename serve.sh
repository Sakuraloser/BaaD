#!/usr/bin/env bash
# Qwen3-8B 本地部署：启动 SGLang OpenAI 兼容服务（含工具调用）
set -euo pipefail

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"

export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500
export SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE=env://
export NCCL_SOCKET_FAMILY=AF_INET
export GLOO_SOCKET_FAMILY=AF_INET

MODEL="${MODEL_NAME:-/data/liyuetong_2026/models/Qwen3-8B}"
HOST="127.0.0.1"
PORT="${PORT:-8000}"

python -m sglang.launch_server \
  --model-path "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --tp 1 \
  --mem-fraction-static 0.9 \
  --context-length 8192 \
  --tool-call-parser auto \
  --attention-backend triton
