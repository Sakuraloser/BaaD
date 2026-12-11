#!/usr/bin/env bash

activate_env baas
configured_model=$(python -c 'from pathlib import Path; import sys,yaml; print(Path(yaml.safe_load(open(sys.argv[1]))["model"]["path"]).expanduser().resolve())' "$CONFIG")
export MODEL_NAME="${MODEL_NAME:-$configured_model}"
configured_context=$(python -c 'import sys,yaml; n=yaml.safe_load(open(sys.argv[1]))["policy"]["context_window"]; assert type(n) is int and n > 0, "invalid policy.context_window"; print(n)' "$CONFIG")
export SGLANG_CONTEXT_LENGTH="$configured_context"
probe_payload=$(python -c 'import json,sys,yaml; print(json.dumps(dict(model=yaml.safe_load(open(sys.argv[1]))["policy"]["model"],messages=[dict(role="user",content="hi")],max_tokens=8,temperature=0,seed=0)))' "$CONFIG")
mkdir -p "${SERVE_LOG_DIR:-$HOME/BaaS/log}"
# FlashInfer JIT links against the CUDA driver stub supplied by conda.
cuda_stub_dir="$CONDA_PREFIX/targets/x86_64-linux/lib/stubs"
if [[ -r "$cuda_stub_dir/libcuda.so" ]]; then
  export LIBRARY_PATH="$cuda_stub_dir${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
export CUDA_HOME="$CONDA_PREFIX"
setsid python -m sglang.launch_server --model-path "$MODEL_NAME" --host 127.0.0.1 --port 8010 \
  --tp 1 --mem-fraction-static 0.9 --context-length "$SGLANG_CONTEXT_LENGTH" \
  --tool-call-parser qwen25 --attention-backend triton > "${SERVE_LOG_DIR:-$HOME/BaaS/log}/serve_${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log" 2>&1 &
SERVE_PID=$!
trap 'kill -- "-$SERVE_PID" 2>/dev/null || true' EXIT
READY=0
for _ in $(seq 1 180); do
  if curl -sf -m 30 http://127.0.0.1:8010/v1/chat/completions \
       -H 'Content-Type: application/json' \
       -d "$probe_payload" \
     | python -c 'import json,sys; u=json.load(sys.stdin).get("usage",{}); assert isinstance(u.get("prompt_tokens"),int) and isinstance(u.get("completion_tokens"),int), "usage missing"' 2>/dev/null; then
    READY=1; break
  fi
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "[preflight] serving process died"; break; fi
  sleep 10
done

if [ "$READY" != 1 ]; then
  echo "[preflight] services not ready; tail logs:" >&2
  tail -n 40 "${SERVE_LOG_DIR:-$HOME/BaaS/log}/serve_${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log" >&2 || true
  exit 1
fi
echo "[preflight] services ready (usage fields verified)"
