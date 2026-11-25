#!/usr/bin/env bash
#SBATCH --job-name=collect-tree-40
#SBATCH -p cluster-1
#SBATCH --gres=gpu:a800_40:1
#SBATCH -c 4
#SBATCH --mem 48G
#SBATCH --time=12:00:00
#SBATCH --output=/irip/liyuetong_2027/BaaS/log/%x-%j.log
#SBATCH --error=/irip/liyuetong_2027/BaaS/log/%x-%j.log

set -euo pipefail
cd "$HOME/BaaS"
CONFIG="${CONFIG:-configs/collect.yaml}"
# Conda compiler hooks can read unset variables during environment switches.
activate_env() {
  set +u
  source "$HOME/miniconda3/bin/activate" "$1"
  set -u
}
activate_env baas
configured_model=$(python -c 'from pathlib import Path; import sys,yaml; print(Path(yaml.safe_load(open(sys.argv[1]))["model"]["path"]).expanduser().resolve())' "$CONFIG")
export MODEL_NAME="${MODEL_NAME:-$configured_model}"
probe_payload=$(python -c 'import json,sys,yaml; print(json.dumps(dict(model=yaml.safe_load(open(sys.argv[1]))["policy"]["model"],messages=[dict(role="user",content="hi")],max_tokens=8,temperature=0,seed=0)))' "$CONFIG")
mkdir -p "$HOME/BaaS/log"
setsid bash "$HOME/sakuraloser/serve.sh" > "$HOME/BaaS/log/serve_collect_${SLURM_JOB_ID}.log" 2>&1 &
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
  tail -n 40 "$HOME/BaaS/log/serve_collect_${SLURM_JOB_ID}.log" >&2 || true
  exit 1
fi
echo "[preflight] services ready (usage fields verified)"

# ---- 4. 运行采集（trl env 提供 pyarrow + yaml）----
activate_env trl
args=(--config "$CONFIG")
[[ -z "${DATA_PATH:-}" ]] || args+=(--data-path "$DATA_PATH")
[[ -z "${OUTPUT_DIR:-}" ]] || args+=(--output-dir "$OUTPUT_DIR")
[[ -z "${REPETITIONS:-}" ]] || args+=(--repetitions "$REPETITIONS")
python scripts/run_collect.py "${args[@]}"
