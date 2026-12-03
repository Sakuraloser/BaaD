#!/usr/bin/env bash
#SBATCH --job-name=collect-pair-2000
#SBATCH -p cluster-1
#SBATCH --gres=gpu:a800_40:1
#SBATCH -c 4
#SBATCH --mem 40G
#SBATCH --time=12:00:00
#SBATCH --output=/nas/liyuetong_2027/BaaS/log/%x-%j.log
#SBATCH --error=/nas/liyuetong_2027/BaaS/log/%x-%j.log

set -euo pipefail
cd "$HOME/BaaS"
source scripts/slurm_env.sh
export SERVE_LOG_DIR=/nas/$USER/BaaS/log
source scripts/slurm_serve.sh

# ---- 4. 运行采集（trl env 提供 pyarrow + yaml）----
activate_env trl
args=(--config "$CONFIG")
[[ -z "${DATA_PATH:-}" ]] || args+=(--data-path "$DATA_PATH")
[[ -z "${OUTPUT_DIR:-}" ]] || args+=(--output-dir "$OUTPUT_DIR")
[[ -z "${REPETITIONS:-}" ]] || args+=(--repetitions "$REPETITIONS")
python scripts/run_collect.py "${args[@]}"
