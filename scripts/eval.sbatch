#!/usr/bin/env bash
#SBATCH --job-name=baas-eval
#SBATCH -p cluster-1
#SBATCH --gres=gpu:a800_40:1
#SBATCH -c 4
#SBATCH --mem 48G
#SBATCH --time=12:00:00
#SBATCH --output=/irip/liyuetong_2027/BaaS/log/%x-%j.log
#SBATCH --error=/irip/liyuetong_2027/BaaS/log/%x-%j.log

set -euo pipefail
cd "$HOME/BaaS"
source scripts/slurm_env.sh
source scripts/slurm_serve.sh
activate_env trl
args=(--config "$CONFIG")
[[ -z "${OUTPUT_DIR:-}" ]] || args+=(--output-dir "$OUTPUT_DIR")
python -m src.eval "${args[@]}"
