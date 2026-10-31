cd ~/sakuraloser/track-execution
python harness_evaluator.py \
  --model Qwen3-8B \
  --dataset hotpotqa \
  --tool-source local \
  --tools search \
  --max-samples 10 \
  --judge
