cd ~/sakuraloser/track-execution
python harness_evaluator.py \
  --model Qwen3-8B \
  --dataset hotpotqa \
  --tool-source local \
  --tools search,fetch \
  --max-samples 10 \
  --thinking \
  --judge
