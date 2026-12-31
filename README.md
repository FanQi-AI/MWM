```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

test -f checkpoints/codec.pt
export SLAKH_ROOT=/path/to/slakh2100_flac_redux

python -m scripts.prepare_data \
  --input-root "$SLAKH_ROOT" --output-root data/e4 --device cuda:0

python -m scripts.run_pipeline \
  --config configs/e4.json --with-agent --agent-config configs/agent.json \
  --output experiments/metric_tuning/e4_seed7 --device cuda:0

python -m scripts.infer \
  --checkpoint experiments/metric_tuning/e4_seed7/train/final.pt \
  --codec-checkpoint checkpoints/codec.pt \
  --cache data/e4 --split validation --sample-id Track01501.npz:31 \
  --phrases 4 --bhc --device cuda:0 --output outputs/continuation

python -m scripts.agent \
  --config experiments/metric_tuning/e4_seed7/agent/config.json \
  --checkpoint experiments/metric_tuning/e4_seed7/agent/agent_world.pt \
  --policy-checkpoint experiments/metric_tuning/e4_seed7/agent/agent_policy.pt \
  --codec-checkpoint checkpoints/codec.pt \
  --cache data/e4 --split validation --sample-id Track01501.npz:31 \
  --instruction 'increase density by 0.5 and keep drums unchanged' \
  --device cuda:0 --output outputs/agent_continuation
```
