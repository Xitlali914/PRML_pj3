# Environment-feedback DPO

This experiment collects on-policy action preferences from the training split,
then fine-tunes the same SFT adapter with DPO. For each exact serialized prompt,
the trajectory with higher success/reward is preferred. The reference log
probabilities and adapter hash are stored during collection so training can
verify that it uses the same behavior/reference adapter.

Run from the project root in the project Python environment, and only when the
GPU is available:

```bash
python -m code.train.dpo collect \
  --base-model model/Qwen3-4B \
  --policy-adapter model/sft/adapter \
  --instances-per-bucket 20 \
  --group-size 8 \
  --output data/dpo/pilot_preferences.jsonl

python -m code.train.dpo train \
  --base-model model/Qwen3-4B \
  --sft-adapter model/sft/adapter \
  --preferences data/dpo/pilot_preferences.jsonl \
  --output-dir runs/dpo_pilot
```

Collection reads only `sorting_train.jsonl` and `mapreader_train.jsonl`.
Training rejects non-train preference records and requires a dev-only instance
file for checkpoint evaluation. It does not read the test split. The output
directory must be new; choose a different name for each run. The defaults use
the current rollout reward weights (`progress=0.5`, `invalid=0.05`); record any
changes when comparing experiments.

The pilot collects up to twenty instances from each of the six game/difficulty
buckets with eight sampled trajectories per instance. Inspect the reported
pair count before interpreting training or evaluation results.
