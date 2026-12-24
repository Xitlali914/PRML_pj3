# Model weights

This directory is git-ignored. On the course server, put the official Qwen3-4B snapshot here as:

```
model/Qwen3-4B/
```

The server copy is `cp -a /shared/models/Qwen3-4B model/Qwen3-4B`.
The code renders every prompt through this tokenizer's chat template with
`enable_thinking=False`.

Training writes:

```
model/sft/adapter/     # LoRA adapter of the selected SFT epoch
model/sft/merged/      # merged full weights, used for evaluation
model/grpo/adapter/    # LoRA adapter of the selected GRPO update
model/grpo/merged/     # merged full weights, used by run.py
```

Training and formal evaluation should run on the course server GPU nodes. The
local checkout does not need to retain model weights. All scripts accept
`--base-model` / `--output-dir` overrides, so server-side paths can be passed
explicitly.
