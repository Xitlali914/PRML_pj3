# Model Directory Layout

All model weights and checkpoints are excluded from Git via `.gitignore`.

## 1. Shared Base Model (Server Read-Only)

On the course server, the code directly loads the official post-trained Qwen3-4B base model from:

```text
/shared/models/Qwen3-4B
```

No local copy is required. To override the base model location on another machine, set `BASE_MODEL=/path/to/Qwen3-4B` or pass `--base-model /path/to/Qwen3-4B` (when `/shared/models/Qwen3-4B` does not exist, `code/paths.py` falls back to `model/Qwen3-4B`).

## 2. Trained Stage Outputs

Running the standard reproduction scripts populates:

```text
model/
├── sft/
│   ├── adapter/       # Selected SFT LoRA adapter (used to initialize GRPO & DPO)
│   ├── merged/        # Merged full weights for SFT evaluation
│   └── result.json    # Selected epoch and dev score
├── grpo/
│   ├── adapter/       # Best GRPO LoRA adapter
│   ├── merged/        # Merged full weights for GRPO evaluation
│   ├── latest         # Symlink to the latest checkpoint for automatic resume
│   └── result.json    # Best update, dev score, and run config
└── dpo/
    ├── adapter/       # Trained DPO LoRA adapter
    ├── merged/        # Merged full weights for DPO evaluation
    └── result.json    # Dev score and run config
```

Optional GRPO ablation runs created via `code.train.ablate` write to isolated directories under `model/ablations/<run_id>/<variant>/` so main stage weights are never overwritten.
