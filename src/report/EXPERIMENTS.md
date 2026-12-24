# 实验复现与评测记录规范

本文档与当前代码库严格对齐，用于指导在课程服务器上从零完成完整复现、记录各阶段指标以及执行四模型统一评测。

---

## 1. 运行环境与固定配置

| 项目 | 配置 |
|---|---|
| 基础模型 | `/shared/models/Qwen3-4B`（只读共享目录，`enable_thinking=False`） |
| 运行时 | `src/third_party/` 内置 TextWorldExpress `1.1.0` 与 Py4J `0.10.9.9`（完全离线） |
| 硬件环境 | Slurm 分配单张 NVIDIA RTX 4090 D（24GB），`bf16` 混合精度 |
| 评测协议 | Greedy 解码，每题最多 `10` 次环境动作，单次格式修复重试，默认 `contextual` 观察连续性渲染，跨题清空历史 |

---

## 2. 标准复现流程与产物路径

按顺序在仓库根目录执行以下命令：

```bash
# Step 0: 校验用户级 JRE 与共享基模 /shared/models/Qwen3-4B
bash src/scripts/setup_server.sh

# Step 1: 生成主数据集（校验 expected_checksums.json）与独立自测集 src/datasets/selftest/test_alt.jsonl
bash src/scripts/gen_data.sh

# Step 2: 监督微调 SFT -> 产出 model/sft/{adapter,merged}
sbatch src/scripts/sft.sh

# Step 3A: 强化学习 GRPO（基于 model/sft/adapter）-> 产出 model/grpo/{adapter,merged}
sbatch src/scripts/grpo.sh

# Step 3B: 环境反馈 DPO（基于 model/sft/adapter，可与 GRPO 并行提交）-> 产出 model/dpo/{adapter,merged}
sbatch src/scripts/dpo.sh
```

各阶段开发集（`src/datasets/instances/dev.jsonl`，Sorting 100 + Map Reader 100）自动选模记录文件：
- **SFT**：`model/sft/sft_log.jsonl`、`model/sft/result.json`、`results/sft_epoch{1,2}.metrics.json`
- **GRPO**：`model/grpo/grpo_log.jsonl`、`model/grpo/result.json`、`results/grpo_update*.metrics.json`
- **DPO**：`src/datasets/dpo/preferences.jsonl.meta.json`、`model/dpo/train.jsonl`、`model/dpo/dev.metrics.json`、`model/dpo/result.json`

---

## 3. 四模型统一测试记录表（待服务器复现后填入）

运行四模型评测脚本（将 `--instances` 指向独立自测集 `src/datasets/selftest/test_alt.jsonl`、封存测试集 `src/datasets/instances/test.jsonl` 或助教测试集路径）：

```bash
bash src/scripts/eval_models.sh \
  --instances src/datasets/instances/test.jsonl \
  --output results/test_4models_details.jsonl
```

脚本将在终端直接打印如下结构的 **4 × 2 总体准确率矩阵**，并将汇总指标写入 `results/test_4models_details.summary.json`、逐题明细（含 `input`、`prediction`、`label`、`is_correct`、`turns`）写入 `results/test_4models_details.jsonl`：

| 模型（Model） | Sorting 总体准确率 | Map Reader 总体准确率 | 备注（平均步数 / 无效动作率） |
|---|---:|---:|---|
| 基模（Base: `/shared/models/Qwen3-4B`） | — | — | 待复现运行填入 |
| SFT 后（`model/sft/merged`） | — | — | 待复现运行填入 |
| GRPO 后（`model/grpo/merged`） | — | — | 待复现运行填入 |
| DPO 后（`model/dpo/merged`） | — | — | 待复现运行填入 |

---

## 4. 可选消融实验复现入口

### 4.1 GRPO 训练侧消融

所有训练消融输出均隔离在 `model/ablations/<run_id>/<variant>/` 与 `results/ablations/<run_id>/<variant>/`，不会覆盖主模型权重：

```bash
# 支持变体：baseline | no_sft | no_progress | no_invalid_penalty | no_kl | no_curriculum | g4
sbatch src/scripts/ablate_train.sh no_sft --run-id ablations
sbatch src/scripts/ablate_train.sh no_progress --run-id ablations
sbatch src/scripts/ablate_train.sh no_invalid_penalty --run-id ablations
sbatch src/scripts/ablate_train.sh no_kl --run-id ablations
sbatch src/scripts/ablate_train.sh no_curriculum --run-id ablations
sbatch src/scripts/ablate_train.sh g4 --run-id ablations
```

### 4.2 评测与输入侧（Harness / Prompt）消融

对任意已训练模型（如 `model/grpo/merged` 或 `model/sft/merged`），可在 `src/datasets/instances/dev.jsonl` 上对比单因素开关：

```bash
# 关闭单次动作修复重试
python -m src.eval.evaluate --model-dir model/grpo/merged \
  --instances src/datasets/instances/dev.jsonl --output results/eval_no_retry.jsonl --no-retry

# 关闭回合历史与初始房间记忆
python -m src.eval.evaluate --model-dir model/grpo/merged \
  --instances src/datasets/instances/dev.jsonl --output results/eval_no_history.jsonl --no-history

# 切换回未拼接房间描述的原始地图渲染（legacy）
python -m src.eval.evaluate --model-dir model/grpo/merged \
  --instances src/datasets/instances/dev.jsonl --output results/eval_legacy_context.jsonl \
  --observation-context legacy
```
