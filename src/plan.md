# PRML Project 3 系统设计与实现方案

> 项目：Training Language Models as Text-Game Agents
> 基座：`/shared/models/Qwen3-4B`（官方后训练版，`enable_thinking=False`）
> 任务：TextWorldExpress — **Sorting**、**Map Reader**
> 路线：**基模（Base）→ 监督微调（SFT）→ 强化学习（GRPO）与环境反馈偏好对齐（DPO）**

---

## 1. 任务目标与评测约束

| 维度 | 规范与设计选择 |
|---|---|
| 基座模型 | `Qwen3-4B`；直接只读加载服务器 `/shared/models/Qwen3-4B`，LoRA 训练后导出合并权重 |
| 游戏任务 | **Sorting**（3–5 个含单位或纯计数物品升序入箱）、**Map Reader**（最短距离 $d \le 3$ 读图寻币返箱） |
| 动作预算 | 每个实例最多执行 **10 次**环境动作（环境封装与评测循环双重硬限制） |
| 评测指标 | 各游戏总体准确率（任务成功率）、成功时平均步数、无效动作比例 |
| 推理约束 | 单卡 24GB GPU，贪心解码（greedy），不同实例间完全清空历史，严禁在推理时接入求解器或参考路径 |

---

## 2. 模块架构与数据流

```text
TextWorldExpress 1.1.0 (src/third_party 离线内置)
   ├── generate_instances.py ──► train (1000+3000) / dev (200) / test (200)
   ├── generate_selftest.py  ──► test_alt (120, 与 test 零重叠的自测集)
   └── build_expert.py + build_sft_turns.py ──► SFT turns (train 10499 / val 601)
                                                       │
/shared/models/Qwen3-4B ───────────────────────► [ Stage 1: SFT ] ──► model/sft/{adapter,merged}
                                                       │
                      ┌────────────────────────────────┴────────────────────────────────┐
                      ▼                                                                 ▼
        [ Stage 2A: On-policy GRPO ]                                      [ Stage 2B: Env-Feedback DPO ]
        G=8 采样 + 复合奖励 + 课程抽样                                    同上下文成对偏好采集 + DPO 训练
                      │                                                                 │
                      ▼                                                                 ▼
          model/grpo/{adapter,merged}                                       model/dpo/{adapter,merged}
                      │                                                                 │
                      └──────────────┬───────────────────────────────────┬──────────────┘
                                     ▼                                   ▼
                        src/eval/benchmark.py (四模型统一评测：4x2 准确率矩阵 + 逐题明细 JSONL)
```

---

## 3. 确定性数据管线

### 3.1 数据集分折与规模

下表中的实例文件位于 `src/datasets/instances/`，其余路径相对于 `src/datasets/`。

| 数据集 | 种子范围（TextWorldExpress 官方折） | 数量与分层 |
|---|---|---|
| `sorting_train.jsonl` | `train` 折 `0–999` | 1000 条（size 3/4/5 = 390/260/350） |
| `mapreader_train.jsonl` | `train` 折 `0–999` × 27 组参数网格 | 3000 条（实际距离 $d=1,2,3$ 各等距抽取 1000 条） |
| `dev.jsonl` | `dev` 折 `10000–10999` / `10000–10199` | 200 条（Sorting 100 + Map Reader 100） |
| `test.jsonl` | `test` 折 `20000–20999` / `20000–20199` | 200 条（Sorting 100 + Map Reader 100，封存主测试集） |
| `selftest/test_alt.jsonl` | `test` 折剩余未选合法种子（Map Reader `20200–20399`） | 默认 120 条（6 个难度桶各 20 条，与 `test.jsonl` 强制零重叠） |
| `sft/turns_{train,val}.jsonl` | 仅源自 `train` 折专家轨迹（600 + 900 条） | 11100 turn（按轨迹 ID 95/5 划分为 10499 / 601） |

### 3.2 确定性与防泄漏门禁

- **专家重放校验**：Sorting 统一量纲（`mg` / `ml` / `mm` / 纯计数）升序入箱；Map Reader 先 `read map` 再按最短路取币返箱（步数 $2d+3 \le 10$）。每条轨迹在生成与验证阶段均完整重放，仅保留 `success=True, score=1.0` 的轨迹。
- **跨平台字节级一致**：所有文件采用排序键紧凑 JSON 与 `LF` 换行，`generate_all.py` 自动与 [`src/datasets/expected_checksums.json`](datasets/expected_checksums.json) 校验 SHA256。

---

## 4. 环境封装、观察连续性 Prompt 与动作解析

### 4.1 环境预算护栏（`src/env/protocol.py`, `src/env/twx.py`）

- `MAX_ENV_ACTIONS = 10`：评测器、Rollout 引擎与 `TWXEnv.step()` 共享同一预算校验，达到上限立即终止，杜绝超步调用。
- 无效动作判定：环境返回观测以 `Unknown action`（不区分大小写）开头。

### 4.2 Qwen3 Chat 模板与观察连续性（`contextual`）

所有输入统一通过 `tokenizer.apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` 渲染，要求模型仅输出 `<action>...</action>`。

- **Map Reader 观察连续性改进（`contextual_observations`）**：在 TextWorldExpress 中执行 `read map` 后，环境返回文本仅包含房间拓扑连接而覆盖了当前房间的方位出口描述。`prompt.py` 按时间顺序将当前及历史中的地图观测与**此前最近一次已公开观察到的房间文本**拼接呈现（仅复用当前回合已见原文，不推断位置或路径；Sorting 无地图文本，输入保持不变）。评测器同时保留 `--observation-context legacy` 与 `--no-history` 开关用于消融对照。
- **长度控制**：最多保留最近 6 步历史，单步历史观测上限 120 token，总 prompt 上限 1536 token（超限时先丢弃最旧历史，再二分截断当前观测）。
- **单次修复重试**：若首次输出未能匹配当前 `valid_actions`，追加一次 `REPAIR_INSTRUCTION` 用户轮重新贪心生成（不消耗环境步数）；若仍不合法则原样送入环境并计入 `invalid` 与 `unparsed`。支持 `--no-retry` 关闭重试进行消融。

---

## 5. 训练阶段设计

### 5.1 阶段一：监督微调（SFT，`src/train/sft.py`）

- **配置**：基座 `/shared/models/Qwen3-4B`，LoRA（`r=32, alpha=64, dropout=0.05`，覆盖 `q/k/v/o/gate/up/down_proj`），`bf16` + gradient checkpointing。
- **优化**：2 epochs，`lr=1e-4`（cosine，5% warmup），`micro_batch=4, grad_accum=4`（有效批大小 16），仅对目标动作 token（`logits_to_keep`）计算交叉熵损失。
- **选模与保存**：每 epoch 在 `dev.jsonl` 上评测两任务平均成功率，将最佳 checkpoint 导出至 `model/sft/adapter` 并合并完整权重至 `model/sft/merged`。

### 5.2 阶段二（路线 A）：GRPO 强化学习（`src/train/grpo.py`）

- **初始化**：默认加载 `model/sft/adapter`（支持 `--from-base` 从基座直接初始化新 LoRA 做无 SFT 消融）。
- **采样与奖励**：每次更新抽样 8 个训练实例，每实例并行采样 $G=8$ 条轨迹（`temperature=1.0`，最多 10 步）。回合奖励为：
  $$R = 1.0 \cdot \mathbb{I}[\text{success}] + w_{\text{prog}} \cdot \max(\text{score}, 0) - 0.5 \cdot \mathbb{I}[\text{failure}] - w_{\text{inv}} \cdot N_{\text{invalid}} - 0.01 \cdot N_{\text{steps}} - 0.05 \cdot N_{\text{unparsed}}$$
  默认 $w_{\text{prog}}=0.5,\ w_{\text{inv}}=0.05$（可通过 `--progress-weight`、`--invalid-weight` 消融）。组内奖励标准差 $<10^{-6}$ 的退化组自动跳过。
- **目标函数**：组内标准化优势 $A_i = (R_i - \mu_R)/(\sigma_R + 10^{-4})$，PPO 截断比率 $\epsilon=0.2$，相对冻结基座（`disable_adapter()`）施加 token 级近似 KL 惩罚（系数 $\beta_{\text{KL}}=0.001$）。
- **课程抽样（`choose_instances`）**：
  - Update `1–80`：从 4 个中低难度桶（Sorting `size 3/4`、Map Reader `d=1/2`）合并池无放回抽样；
  - Update `81–200`：从全部 6 个桶合并池抽样；
  - Update `201–300`：从高难桶（`size 5`、`d=3`）合并池抽 4 题 + 其余 4 桶合并池抽 4 题（支持 `--no-curriculum` 消融）。
- **检查点与续训**：每 25 update 在 `dev.jsonl` 评测并保存 `adapter/` + `state.pt`（含优化器、调度器及 CPU/CUDA RNG 状态）及 `latest` 软链接；中断后重跑自动校验 `config.json` 一致性并无缝续训；最终最佳模型导出至 `model/grpo/{adapter,merged}`。

### 5.3 阶段二（路线 B）：环境反馈 DPO（`src/train/dpo.py`）

- **偏好数据采集（`dpo collect`）**：仅在 `train` 折（6 个任务/难度桶各抽 50 题，共 300 题）上以 `model/sft/adapter` 执行 $G=8$、`temperature=1.0` 环境采样。仅对**序列化 token 完全相同的 prompt** 配对候选动作，按 `(success, episode_reward)` 严格偏序选出最优 `chosen` 与最差异动作 `rejected`，同时记录参考策略对数概率与 SFT 适配器权重 SHA256。
- **DPO 训练（`dpo train`）**：强制校验偏好元数据 `fold == "train"` 且 `behavior_adapter_sha256` 与 `--sft-adapter` 一致；以 `model/sft/adapter` 初始化策略并结合预存参考对数概率优化标准 DPO 损失（$\beta=0.1,\ \text{lr}=5\times 10^{-6}$）；在 `dev.jsonl` 评测后导出 `model/dpo/{adapter,merged}`。

---

## 6. 助教四模型统一评测与消融体系

- **四模型评测器（`src/eval/benchmark.py` / `src/scripts/eval_models.sh`）**：按顺序加载并评测 `Base`、`SFT`、`GRPO`、`DPO` 四个模型（阶段间自动释放显存），终端输出 **4（模型）× 2（游戏）总体准确率矩阵**，并将每道题的输入、模型原始/解析预测、评测外独立提取的参考动作标签、`is_correct` 及逐步交互轨迹写入指定 JSONL 明细文件。
- **模块化消融开关**：
  - 训练侧（`src/train/ablate.py`）：`baseline`、`no_sft`、`no_progress`、`no_invalid_penalty`、`no_kl`、`no_curriculum`、`g4`；
  - 评测侧（`src/eval/evaluate.py`）：`--no-retry`（关闭动作修复重试）、`--no-history`（移除历史记录）、`--observation-context legacy`（关闭地图房间上下文拼接）。
