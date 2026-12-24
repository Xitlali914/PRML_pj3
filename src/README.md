# PRML Project 3: Training Language Models as Text-Game Agents

本仓库以 **Qwen3-4B** 为基础模型，在 TextWorldExpress 的 **Sorting** 与 **Map Reader** 两个交互式文本游戏任务上实现完整的后训练与评测流水线：**基模（Base）→ 监督微调（SFT）→ 强化学习（GRPO）与环境反馈偏好对齐（DPO）**。

架构与算法设计详见 [`plan.md`](plan.md)，实验配置与结果归档说明详见 [`report/EXPERIMENTS.md`](report/EXPERIMENTS.md)。

---

## 目录结构

```text
PRML_pj3/
├── model/                          # 提交时放入合并后的完整 HuggingFace 模型与分词器
├── run.py                          # 课程 Agent 接口与单模型 JSONL 评测入口
├── report.pdf                      # 空占位，提交前替换为正式报告
└── src/
    ├── README.md / plan.md
    ├── requirements.txt
    ├── third_party/                # 内置离线 TextWorldExpress 1.1.0 + Py4J 0.10.9.9
    ├── datasets/                   # 数据文件、校验清单与验证结果
    ├── __init__.py
    ├── paths.py                    # 统一路径解析（默认读取 /shared/models/Qwen3-4B）
    ├── env/
    │   ├── protocol.py             # 10 步环境动作预算契约与校验
    │   ├── twx.py                  # JVM 环境封装、JAR SHA256 校验、jdk4py 注入
    │   └── prompt.py               # Qwen3 chat 渲染、观察连续性（contextual）、动作解析与修复
    ├── data/
    │   ├── generate_instances.py   # 训练/开发/测试集确定性生成
    │   ├── build_expert.py         # 专家轨迹生成与 100% 环境重放校验
    │   ├── build_sft_turns.py      # turn 级 SFT 样本展开
    │   ├── validate_data.py        # 数据完整性、分折隔离与重放门禁
    │   ├── checksums.py            # SHA256 校验
    │   ├── generate_all.py         # 一键生成并校验主数据集
    │   ├── generate_selftest.py    # 生成与主测试集零重叠的独立替代自测集
    │   └── io_utils.py             # 规范化 JSON/JSONL 读写
    ├── train/
    │   ├── model.py                # 基模/LoRA 加载、保存与 CPU 权重合并
    │   ├── reward.py               # 回合奖励定义（支持消融权重配置）
    │   ├── rollout.py              # 批量并行环境采样引擎
    │   ├── sft.py                  # SFT 监督微调
    │   ├── grpo.py                 # GRPO 强化学习（支持断点续训与消融开关）
    │   ├── dpo.py                  # 环境反馈 DPO（collect 偏好采样 + train 训练）
    │   └── ablate.py               # GRPO 训练消融启动器
    ├── eval/
    │   ├── cli.py                  # 共享评测命令行契约
    │   ├── evaluate.py             # 单模型贪心评测器
    │   └── benchmark.py            # 助教四模型（Base/SFT/GRPO/DPO）统一评测与明细导出
    ├── scripts/
    │   ├── env.sh                      # 服务器共享环境变量与离线配置
    │   ├── setup_server.sh             # 用户级 JRE 安装与共享基模只读校验
    │   ├── gen_data.sh                 # Slurm CPU 生成主数据与独立替代测试集
    │   ├── sft.sh                      # Slurm SFT 训练脚本
    │   ├── grpo.sh                     # Slurm GRPO 训练脚本（自动续训）
    │   ├── dpo.sh                      # Slurm DPO 采样与训练脚本
    │   ├── eval_models.sh              # 助教四模型统一评测脚本（输出 4x2 矩阵与逐题明细）
    │   └── ablate_train.sh             # Slurm GRPO 消融实验脚本
    ├── tests/                          # 单元测试套件（无需加载权重即可运行）
    └── report/EXPERIMENTS.md           # 实验设置、指标定义与结果记录表
```

---

## 从项目根目录运行

所有命令均在 `run.py` 所在的目录执行。先在虚拟环境中安装 [依赖清单](requirements.txt) 里的包，评测时使用本地模型与内置的离线环境。

```bash
uv pip install -r src/requirements.txt
python run.py --help
```

将选定阶段的 `merged/` 目录中的完整权重、配置和分词器放到根目录的 `model/` 下后，可在已分配 GPU 的节点执行以下命令。示例使用项目的开发集，评测其他数据时请将 `--instances` 指向相同格式的 JSONL 文件。

```bash
python run.py --model-dir model \
  --instances src/datasets/instances/dev.jsonl \
  --output results/dev.jsonl --metrics results/dev.metrics.json
```

每行输入需要 `game`（`sorting` 或 `mapreader`）和 `seed`，可另给 `params`、`fold`、`id` 和 `task`。逐局动作与观察写入 `results/dev.jsonl`，汇总指标写入 `results/dev.metrics.json`。

### 课程交互接口

课程评测程序可从根目录的 `run.py` 导入 `Agent`。构造时传入本地完整模型目录，包含合并后的权重、配置和分词器。默认使用 CUDA，无可用 GPU 时回退到 CPU。模型在多局之间复用。

```python
from run import Agent

agent = Agent("model")
# 每局开始时调用一次，task 为 "sorting" 或 "mapreader"
agent.reset(task, task_description)
# 每轮传入课程环境当前的观察和合法动作
action = agent.act(observation, valid_actions)
```

调用方负责执行返回的动作，并在下一轮传入执行后的观察。每次 `reset` 都清空历史、初始观察和步数。课程接口没有独立的背包字段，提示词将它标为 `unknown`，保留完整的公开输入供原有提示词逻辑处理。该接口不会启动额外的游戏环境。

模型贪心生成动作，解析失败时最多重试一次。没有合法候选、重试后仍无法匹配、尚未开始新局或已返回 10 个动作时，`act` 返回 `None`。调用方应检查返回值后再执行动作。独立 CLI 仍按原流程使用环境提供的背包信息、记录无效动作并输出指标与轨迹。

## 服务器环境约定

- **基础模型权重**：直接只读加载课程服务器共享路径 **`/shared/models/Qwen3-4B`**（HuggingFace 格式，无需重复下载或复制到个人目录；可通过环境变量 `BASE_MODEL` 或 `--base-model` 覆盖）。所有 prompt 通过该模型的 chat template 渲染，固定 `enable_thinking=False`。
- **Python 与 Java**：使用虚拟环境 `$HOME/.venv/bin/python`（可通过 `PY` 覆盖）；无系统 Java 时由 `jdk4py` 提供用户级 JRE。
- **Slurm 调度**：开发容器无 GPU，所有训练与评测任务通过 `srun` / `sbatch` 提交，各脚本均已按实际耗时设置合理的 `--time` 上限以便调度器优先分配。

---

## 标准复现流水线

以下命令均在**课程服务器仓库根目录**（如 `cd ~/PRML_pj3`）执行：

### 1. 环境与基模检查（一次性）

```bash
bash src/scripts/setup_server.sh
```

验证用户级 JRE 可用，并确认共享基模 `/shared/models/Qwen3-4B/config.json` 可直接读取。

### 2. 生成完整数据（训练/验证/测试 + 独立替代自测集）

```bash
bash src/scripts/gen_data.sh
```

通过 Slurm 申请短时 CPU 资源依次完成：
1. `python -m src.data.generate_all`：生成 `src/datasets/instances/{sorting_train,mapreader_train,dev,test}.jsonl` 与 `src/datasets/sft/{sorting_expert,mapreader_expert,turns_train,turns_val}.jsonl`，与仓库内 [`src/datasets/expected_checksums.json`](datasets/expected_checksums.json) 逐文件比对 SHA256 并 100% 重放校验；
2. `python -m src.data.generate_selftest`：从 `test` 折剩余未使用的合法种子中生成与 `src/datasets/instances/test.jsonl` **零重叠**的独立替代测试集 `src/datasets/selftest/test_alt.jsonl`（默认 6 个难度桶各 20 题，共 120 题；可通过 `--per-bucket` 自定义规模），供本地/服务器自测助教评测流程。

### 3. 监督微调（SFT）

```bash
sbatch src/scripts/sft.sh
```

- 读取 `/shared/models/Qwen3-4B` 与 `src/datasets/sft/turns_train.jsonl` 训练 2 个 epoch（LoRA `r=32, alpha=64`）；
- 每 epoch 在 `src/datasets/instances/dev.jsonl`（200 题）上贪心评测，按最高开发集得分选模；
- 保存权重至 **`model/sft/adapter`**（LoRA）与 **`model/sft/merged`**（合并完整权重）。

### 4. 强化学习与偏好对齐（GRPO 与 DPO）

SFT 完成后，GRPO 与 DPO 均基于 `model/sft/adapter` 启动，**可利用组内 2 卡配额并行提交**：

```bash
# 4A) GRPO 强化学习（300 updates，若超时中断后再次提交将自动从 model/grpo/latest 续训）
sbatch src/scripts/grpo.sh

# 4B) 环境反馈 DPO（自动采集训练集同上下文偏好对至 src/datasets/dpo/preferences.jsonl 并训练）
sbatch src/scripts/dpo.sh
```

- **GRPO 产物**：**`model/grpo/adapter`** 与 **`model/grpo/merged`**（及 `model/grpo/result.json`）。
- **DPO 产物**：**`model/dpo/adapter`** 与 **`model/dpo/merged`**（及 `model/dpo/result.json`）。

---

## 助教四模型统一评测脚本

训练完成后，四个阶段的模型路径如下：

| 阶段 | 默认读取路径 | CLI 覆盖参数 |
|---|---|---|
| **基模（Base）** | `/shared/models/Qwen3-4B` | `--base-model` |
| **SFT 后** | `model/sft/merged`（若未合并自动回退 `model/sft/adapter`） | `--sft-model` |
| **GRPO 后** | `model/grpo/merged`（若未合并自动回退 `model/grpo/adapter`） | `--grpo-model` |
| **DPO 后** | `model/dpo/merged`（若未合并自动回退 `model/dpo/adapter`） | `--dpo-model` |

### 运行方式

```bash
# 方式 1：传入助教提供的测试集（交互式自动申请 1 张 GPU 并直接打印矩阵）
bash src/scripts/eval_models.sh \
  --instances /path/to/ta_test.jsonl \
  --output results/ta_eval_details.jsonl

# 方式 2：使用独立生成的替代自测集进行验证
bash src/scripts/eval_models.sh \
  --instances src/datasets/selftest/test_alt.jsonl \
  --output results/selftest_details.jsonl

# 方式 3：后台 Slurm 批处理提交（矩阵写入 logs/eval-models-<jobid>.log）
sbatch src/scripts/eval_models.sh \
  --instances /path/to/ta_test.jsonl \
  --output results/ta_eval_details.jsonl
```

在已分配 GPU 的节点内也可直接调用 Python 模块：

```bash
python -m src.eval.benchmark \
  --instances /path/to/ta_test.jsonl \
  --output results/ta_eval_details.jsonl
```

### 输入与输出格式约定

1. **输入测试集格式（`--instances`）**：
   - 支持标准 `.jsonl`（每行一个 JSON 对象）或 `.json`（对象数组）；
   - 每条样例包含：`game`（`"sorting"` 或 `"mapreader"`）、`seed`（整数），以及可选的 `params`（默认 `""`）、`fold`（默认 `"test"`）、`id`、`task`（缺省时自动读取环境 `reset` 生成的任务描述）和可选参考标签字段 `label` / `reference_actions`。
2. **终端输出（4 × 2 总体准确率矩阵）**：
   - **行（4 行）**：`基模 (Base)`、`SFT 后 (SFT)`、`GRPO 后 (GRPO)`、`DPO 后 (DPO)`；
   - **列（2 列）**：`Sorting`、`Map Reader` 两个游戏的总体准确率及成功题数占比。
3. **详细结果文件（`--output` 与 `.summary.json`）**：
   - `--output`（JSONL）：每条（模型 × 测试题）记录包含：
     - `model` / `model_label` / `model_dir`：当前评测的模型标识与路径；
     - `input`：题目输入（`task`、`initial_observation`、`initial_inventory`、`initial_valid_actions`）；
     - `prediction`：模型预测结果（`actions` 动作序列、`raw_outputs` 原始生成文本、`steps`、`final_score`、`invalid_actions`、`retries`）；
     - `label`：目标与参考标签（`target_success: true`、`target_score: 1.0` 以及评测外独立提取的环境参考动作序列 `reference_actions`，评测过程中模型完全不可见）；
     - `is_correct`：布尔值，任务是否成功完成；
     - `turns`：逐步交互明细（每步的 `prompt`、首次原始输出、修复重试输出、解析动作与环境反馈）。
   - `<output>.summary.json`：结构化保存 4×2 准确率矩阵、平均成功步数与无效动作率汇总。

### 单模型评测与可选消融

```bash
# 单模型评测入口
python run.py --model-dir model/grpo/merged \
  --instances src/datasets/instances/test.jsonl \
  --output results/grpo_test.jsonl --device cuda

# GRPO 训练消融（variant: baseline | no_sft | no_progress | no_invalid_penalty | no_kl | no_curriculum | g4）
sbatch src/scripts/ablate_train.sh no_progress --run-id ablation_v1

# Harness / Prompt 评测消融开关
python -m src.eval.evaluate --model-dir model/grpo/merged \
  --instances src/datasets/instances/dev.jsonl \
  --output results/ablation_no_retry.jsonl --no-retry
```

---

## 本地单元测试

无需 GPU 或模型权重即可在仓库根目录运行完整回归测试套件（覆盖观察连续性、动作预算契约、评测循环、消融开关、DPO 配对与掩码、四模型评测矩阵与明细格式）：

```bash
python -B -m unittest discover -s src/tests -v
```
