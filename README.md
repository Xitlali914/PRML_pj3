# PRML Project 3 · Training Language Models as Text-Game Agents

本项目使用 Qwen3-4B 在 TextWorldExpress 中完成 **Sorting**（按数量从小到大装箱）和 **Map Reader**（取回硬币并放入起点的箱子）。每局最多执行 10 个环境动作，两个任务的成功率各占总分的 50%。

**从仓库根目录 `PRML_pj3/` 运行以下命令。** 根据评测方式准备文件：

| 场景 | 入口 | 需要准备的内容 |
|---|---|---|
| 课程环境逐轮调用 | [`run.py` 中的 `Agent`](run.py) | `model/` 下的一份完整模型。课程环境提供观察和合法动作，无需测试文件 |
| 用文件评测一个模型 | `python run.py` | 一份模型和 UTF-8 JSONL 测试集 |
| 对比 Base、SFT、GRPO、DPO | [`eval_models.sh`](src/scripts/eval_models.sh) | 四份可加载的模型和同一份测试集，支持 JSONL 或 JSON 对象数组 |

## 1. 提交目录与模型格式

课程提交时保留以下结构。`run.py` 会导入 `src/` 中的模块，请一并保留源码和内置依赖。

```text
PRML_pj3/
├── README.md
├── run.py
├── report.pdf
├── model/                      # 最终选定的一个完整 Hugging Face 模型
│   ├── config.json
│   ├── generation_config.json  # 若导出时生成，一并保留
│   ├── model.safetensors       # 或分片索引和全部权重分片，见下文
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── ...                     # 聊天模板、词表等其余导出文件
└── src/
    ├── requirements.txt
    ├── paths.py
    ├── data/                   # 实例、专家轨迹、训练样本及校验
    ├── datasets/               # 校验清单及脚本生成的数据
    ├── env/                    # 游戏环境、提示词、动作解析
    ├── eval/                   # 单模型评测与四模型对比
    ├── train/                  # 模型加载、训练与权重合并
    ├── third_party/            # 离线 TextWorldExpress 与 Py4J
    ├── scripts/                # 课程服务器运行脚本
    ├── tests/
    └── report/
```

训练脚本会在 `model/sft/merged/`、`model/grpo/merged/` 或 `model/dpo/merged/` 导出完整模型。**制作提交包时，将选定的一个 `merged/` 目录里的全部文件复制到提交包的 `model/` 下**，使 `model/config.json` 能直接读取。保留原训练目录，避免混入其他阶段的权重。

- 若权重分片保存，需同时提供 `model.safetensors.index.json` 和索引中列出的所有 `model-xxxxx-of-yyyyy.safetensors` 文件。分片数量以实际导出为准。
- `Agent("model")` 直接读取该目录，不会搜索子目录。仅放入 `model/merged/` 或 LoRA 文件无法满足该调用。目录中存在 `adapter_config.json` 时，`Agent` 会拒绝加载。
- [`.gitignore`](.gitignore) 排除了模型权重和生成的数据。单独克隆仓库后，需另行放入导出的模型或按第 6 节训练。

## 2. 运行环境

使用 Python 3.10 或更高版本。以下示例使用课程服务器的虚拟环境。已有依赖时可跳过安装。

```bash
source "$HOME/.venv/bin/activate"
uv pip install -r src/requirements.txt
python run.py --help
```

依赖版本见 [`src/requirements.txt`](src/requirements.txt)。模型和分词器从本地读取。文件评测还会启动仓库内置的 TextWorldExpress 1.1.0，使用 `jdk4py` 提供的 Java 运行环境。课程服务器的开发容器没有 GPU，请在 Slurm 分配的计算节点运行模型推理。下文的 `srun` 和 `sbatch` 示例从开发容器提交。

## 3. 课程交互接口

外部评测程序负责创建游戏环境、执行动作和计分。每个模型只需初始化一次，每局开始调用 `reset`，随后每轮调用 `act`。

```python
from run import Agent

agent = Agent("model")
agent.reset("mapreader", "Take the coin from the studio and put it in the box in the cubicle.")
action = agent.act(
    observation="You are in the cubicle. To the North you see the studio.",
    valid_actions=["inventory", "read map", "move north", "look around"],
)
```

- `reset(task, task_description)` 接受 `"sorting"` 或 `"mapreader"` 和任务描述，清空上一局的历史、初始观察及步数。
- `act(observation, valid_actions)` 接受观察字符串和合法动作字符串列表，返回列表中的一个原始动作字符串。调用方执行该动作，再将新的观察和候选列表传回。未初始化本局、候选为空、重试后仍无法匹配或已返回 10 个动作时，返回 `None`。
- 该接口不单独接收背包字段，提示词将其标为 `unknown`。`Agent` 不会自行启动游戏环境或写结果文件。

推理时关闭 Qwen3 的思考模式，贪心生成最多 48 个新 token。默认保留最近 6 轮历史，读图时把此前可见的房间描述与地图一起呈现。候选动作匹配失败时，模型最多重新生成一次。重试本身不消耗环境动作。

## 4. 用测试文件评测一个模型

### 测试文件放在哪里

建议在根目录执行 `mkdir -p runs/inputs`，将外部测试集保存为 **`PRML_pj3/runs/inputs/ta_test.jsonl`**。`runs/` 已被 Git 忽略。也可将文件保存在其他位置，显式传入 `--instances` 的相对路径或绝对路径。

请勿覆盖项目的 `src/datasets/instances/test.jsonl`，也不要向 `src/datasets/instances/` 或 `src/datasets/sft/` 添加其他文件。[数据校验脚本](src/data/checksums.py) 会检查这两个目录中的所有文件，额外文件会触发 `unexpected file`。

### 测试文件怎么写

`python run.py` 使用 **UTF-8 JSONL**，每行一个完整的 JSON 对象，一行代表一局。行间不加逗号，最外层不加方括号。以下两行取自项目测试集，仅保留复现游戏所需的字段和标识：

```jsonl
{"id":"sorting-test-020000","game":"sorting","seed":20000,"fold":"test","params":""}
{"id":"mapreader-test-00-020000","game":"mapreader","seed":20000,"fold":"test","params":"numLocations=6,maxDistanceApart=1,maxDistractorItemsPerLocation=0"}
```

| 字段 | 类型 | 要求 |
|---|---|---|
| `game` | 字符串 | 必填，只能为 `"sorting"` 或 `"mapreader"` |
| `seed` | 整数 | 必填，使用出题方给定的环境种子 |
| `fold` | 字符串 | 默认 `"test"`。复现开发集时使用 `"dev"` |
| `params` | 字符串 | 默认 `""`。原题带有参数时请完整保留，尤其是 Map Reader 的地图生成参数 |
| `id` | 字符串 | 可选，建议每局唯一，便于区分同种子、不同参数的实例 |
| `task` | 字符串 | 可选，自然语言任务描述。缺省或为空时读取环境生成的描述 |

评测器根据 `game`、`seed`、`fold` 和 `params` 重建游戏，逐轮从环境获取观察、背包和合法动作。仅提供静态观察文本无法复现游戏。无需填写参考答案。若收到的是 JSON 对象数组，请先将每个对象单独写成一行，或使用第 5 节的四模型入口。

### 运行与输出

```bash
srun -p train --gres=gpu:1 -t 01:00:00 "$HOME/.venv/bin/python" run.py \
  --model-dir model \
  --instances runs/inputs/ta_test.jsonl \
  --output results/ta_test.jsonl \
  --metrics results/ta_test.metrics.json
```

已在 GPU 节点时，可直接从 `python run.py` 开始执行并保留以上参数。若在训练仓库中评测某个阶段，可将 `--model-dir` 改为该阶段的 `merged/` 路径。命令行也支持传入含分词器的 `adapter/`，并用 `--base-model /shared/models/Qwen3-4B` 指定匹配的基模。

| 输出 | 内容 |
|---|---|
| `results/ta_test.jsonl` | 每局一条记录，包括实例标识、成功与失败标志、环境得分、步数、动作序列、每步反馈、无效动作数、解析失败数及重试次数 |
| `results/ta_test.metrics.json` | 分任务统计局数、成功率、成功时平均步数、无效动作比例、解析失败数及重试次数，并给出 `overall` 汇总 |

省略 `--metrics` 时，脚本将 `--output` 的扩展名替换为 `.metrics.json`。评测结束后统一写文件，同名结果会被覆盖。`overall.score` 固定按两项任务成功率各 50% 计算，缺失的任务按 0 计。只测一个任务时请查看该任务的 `success_rate`。

与课程接口不同，命令行评测使用环境提供的实际背包。若重试后仍未匹配到合法动作，评测器会将最后的候选交给环境，并分别记录解析失败和环境判定的无效动作。

## 5. 在同一测试集上对比四个模型

[四模型评测器](src/eval/benchmark.py) 在一张 GPU 上依次加载四个模型。仅有最终提交模型时，使用第 3 或第 4 节的入口即可。

| 阶段 | 默认路径 | 覆盖参数 |
|---|---|---|
| Base | `/shared/models/Qwen3-4B` | `--base-model` |
| SFT | `model/sft/merged/` | `--sft-model` |
| GRPO | `model/grpo/merged/` | `--grpo-model` |
| DPO | `model/dpo/merged/` | `--dpo-model` |

训练阶段的默认 `merged/` 缺少可用配置时，脚本会尝试同阶段的 `adapter/`。测试集可直接复用第 4 节的 JSONL，也可使用由同样字段组成的 JSON 对象数组。请明确指定 `--instances`，避免误用默认自测集。

```bash
mkdir -p logs
sbatch src/scripts/eval_models.sh \
  --instances runs/inputs/ta_test.jsonl \
  --output results/ta_eval_details.jsonl
```

- `logs/eval-models-<jobid>.log` 打印四个模型在两个任务上的成功率及成功局数。
- `results/ta_eval_details.jsonl` 每个模型、每局一条记录，包含初始输入、预测、参考标签、是否成功及逐轮提示词、首次回答、重试回答和环境反馈。参考标签在推理之外收集，不传给模型。
- `results/ta_eval_details.summary.json` 保存准确率矩阵和各项指标。可用 `--summary` 指定其他路径。

## 6. 从基模复现训练

仅评测已有完整模型时可跳过本节。以下命令在课程服务器的仓库根目录执行。脚本默认使用 `$HOME/.venv/bin/python` 和 `/shared/models/Qwen3-4B`，可通过 `PY` 和 `BASE_MODEL` 覆盖。

### 生成并校验数据

```bash
bash src/scripts/setup_server.sh
bash src/scripts/gen_data.sh
```

第一步检查 Java 和基模配置，创建 `logs/`、`results/` 和 `model/`。第二步生成数据，与[校验清单](src/datasets/expected_checksums.json)逐文件比对 SHA256，重放全部 1,500 条专家轨迹，并将校验结果写入 `src/datasets/validation_report.json`。

| 数据 | 生成位置 |
|---|---|
| 训练实例 | `src/datasets/instances/sorting_train.jsonl`、`src/datasets/instances/mapreader_train.jsonl` |
| SFT 训练与验证样本 | `src/datasets/sft/turns_train.jsonl`、`src/datasets/sft/turns_val.jsonl` |
| 开发集与项目测试集 | `src/datasets/instances/dev.jsonl`、`src/datasets/instances/test.jsonl`，各 200 局 |
| 独立自测集 | `src/datasets/selftest/test_alt.jsonl`，120 局，与项目测试集无重叠 |

### 训练 SFT

```bash
sbatch src/scripts/sft.sh
```

SFT 从基模创建 LoRA，默认训练 2 轮。每轮将 10,499 条训练样本分为 2,625 个微批，每个微批最多 4 条。每累积 4 个微批更新一次参数，轮末不足 4 个微批也会更新，因此每轮更新 657 次，共 1,314 次。每轮在 200 局开发集上评测，按两项任务的平均成功率选模。训练日志见 `model/sft/sft_log.jsonl`，各轮指标见 `results/sft_epoch1.metrics.json` 和 `results/sft_epoch2.metrics.json`。

### 分别训练 GRPO 和 DPO

等待 SFT 作业成功完成并生成 `model/sft/adapter/` 后，再按需提交以下两个独立作业。两者都从选定的 SFT 适配器出发，可以并行运行。`sft.sh` 不会自动提交后续作业。

```bash
sbatch src/scripts/grpo.sh
sbatch src/scripts/dpo.sh
```

- GRPO 默认运行 300 次采样迭代。若存在 `model/grpo/latest/`，脚本会从该检查点续训。
- DPO 在 `src/datasets/dpo/preferences.jsonl` 不存在时采集训练集偏好对，随后训练 1 轮。已有偏好数据会被复用，训练前会校验其元数据与 SFT 适配器是否匹配。

三个训练阶段各自将适配器、合并模型和结果保存到 `model/<阶段>/adapter/`、`model/<阶段>/merged/` 和 `model/<阶段>/result.json`。Slurm 日志位于 `logs/<阶段>-<jobid>.log`，阶段名为 `sft`、`grpo` 或 `dpo`。

## 7. 本地单元测试

安装依赖后，在仓库根目录运行以下命令。测试无需加载真实模型权重。

```bash
python -B -m unittest discover -s src/tests -v
```
