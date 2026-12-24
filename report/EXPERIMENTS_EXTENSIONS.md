# 实验报告（导航输入与恢复训练拓展 v1.0）

> 本报告记录 2026-11-29 在封存版本 `v1.0` 基础上开展的输入改进、恢复训练与小规模探索。
> 动作修复重试、进度奖励两项消融由其他成员负责，不在本轮重复执行。
> 最终采用原 GRPO 权重与 `contextual` 输入；恢复训练权重及其他输入变体未采用。
> 2026-12-02 约束复审：撤下非模型前缀驱动的诊断，相关代码、数据和成绩已删除；本报告仅保留正常起点模型评测。

## 0. 结论摘要

| 方向 | 模型 / 设置 | 主要结果 | 决定 |
|---|---|---|---|
| 最近历史与地图优先选择 | 原 GRPO，19 个定向实例 | 两组均 9/19，动作轨迹相同，最长输入 629 token | 不扩大实验，不进入训练 |
| 候选动作顺序 | 原 SFT，24 个实例、两种排列 | 两种排列均 23/24，动作轨迹相同 | 不进行排列增强训练 |
| 观察连续性 `contextual` | 原 GRPO，不更新参数 | 原 Map dev 99/100，新导航条件 118/120 | **采用，已接入项目** |
| 更长历史 `persistent` | 原 GRPO，不更新参数 | 原 Map dev 99/100，新导航条件 118/120；相对 contextual 2 题改善、2 题回退 | 不作为默认策略 |
| 恢复数据继续 SFT | 从 GRPO adapter 初始化，与普通专家继续 SFT 对照 | 正常新导航 119/120 → 114/120 | 不采用新权重，不追加训练 |

`contextual` 在原 Map dev 上相对已有输出新增成功 8 题、回退 1 题，净增 **7 个百分点**。
这是输入信息连续性的改进，不作为新的参数训练方法。新导航条件未运行旧输入策略，
因此 118/120 不能解释为相对旧策略的泛化增益。

恢复训练使正常导航退化，未满足整体任务优化目标；已撤下诊断不作为能力收益证据。
本轮实际消耗 **4696 GPU·秒，约 1.30 卡时**。全部作业已结束。

原主实验见 [`EXPERIMENTS.md`](EXPERIMENTS.md)，本轮汇总数值、逐题变化及作业信息见
[`extension_metrics.json`](extension_metrics.json)。

---

## 1. 服务器与实验环境

| 项 | 值 |
|---|---|
| 登录 | `ssh -p 20018 g19@180.163.52.129` |
| 项目 | `/home/g19/PRML_pj3` |
| 本轮独立目录 | `/home/g19/navigation_research` |
| GPU | Slurm 单卡任务，RTX 4090 D 24GB；最多同时运行两组 |
| Python | `/home/g19/.venv/bin/python`，沿用原项目环境 |
| 输入研究模型 | `model/grpo/merged`；动作顺序探索使用 `model/sft/merged` |
| 训练初始化 | `model/Qwen3-4B` + `model/grpo/adapter` |
| 评测生成 | greedy，每步最多 48 token，`enable_thinking=False` |
| 动作预算 | 每实例最多 10 次环境动作，全部由模型生成；无效动作同样计数 |
| 其他机制 | 沿用已有动作解析与一次修复重试；未改变奖励函数 |
| 训练 seed | 421，单次训练；未执行多 seed 复核 |

本轮直接使用已有模型及训练/验证数据，只分析优化目标相关的旧轨迹，
没有重新运行原始输入基线，也没有评测本地最终 test 或课程官方测试集。
新增代码、模型和输出在独立目录中生成，未覆盖原模型。

---

## 2. 旧轨迹中的导航问题

### 分析入口

```bash
source /home/g19/PRML_pj3/scripts/env.sh
python /home/g19/navigation_research/analyze_existing.py \
  --repo-root /home/g19/PRML_pj3 \
  --output /home/g19/navigation_research/existing_navigation.json
```

输入为现有 `sft_epoch1.jsonl`、`grpo_update250.jsonl`，通过实例 ID 关联 dev 难度。
此过程读取旧输出，不调用模型生成。

### 结果汇总

| 旧输出 | d=1，n=34 | d=2，n=33 | d=3，n=33 | Map Reader 合计 |
|---|---|---|---|---|
| SFT epoch 1 | 34/34 | 30/33 | 26/33 | 90/100 |
| GRPO update 250 文件 | 34/34 | 33/33 | 25/33 | 92/100 |

当前服务器 `grpo_update250.jsonl` 逐题计数为 92/100，原封存报告表格记录为 91%。
本轮相关比较采用实际取得的同题输出，原封存表格保留；没有另行追查这一历史差异。

GRPO 的 8 个失败均为 d=3。其中 7 个已经取到硬币，但未在预算内完成返回与入箱；
轨迹中常见出发后移动错误、折返，再继续正确路径。

Map Reader 专家正常流程的动作数为：

```text
read map + 去程 d 步 + take coin + 返程 d 步 + put coin in box = 2d + 3
```

d=3 正常需要 9 步，一次走错再返回通常增加 2 步，因而超过 10 步预算。
“已经取到硬币但未成功”不等于错误一定发生在返程，早期绕路也会导致最后预算耗尽。

### 输入信息观察

初始房间观察包含当前位置与方向，例如“向西是图书馆”；`read map` 的返回文本只包含
房间之间的连接关系，不回显起点方向。原历史仅保存动作执行后的观察，
因此读图后的输入可能有地图而没有之前已经看到的出发方向。

另一次旧轨迹输入重建观察到，GRPO 返程的 288 次相关决策中，有 93 次已看不到地图连接行。
这项重建没有旧输出中未保存的逐步背包与合法动作，使用空字段代替；
因此仅用于说明历史截断现象，不能作为完整 prompt 的精确计数或失败因果证明。

### 存放位置

```text
/home/g19/navigation_research/existing_navigation.json
```

---

## 3. 历史信息选择探索

### 研究设置

在共同的新输入布局中保留初始观察、当前观察、背包、合法动作和完整动作历史，
仅比较过去观察的选择规则：

- `recent`：按最近优先填充剩余 token 预算；
- `memory`：优先保留已经执行 `read map` 得到的观察，其余最近优先；
- 总 prompt 上限均为 1536 token；只使用截至当前步骤已经观察到的原文。

选择旧 GRPO 的失败题，再补充按距离抽取的实例，去重后为 19 个世界。
该集合刻意包含难题，不用于估计完整开发集成功率。

### 复现命令

```bash
python /home/g19/navigation_research/memory_probe.py \
  --repo-root /home/g19/PRML_pj3 \
  --model-dir /home/g19/PRML_pj3/model/grpo/merged \
  --instances /home/g19/PRML_pj3/data/instances/dev.jsonl \
  --output-dir /home/g19/navigation_research/memory_pilot \
  --strategies recent,memory \
  --per-distance 4 \
  --include-failures /home/g19/PRML_pj3/results/grpo_update250.jsonl
```

GPU 命令通过 Slurm 执行；作业脚本为 `run_memory_pilot.sh`。

### 结果汇总

| 策略 | d=1，n=4 | d=2，n=4 | d=3，n=11 | 合计 | 回合总耗时 |
|---|---|---|---|---|---|
| recent | 4/4 | 2/4 | 3/11 | 9/19 | 60.78s |
| memory | 4/4 | 2/4 | 3/11 | 9/19 | 60.01s |

两组动作轨迹完全相同，最长 prompt 为 629 token，没有出现超过 1536 token 的信息竞争。
共同布局同时改变了模型熟悉的输入组织，不能把该试点结果单独归因于某种记忆策略。

观察：

1. 此规模和地图条件下，预算选择机制没有体现差异；
2. 19 题是定向诊断集合，9/19 不能与完整 dev 的成绩直接对比；
3. 保留更多文本或改用新布局本身，不保证冻结模型表现改善。

决定：停止扩大该布局实验，不做 `recent` / `memory` 的继续训练。
`uniform` 均匀分配策略虽有代码原型，但本轮没有提交对应模型评测，不报告其效果。

### 存放位置

```text
/home/g19/navigation_research/memory_pilot/
├── selection.json
├── recent.jsonl
├── memory.jsonl
└── summary.json
```

---

## 4. 候选动作顺序探索

### 研究设置

假说为模型可能依赖合法动作列表中的位置。仅打乱 `Valid actions` 的展示顺序，
环境、动作集合、提示格式、解析、greedy 生成及一次修复重试保持相同。

使用原 SFT 合并模型，按任务和难度平衡选择每任务 12 题：
Sorting 的 size3/4/5 各 4 题，Map Reader 的 d1/2/3 各 4 题。
每题运行两种由实例 ID、步数与 seed 确定的排列，seed 为 1234、1235，共 48 个回合。

### 复现命令

```bash
python /home/g19/navigation_research/order_probe.py \
  --repo-root /home/g19/PRML_pj3 \
  --model-dir /home/g19/PRML_pj3/model/sft/merged \
  --instances /home/g19/PRML_pj3/data/instances/dev.jsonl \
  --output-dir /home/g19/navigation_research/order_pilot \
  --per-game 12 --variants shuffle0 shuffle1 --save-text
```

### 结果汇总

| 排列 | Sorting | Map Reader | 总体 | 无效动作率 | retries |
|---|---|---|---|---|---|
| shuffle0 | 12/12 | 11/12 | 23/24 | 0.54% | 1 |
| shuffle1 | 12/12 | 11/12 | 23/24 | 0.54% | 1 |

24 对实例的首动作和完整动作序列均相同。两种排列之间未观察到行为差异。

决定：不开展候选动作排列增强训练。该结果仅覆盖小样本与两种排列，
不能证明模型对任意排列都不敏感；也没有为本试点重新运行原顺序基线。

### 存放位置

```text
/home/g19/navigation_research/order_pilot/
├── episodes.jsonl
├── paired_instances.jsonl
├── run_config.json
└── summary.json
```

---

## 5. 观察连续性输入改进

### 方法

采用模型熟悉的原 prompt 结构，在 `read map` 返回地图时，将此前最近一次公开房间描述
与地图原文一起呈现；历史中的读图观察也与当时已经看到的房间描述配对。
按时间顺序处理，旧地图不会使用其后才出现的房间信息。

```text
改进前：当前观察 = 地图连接关系
改进后：当前观察 = 最近已见房间描述（包含方向） + 地图连接关系
```

只复制公开文本，不计算路线、不提供正确方向、不读取隐藏属性。
仍使用总输入 1536 token、最近 6 条历史、每条历史观察最多 120 token 的限制。
模型为原 `model/grpo/merged`，未更新权重。

### 复现命令

本轮独立实验入口：

```bash
python /home/g19/navigation_research/memory_probe.py \
  --model-dir /home/g19/PRML_pj3/model/grpo/merged \
  --instances /home/g19/PRML_pj3/data/instances/dev.jsonl \
  --output-dir /home/g19/navigation_research/contextual_dev \
  --strategies contextual --per-distance 34
```

### 结果汇总（Map Reader dev 100）

| 输入 | d=1，n=34 | d=2，n=33 | d=3，n=33 | 合计 |
|---|---|---|---|---|
| 已有原输入输出 | 34/34 | 33/33 | 25/33 | 92/100 |
| contextual | 34/34 | 33/33 | 32/33 | **99/100** |

- 逐题新增成功 8 题、回退 1 题，净增 7 题；
- 成功平均步数 6.96，100 题回合总耗时 179.70s，平均约 1.80s/题；
- 最长 prompt 565 token，没有通过超长输入获得结果；
- 最终无效动作率 0.57%，共 12 次格式修复重试；成功率提高不等于所有输出都合法；
- 原输入一栏来自既有文件，不是本轮同时重跑的对照；
- 该结果只统计 Map Reader，未拼接旧 Sorting 分数来生成未经完整评测的“新总体”。

### 新导航条件

新增 120 道 dev 题，标准条件与扩展条件分别 60 题，各含 d1/d2/d3 各 20 题。

| 条件 | 房间数与干扰物组合 | seed 起点 | 数量 |
|---|---|---|---|
| standard | (6,0)、(8,1)、(10,2) | 10500 | 60 |
| expanded | (12,3)、(14,3)、(14,2) | 10700 | 60 |

固定 `maxDistanceApart=3`，实际距离仅保留 1–3；通过程序专家重放确认在 10 步内可解。
数据构建尝试过 4 个干扰物，但环境上限为 3，因此正式清单采用上表设置，
没有对不支持的配置训练或评测。程序专家只用于离线可解性检查，不进入模型评测决策。

```bash
python /home/g19/navigation_research/build_navigation_eval.py \
  --repo-root /home/g19/PRML_pj3 \
  --output /home/g19/navigation_research/navigation_confirm.jsonl \
  --per-distance 20 --seed-start 10500

python /home/g19/navigation_research/memory_probe.py \
  --model-dir /home/g19/PRML_pj3/model/grpo/merged \
  --instances /home/g19/navigation_research/navigation_confirm.jsonl \
  --output-dir /home/g19/navigation_research/contextual_confirm \
  --strategies contextual
```

| 条件 | n | 成功率 | 说明 |
|---|---|---|---|
| standard | 60 | 100%（60/60） | 新验证 seed、原规模范围 |
| expanded | 60 | 96.67%（58/60） | 更大地图 / 更多干扰物 |
| **总体** | **120** | **98.33%（118/120）** | 成功平均步数 6.97，无效动作率 0.24% |

决定：采用 `contextual`。它在原 dev 取得明确的同题改善，在新增条件上保持较高成功率。
新条件未评测原始输入，不能据此计算相对原输入的泛化增益；该项不是严格训练组合留出实验。

### 存放位置

```text
/home/g19/navigation_research/contextual_dev/{contextual.jsonl,summary.json}
/home/g19/navigation_research/contextual_comparison.json
/home/g19/navigation_research/navigation_confirm.jsonl
/home/g19/navigation_research/contextual_confirm/{contextual.jsonl,summary.json}
```

---

## 6. 更长历史保留探索

### 方法与动机

`contextual` 剩余失败题中可见地图历史被 120-token 限制截短，目标附近连接未完整保留。
该现象提供截断线索，但不能直接证明它就是唯一失败原因。

`persistent` 继续保持原 prompt 结构，当前读图观察配上最近房间描述；
历史窗口从 6 条扩大到 10 条，每条观察从 120 提高到 256 token，总预算仍为 1536。
与 contextual 的实现区别还包括：历史中保留地图原文，不重复拼接房间描述，
因此这不是只改一个长度参数的严格单因素消融。

### 复现命令

```bash
python /home/g19/navigation_research/memory_probe.py \
  --model-dir /home/g19/PRML_pj3/model/grpo/merged \
  --instances /home/g19/PRML_pj3/data/instances/dev.jsonl \
  --output-dir /home/g19/navigation_research/persistent_dev \
  --strategies persistent --per-distance 34

python /home/g19/navigation_research/memory_probe.py \
  --model-dir /home/g19/PRML_pj3/model/grpo/merged \
  --instances /home/g19/navigation_research/navigation_confirm.jsonl \
  --output-dir /home/g19/navigation_research/persistent_confirm \
  --strategies persistent
```

### 结果汇总

| 输入 | 原 dev / 100 | 新 standard / 60 | 新 expanded / 60 | 新条件合计 / 120 |
|---|---|---|---|---|
| contextual | 99 | 60 | 58 | 118 |
| persistent | 99 | 59 | 59 | 118 |

新条件下，persistent 相对 contextual 新增成功 2 题、回退 2 题，净增为 0。
输入 token 总量从 304851 增至 321675，约增加 5.5%；无效动作率从 0.24% 增至 0.59%。

决定：不采用为默认输入。更长历史没有带来整体成功率提升，保留较简单的 contextual。
两种方案都在原 dev 达到 99/100，不代表它们在每道题上的行为完全相同。

### 存放位置

```text
/home/g19/navigation_research/persistent_dev/{persistent.jsonl,summary.json}
/home/g19/navigation_research/persistent_confirm/{persistent.jsonl,summary.json}
/home/g19/navigation_research/final_recommendation.json
```

---

## 7. 偏离状态恢复训练

### 研究思路

原 SFT 专家数据主要来自最短成功轨迹，模型走错后访问的状态缺少专门训练覆盖。
本轮尝试补充“已经走偏，如何继续成功”的监督样本，检查能否改善策略恢复。
这是游戏状态层面的恢复，不是动作输出格式修复，也未改变进度奖励。

### 数据构建

1. 从 train fold 中选取属于 SFT train 划分的 Map Reader 专家世界，距离 d≤2；
2. 在读图之后或拿到硬币之后，执行一个合法、不同于原专家下一步的移动；
3. 以反向移动回到原分支点，再接原专家后缀，构造可成功的恢复轨迹；
4. 扰动动作只出现在历史，恢复后缀才作为正确动作标签；
5. 完整重放，要求成功且“前缀 + 扰动 + 后缀”不超过 10 次动作。

这里的“偏离”指离开原专家轨迹，不保证所有扰动方向在图上都劣于原方向。
d=3 的正常路径已需要 9 步，通常容不下一次往返误走，因此本轮优先 d1/d2。

```bash
python /home/g19/navigation_research/build_recovery.py \
  --repo-root /home/g19/PRML_pj3 \
  --output-dir /home/g19/navigation_research/recovery_data \
  --max-worlds 240 --seed 421
```

| 数据 | 数量 | 说明 |
|---|---|---|
| 基础训练世界 | 240 | 仅 train，且来自原 SFT train 侧 |
| 成功偏离轨迹 | 357 | d1=197，d2=160 |
| 恢复目标 turn | 1595 | 不把扰动动作作为标签 |
| 没有可选偏离出口 | 127 次候选 | 未构造该分支样本 |
| 两组共享保持数据 | 2400 turn | 原 Sorting / Map Reader 各 1200 |
| 每组训练数据 | 3995 turn | 共享数据 + 1595 个目标样本 |

普通对照组采用同世界正常专家后缀，打乱后循环补足至与恢复组相同的目标 turn 数。
因此样本数相同，但对照中可能有重复 turn；这是本次预算匹配方式的限制。
原世界的所有恢复样本仍属于训练数据，没有从 dev 失败题构造训练标签。

### 复现命令

普通对照与恢复组分别运行，`ARM` 为 `control` / `recovery`：

```bash
ARM=recovery
python /home/g19/navigation_research/train_extension.py \
  --repo-root /home/g19/PRML_pj3 \
  --base-model /home/g19/PRML_pj3/model/Qwen3-4B \
  --init-adapter /home/g19/PRML_pj3/model/grpo/adapter \
  --train-data /home/g19/navigation_research/recovery_data/${ARM}_train.jsonl \
  --output-dir /home/g19/navigation_research/train_${ARM} \
  --max-updates 250 --epochs 1 --lr 1e-5 --prompt-policy contextual
```

### 训练配置

| 项 | 值 |
|---|---|
| 初始化 | 原 GRPO adapter，基座参数冻结 |
| 方法 | 监督继续微调 LoRA，不是新增 GRPO 阶段 |
| 输入 | 两组都使用 contextual |
| 标签 | 仅目标动作 token 计算损失 |
| epoch / update | 1 epoch，250 次优化更新 |
| micro-batch / 梯度累积 | 2 / 8，有效 batch 16，最后一批不足 16 |
| lr / 调度 | 1e-5，cosine，12 个 warmup update |
| 优化器 | AdamW，weight decay 0.01，梯度裁剪 1.0 |
| LoRA | 沿用原 adapter：r=32，alpha=64，dropout=0.05 |
| 精度 | bf16、gradient checkpointing |
| seed | 两组均 421 |
| 选择 | 两组都评测训练结束产物；未按中间 dev 选择 checkpoint |

### 训练量与资源

| 项 | 普通专家对照 | 恢复训练 |
|---|---|---|
| turn | 3995 | 3995 |
| 数据输入 token | 1348290 | 1379982 |
| 数据目标 token | 43815 | 43595 |
| 实际非 padding 训练 token（输入+目标） | 1392105 | 1423577 |
| 更新次数 | 250 | 250 |
| 训练耗时 | 730.84s | 703.88s |
| 峰值显存 | 9.86GB | 9.91GB |

输入 token 相差约 2.4%，因此只称样本数与更新预算匹配，不称严格等 token。
上述训练耗时不含后续评测，作业总时长另列于第 10 节。

### 存放位置

```text
/home/g19/navigation_research/recovery_data/
├── control_train.jsonl
├── recovery_train.jsonl
├── recovery_episodes.jsonl
├── generation.json
└── label_path_analysis.json

/home/g19/navigation_research/train_{control,recovery}/
├── adapter/
├── config.json
├── train_log.jsonl
└── result.json
```

---

## 8. 恢复训练的评测与决定

### 正常起点任务

两组新 adapter 都使用 contextual，在原 Map dev 和第 5 节固定的新导航清单上评测。

```bash
ARM=recovery
python /home/g19/navigation_research/memory_probe.py \
  --model-dir /home/g19/navigation_research/train_${ARM}/adapter \
  --base-model /home/g19/PRML_pj3/model/Qwen3-4B \
  --instances /home/g19/navigation_research/navigation_confirm.jsonl \
  --output-dir /home/g19/navigation_research/train_${ARM}/navigation_confirm \
  --strategies contextual
```

| 正常任务 | 普通专家对照 | 恢复训练 | 恢复组相对变化 |
|---|---|---|---|
| 原 Map dev，100 题 | 99/100 | 96/100 | 新增 0、回退 3 |
| 新 standard，60 题 | 60/60 | 58/60 | −2 题 |
| 新 expanded，60 题 | 59/60 | 56/60 | −3 题 |
| 新条件合计，120 题 | **119/120** | **114/120** | 新增 0、回退 5 |

按距离看，新导航题每个距离各 40 题：两组 d1/d2 均为 40/40，
d3 则为 39/40 → 34/40。普通 dev 中的三题回退也均为 d3。

新条件正常导航：普通组成功平均步数 6.98，恢复组 6.89，最终无效动作率均为 0。
成功集合不同，不能用 6.89 较小来抵消成功率下降或证明恢复组更高效。

### 配对分析

只保留正常起点、所有动作由模型产生的结果。新导航120个世界，恢复组相对普通组
成功率变化为 −4.17 个百分点，4000 次配对bootstrap的95%区间为 [−8.33，−0.83]。
区间仅反映实例变化，不代表不同训练seed下的稳定性。

曾用程序执行给定前缀后再让模型行动的诊断，虽在此前单列展示，仍不满足本轮严格保留
“整局动作由模型产生”的要求。其实现、数据、输出和派生成绩已在约束复审时删除，不进入任何有效比较。

### 标签与行为观察

1. 恢复组在正常长路径中更易出现额外回头，整体成功率下降；
2. 构造采用“先返回原分支点，再接原专家路径”，不总是偏离状态的最短续行；
3. 离线检查 357 条轨迹，有 328 条第一步折返符合最短路进展，29 条不符合；
4. 这些现象与训练偏向折返的解释一致，但尚未通过独立消融证明因果；
5. 本轮只保留正常起点评测，不能据此宣称自然错误恢复能力已经提升。

决定：不采用恢复组权重，也不以对照组多出的单题成功选用普通继续训练权重。
保留原 GRPO + contextual，停止扩大该恢复数据构造方式；未追加其他 seed。
正常导航回退后取消剩余 Sorting 评测，只有不完整的普通组输出，不报告 Sorting 完整成绩或新总体分数。

### 存放位置

```text
/home/g19/navigation_research/train_{control,recovery}/dev_eval/
/home/g19/navigation_research/train_{control,recovery}/navigation_confirm/
/home/g19/navigation_research/training_summary.json
```

---

## 9. 输入改进的项目接入

本轮采用第 5 节的 contextual，沿用原权重与历史长度限制。

| 位置 | 接入内容 |
|---|---|
| `code/env/prompt.py` | 将历史中的地图与当时最近的公开房间描述配对，再按原规则渲染和截断 |
| `code/eval/evaluate.py` | 每实例 reset 后保存初始观察，默认使用 contextual |
| `code/train/rollout.py` | 每条 rollout 独立保存初始观察，生成时共用同一处理 |
| `code/train/sft.py` | 旧数据从同轨迹第 0 步取得初始公开观察；新数据优先使用显式字段 |
| `code/train/{sft,grpo}.py` | 训练配置记录 `observation_context=contextual` |

SFT 不重建冻结数据文件或改变预期哈希。原数据按完整轨迹划分，初始观察来自该轨迹的过去状态，
不会读取后续观察或专家答案。没有初始字段且当前数据片段也没有第 0 步的外部 turn 数据，
只能保留原渲染；这类数据若要完整使用改进，需显式提供 `initial_observation`。

当前默认评测入口：

```bash
python -m code.eval.evaluate \
  --model-dir model/grpo/merged \
  --instances data/instances/dev.jsonl \
  --output results/grpo_contextual_dev.jsonl \
  --device cuda
```

为保留旧实验的可复现性，评测支持 `--observation-context legacy`；
该选项仅用于选择原输入方式，本轮没有因此重跑原始基线。
Sorting 没有地图观察，按相同规则处理时输入不发生变化。
动作上限、greedy 生成、解析、奖励及队友的修复重试代码不在本次改动范围内。

采用的输入处理经过公开信息时间顺序、跨实例隔离、Sorting 非地图输入及预算测试。
本地 6 项观察连续性测试通过；远端还通过已有消融开关测试，保留其重试、历史和奖励参数。
远端 `--no-history` 时同时关闭初始观察保留，避免给关闭历史的实验额外加入过去信息。
使用真实 tokenizer 重放已记录动作，100 个回合的 **699 个 prompt** 与此前 contextual 试验逐字一致，
另核对 8 条 SFT 训练输入的初始观察重建。该检查未调用模型生成，也没有重新评测原始基线。
训练接入只是让后续 SFT / rollout 使用一致输入，不代表已经按新项目默认配置重训完整 SFT 或 GRPO。

---

## 10. 作业、产物与复现范围

### Slurm 记录

| Job ID | 内容 | 状态 | 实际时长 |
|---|---|---|---|
| 2442 | recent / memory | COMPLETED | 00:02:20 |
| 2443 | 两种动作列表排列 | COMPLETED | 00:02:12 |
| 2444 | contextual 原 Map dev | COMPLETED | 00:03:14 |
| 2445 | 普通继续 SFT + Map dev | COMPLETED | 00:18:20 |
| 2446 | 恢复继续 SFT + Map dev | COMPLETED | 00:17:40 |
| 2449 | 普通组新导航（作业历史另含已撤下部分） | COMPLETED | 00:12:15 |
| 2450 | 恢复组新导航（作业历史另含已撤下部分） | COMPLETED | 00:11:20 |
| 2451 | Sorting 评测 | CANCELLED | 00:00:38 |
| 2452 | contextual 新导航 | COMPLETED | 00:03:41 |
| 2453 | persistent 原 dev + 新导航 | COMPLETED | 00:06:36 |

均为单卡，累计 4696 GPU·秒，约 1.30 卡时。训练计时与作业计时不同，
作业还包含模型加载、数据准备与后续评测；不同任务耗时不能直接当作严格吞吐对照。

### 代码与数据位置

```text
/home/g19/navigation_research/
├── analyze_existing.py
├── memory_policy.py / memory_probe.py
├── order_probe.py
├── build_navigation_eval.py
├── build_recovery.py / train_extension.py
├── run_*.sh / confirm_*.sh
├── navigation_confirm.jsonl
├── recovery_data/
├── train_control/adapter/
├── train_recovery/adapter/
└── 各实验输出及日志
```

部分一次性数据构建脚本最初经 SSH 标准输入执行，整理时已从本地工作区 `research/` 补齐远端入口；
对应数据清单与结果已经下载。
上述复现命令使用远端独立目录，输出目录要求不存在；重跑时改用新目录名。
已取消的 Sorting 作业不构成完整复现结果。

本地完整输出位于工作区 `research/results/complete/`，包括轨迹、配置、生成数据和作业脚本；
不含模型权重。原项目中本次提交的证据摘要为 `report/extension_metrics.json`，
采用的输入处理直接实现在项目源码内，不依赖工作区外的研究模块。

---

## 11. 后续方向（尚未执行）

本轮没有选出新的训练权重。后续优先解决恢复数据的策略偏差，再考虑独立的能力泛化方向。

### 11.1 自然偏离状态与最短可行续行

当前合成扰动固定要求折返，29 条标签并非最短续行。
下一轮可在训练世界让模型自然行动，收集它实际访问的偏离状态，
由离线专家从当前位置重新生成满足剩余动作预算的续行，而不是强制回到原路径。

对照“同量普通专家数据 / 当前合成恢复 / 自然偏离恢复”，固定输入、初始化与训练预算。
只用正常起点、全部动作由模型生成的回合评测；自然偏离行为由这些真实模型轨迹离线分析。
自然偏离样本应仅来自 train，不能将 dev 失败轨迹及其派生标签加入训练。

### 11.2 保持原策略的少量恢复学习

本轮恢复目标占 1595/3995，约 40%，可能改变高分模型的正常策略。
可固定更可靠的恢复样本，比较 5%、10%、20% 的混合比例；
先单独研究比例，再考虑对原策略输出做蒸馏约束，避免一次改变多个因素。

原 GRPO 参数作为固定教师，只在训练数据上提供正常状态的动作分布；
评测时仍只运行一个模型。重点检查 d3 正常路径是否出现不必要折返，
以正常起点任务表现决定是否继续。这是监督学习中的策略保持研究，不改队友的进度奖励消融。

### 11.3 Sorting 数量比较与单位组合泛化

现有数据主要按物体数分桶，尚未分析量纲、跨单位组合和原始数字排序冲突。
可将训练状态标为纯计数/质量/体积/长度、同单位/跨单位、
“按数字排”和“换算后排”是否不同，在相同数据量下比较原选样与能力覆盖选样。

优先使用真实游戏状态，避免只替换题面单位却没有同步环境。
若进行严格单位×规模组合留出，需要从未见该组合的基座重新训练，
并在 SFT / RL 两阶段排除该组合；现有权重只能先做分层诊断。
该方向可在数据层独立开展，与动作修复、进度奖励工作重合较少。

### 11.4 GRPO 有效组采样效率

现有 GRPO 在组内回报方差过小时丢弃整组，生成成本已支付。
可先记录有效组/生成 token、丢弃率及其任务分布，
只有确认存在较大浪费时，再用训练池的历史通过率分配题目采样预算，并保留均匀探索。

比较明确的静态桶平衡与动态采样，固定奖励、重试、组大小和总生成预算，
报告成功率随卡时或生成 token 的曲线。
修正“实际按实例抽样与文档描述不同”本身只算实现澄清，不能作为算法贡献。

### 11.5 多个正确动作的监督

原专家按固定路径生成单个下一步动作，但某些地图有多条同长成功路线。
当前恢复构造又固定要求回原分支点，可能把其他正确续行排除在标签之外。
可在训练状态离线重放，收集满足剩余预算的最优动作集合，避免只模仿任意选中的一条路径。

先比较“固定单标签 / 在多个正确标签间采样”，再考虑把正确动作集合的总概率作为监督目标。
训练时专家负责产生集合，推理时仍由模型直接选择一个动作，不调用专家或搜索。
主要检查正常导航、替代路线和自然偏离状态，避免把另一条等价正确路线误判为失败。
这个方向改变监督信号，能够与仅修正那 29 条非最短标签分开评价。

### 11.6 剩余动作预算条件化训练

d3 正常流程需要9步，额外读图、观察或折返都可能使任务超时。
现有输入没有显式给出已用/剩余动作数，旧历史又可能被截断。
可加入由真实交互计数得到的 `steps_used` 与 `remaining_actions`，
让模型在不同剩余预算下学习选择仍可完成任务的动作。

设置“原输入 / 仅增加计数字段 / 计数字段加预算分层训练数据”三组，
区分提示字段本身与参数学习的效果。训练只保留预算内确实可解的状态，
按剩余松弛步数分层采样；主评测仍固定课程的10步上限。
计数属于公开交互信息，不提供距离、最短路或正确动作，也不修改奖励与格式重试。

以上均为下一轮候选，尚未实施或报告收益。建议先做 11.1 的少量训练状态采集，
同时盘点其中是否存在多个正确续行，再决定 11.2 / 11.5；
Sorting 数据分层与预算条件化训练可作为独立备选，不一次性叠加所有因素。
