# 环境反馈 DPO 对照试点

> 本报告记录 Slurm 作业 5651 的小规模 DPO 对照实验。所有成绩均来自 dev 集，
> 未使用 test 集。

## 1. 实验问题

检验环境反馈构造的动作偏好能否在 SFT 初始化模型上带来额外收益。
为避免把输入格式变化误当作 DPO 收益，SFT 基线与 DPO 模型使用相同的
`contextual` prompt、评测入口、dev 实例和动作预算。

## 2. 实验设置

| 项目 | 设置 |
|---|---|
| 基座 | Qwen3-4B |
| SFT 基线 | `model/sft/adapter`，使用 `contextual` prompt |
| DPO 初始化 | 同一 SFT adapter |
| 偏好数据 | 仅从 `sorting_train.jsonl` 和 `mapreader_train.jsonl` 采样 |
| 训练实例 | 300 个；六个任务/难度桶各50个 |
| 环境采样 | 每个实例8条轨迹，temperature=1.0，最多10个动作 |
| 偏好规则 | 仅配对完全相同的输入；先比较是否成功，再比较 episode reward |
| 偏好数量 | 44 对 |
| DPO 训练 | 1 epoch，44次更新，lr=5e-6，beta=0.1，batch size=1 |
| 奖励设置 | progress weight=0.5，invalid weight=0.05；沿用现有奖励其余部分 |
| 评测集 | 固定 dev 200（Sorting、Map Reader 各100），贪心解码，最多10个动作 |
| 随机种子 | 4321；单次实验 |
| 作业耗时 | 1小时2分21秒 |

偏好采集使用现有环境 rollout、prompt 和动作修复机制；DPO 训练以 SFT adapter
作为参考策略。评测时模型参数固定，不调用训练之外的模型或求解器。

## 3. 结果

| 模型 | Sorting | Map Reader | 总体 | 无效动作率 | 成功平均步数 |
|---|---:|---:|---:|---:|---:|
| SFT + contextual | 98/100（98%） | 99/100（99%） | 197/200（98.5%） | 0 | 7.447 |
| DPO + contextual | 98/100（98%） | 100/100（100%） | 198/200（99.0%） | 0 | 7.455 |
| 变化 | 0 | +1题（+1个百分点） | +1题（+0.5个百分点） | 0 | +0.008 |

逐题配对结果：

| 结果变化 | Sorting | Map Reader | 总计 |
|---|---:|---:|---:|
| 两者均成功 | 98 | 99 | 197 |
| 仅 DPO 成功 | 0 | 1 | 1 |
| 仅 SFT 成功 | 0 | 0 | 0 |
| 两者均失败 | 2 | 0 | 2 |

## 4. 结论与限制

在这200道固定 dev 题上，DPO 相比同 prompt 的 SFT 基线多成功1题，没有观察到成功题回退。
这说明本次 pilot 的小幅差异不是由两组使用不同 prompt 直接造成的；但0.5个百分点仅对应
1道题，不能据此认定 DPO 带来了稳定或可泛化的提升。

本实验只有一个随机种子，偏好数据为44对，且只训练一个 epoch。成功率接近上限时，
dev 集也难以区分细微变化。结论应限定为“小规模 pilot 上观察到1题净增益”；
若继续研究，应增加训练样本并做多种子复测，同时保持同 prompt 对照。所有后续模型选择
仍应仅依据训练数据划分和 dev 集，不能使用 test 集调参。

## 5. 复现与产物

运行入口：

```bash
sbatch scripts/dpo_controlled.sh
```

本次运行使用 seed 4321。再次运行前需更换脚本中的输出路径，避免覆盖已有偏好数据。

```text
scripts/dpo_controlled.sh
code/train/dpo.py
tests/test_dpo.py
data/dpo/preferences_v3.jsonl
runs/dpo_control_v3/sft_contextual.metrics.json
runs/dpo_control_v3/dpo/dev.metrics.json
runs/dpo_control_v3/dpo/train.jsonl
```
