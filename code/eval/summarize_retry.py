"""Summarize paired baseline/no-retry development results."""
import argparse
from pathlib import Path
from code.data.io_utils import read_json, read_jsonl, write_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir",type=Path,required=True)
    args=parser.parse_args()
    summary={}
    lines=["# 格式重试消融结果", "",
        "每组 baseline 与 no_retry 使用同一模型、dev 200、greedy、seed=1234 和最多 10 次环境动作。",
        "只改变评测时是否允许一次格式修复，没有重新训练；开发集结果不代表最终测试成绩。","",
        "| 模型 | 游戏 | 原配置成功率 | 关闭重试 | 差值（百分点） | 原配置重试次数 | 关闭后无效动作率 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for stage in ["sft","grpo"]:
        folder=args.results_dir/stage
        manifest=read_json(folder/"manifest.json")
        a=read_json(folder/"baseline.metrics.json")
        b=read_json(folder/"no_retry.metrics.json")
        ar={r["id"]:r for r in read_jsonl(folder/"baseline.jsonl")}
        br={r["id"]:r for r in read_jsonl(folder/"no_retry.jsonl")}
        assert ar.keys()==br.keys() and len(ar)==200
        paired={}
        for game in ["sorting","mapreader"]:
            ids=[k for k in ar if ar[k]["game"]==game]
            paired[game]=dict(
                both_success=sum(ar[k]["success"] and br[k]["success"] for k in ids),
                baseline_only=sum(ar[k]["success"] and not br[k]["success"] for k in ids),
                no_retry_only=sum(not ar[k]["success"] and br[k]["success"] for k in ids),
                both_fail=sum(not ar[k]["success"] and not br[k]["success"] for k in ids))
            x,y=a[game],b[game]
            lines.append(f"| {stage.upper()} | {game} | {x['success_rate']:.0%} | {y['success_rate']:.0%} | {(y['success_rate']-x['success_rate'])*100:+.1f} | {x['retries']} | {y['invalid_action_ratio']:.2%} |")
        summary[stage]=dict(manifest=manifest,baseline=a,no_retry=b,paired=paired)
    lines.extend(["","## 逐局配对","",
        "baseline_only 是仅允许重试时成功；no_retry_only 是仅关闭重试时成功。",
        "这是整局配对，不能解释成同一状态下的单步因果分析。",""])
    for stage,content in summary.items():
        lines.append(f"- {stage.upper()}: "+str(content["paired"]))
    lines.extend(["","## 复现与限制","",
        "使用 scripts/ablate_retry.sh，参数为 sft 或 grpo，并传 --run-id 指定新目录。",
        "输出在 results/ablations/RUN_ID/STAGE，包含逐局轨迹、指标和 manifest。",
        "manifest 保存模型文件大小和时间、开发集哈希、代码版本与模型选择记录。",
        "SFT 本次基线与旧结果有差异，应使用本次配对基线；数值差异原因尚未定位。",
        "实验只覆盖所选检查点及一个开发集，不能据此归因为奖励设计。",""])
    write_json(args.results_dir/"summary.json",summary)
    Path("report/RETRY_ABLATION.md").write_text("\n".join(lines),encoding="utf-8")
    print("\n".join(lines))

if __name__=="__main__":
    main()

