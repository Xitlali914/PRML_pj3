"""Collect completed suite results and explicitly list failed/missing tasks."""
import argparse
import json
import subprocess
from pathlib import Path
from code.data.io_utils import read_json,write_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",type=Path,required=True)
    args=parser.parse_args()
    c=read_json(args.suite)
    repo=Path(c["repo"])
    root=repo/"results/ablations"/c["run_id"]
    models=repo/"model/ablations"/c["run_id"]
    root.mkdir(parents=True,exist_ok=True)
    summary={"run_id":c["run_id"],"commit":c["commit"],"training":{},"context":{},"incomplete":[]}
    lines=["# 完整消融实验结果", "",
        "固定代码、SFT 初始化、dev 200 和 seed=1234。每个训练变体300 update，单次seed。",
        "结果是开发集比较，不是官方测试成绩。G=4 的采样预算少于 G=8。","",
        "| 训练方案 | 最佳 update | Sorting | Map Reader | 总体 |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for name in c["training_variants"]:
        try:
            result=read_json(models/name/"result.json")
            update=result["best_update"]
            metrics=read_json(root/name/f"grpo_update{update}.metrics.json")
            summary["training"][name]={"result":result,"metrics":metrics}
            lines.append(f"| {name} | {update} | {metrics['sorting']['success_rate']:.1%} | {metrics['mapreader']['success_rate']:.1%} | {metrics['overall']['success_rate']:.1%} |")
        except (FileNotFoundError,KeyError) as error:
            summary["incomplete"].append({"task":name,"error":str(error)})
            lines.append(f"| {name} | 未完成/缺失 | — | — | — |")
    lines.extend(["","## 历史与 SFT 轮次对照","",
        "相同适配器重跑baseline，再移除历史。SFT一轮对照使用原两轮训练中的epoch1检查点。","",
        "| 配置 | Sorting | Map Reader |",
        "| --- | ---: | ---: |"])
    for stage in ["sft-baseline","sft-no_history","grpo-baseline","grpo-no_history","sft_epoch1-baseline","sft_epoch2-baseline"]:
        try:
            metrics=read_json(root/"context"/f"{stage}.metrics.json")
            summary["context"][stage]=metrics
            lines.append(f"| {stage} | {metrics['sorting']['success_rate']:.1%} | {metrics['mapreader']['success_rate']:.1%} |")
        except FileNotFoundError:
            summary["incomplete"].append({"task":stage,"error":"missing metrics"})
    jobs_file=args.suite.parent/"jobs.json"
    if jobs_file.exists():
        jobs=read_json(jobs_file)
        summary["jobs"]=jobs
        ids=",".join(str(j) for j in jobs.values())
        summary["accounting"]=subprocess.check_output(
            ["sacct","-X","-j",ids,"--format=JobID,State,Elapsed,AllocTRES","-P"],text=True)
    lines.extend(["","## 完整性与限制","",
        "所有训练从相同SFT适配器开始，无SFT组使用同一Qwen基座的新LoRA。",
        "no_invalid_penalty保留解析失败惩罚；no_curriculum按合并实例池抽样。",
        "无历史会同时移除先前读图反馈，不能把下降单独归因为记忆能力。",
        "本表列最佳dev检查点；固定update对照可读取各目录grpo_update<N>.metrics.json。",
        "同一硬件数值差异、单随机种子和开发集反复选模限制结论强度。","",
        "未完成项目："+json.dumps(summary["incomplete"],ensure_ascii=False)])
    summary["complete"]=not summary["incomplete"]
    write_json(root/"suite_summary.json",summary)
    report=repo/"report"/"FULL_ABLATIONS_20261128.md"
    report.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"complete":summary["complete"],"incomplete":summary["incomplete"],"report":str(report)},ensure_ascii=False))
    if summary["incomplete"]:
        raise SystemExit(1)

if __name__=="__main__":
    main()

