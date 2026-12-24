"""Run one frozen ablation task inside an existing Slurm allocation."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

VARIANTS = {
    "baseline": [], "no_progress": ["--progress-weight","0"],
    "no_invalid_penalty": ["--invalid-weight","0"],
    "no_kl": ["--kl","0"], "no_curriculum": ["--no-curriculum"],
    "g4": ["--group-size","4"], "no_sft": ["--from-base"],
}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=[*VARIANTS,"eval"])
    parser.add_argument("--suite",type=Path,required=True)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    config=json.loads(args.suite.read_text())
    repo=Path(config["repo"])
    frozen=Path(config["source"])
    outputs=repo/"model/ablations"/config["run_id"]
    results=repo/"results/ablations"/config["run_id"]
    if args.task=="eval":
        if args.dry_run:
            print("Matched baseline/no_history for SFT and GRPO; epoch1 and epoch2 evaluations")
            return
        from code.train.model import load_eval_model, set_seed
        from code.eval.evaluate import evaluate
        from code.data.io_utils import read_jsonl,write_json,write_jsonl
        instances=read_jsonl(repo/"data/instances/dev.jsonl")
        assert len(instances)==200 and all(i["fold"]=="dev" for i in instances)
        dest=results/"context"
        dest.mkdir(parents=True,exist_ok=False)
        for stage in ["sft","grpo","sft_epoch1","sft_epoch2"]:
            model,tokenizer=load_eval_model(frozen/"inputs"/stage,
                                          base_dir=config["base"],device="cuda")
            variants=[("baseline",True),("no_history",False)] if stage in ["sft","grpo"] else [("baseline",True)]
            for variant,use_history in variants:
                set_seed(1234)
                rows,metrics=evaluate(model,tokenizer,instances,use_history=use_history)
                stem=f"{stage}-{variant}"
                write_jsonl(dest/f"{stem}.jsonl",rows)
                write_json(dest/f"{stem}.metrics.json",metrics)
                print(stem,metrics,flush=True)
            del model
            import torch
            torch.cuda.empty_cache()
        return
    output=outputs/args.task
    result=results/args.task
    command=[sys.executable,"-m","code.train.grpo",
        "--base-model",config["base"],
        "--instances-dir",str(repo/"data/instances"),
        "--dev-instances",str(repo/"data/instances/dev.jsonl"),
        "--output-dir",str(output),"--results-dir",str(result),
        "--updates","300","--eval-every","25","--seed","1234",*VARIANTS[args.task]]
    if args.task!="no_sft":
        command.extend(["--sft-adapter",str(frozen/"inputs/sft")])
    print(json.dumps(command),flush=True)
    if args.dry_run:
        return
    if output.exists() or result.exists():
        parser.error("output exists; refusing to overwrite")
    subprocess.run(command,cwd=frozen,check=True)

if __name__=="__main__":
    main()

