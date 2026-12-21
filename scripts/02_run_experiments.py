"""Reproduce archived runs. Checkpoints are committed after their logs and labels."""
import argparse
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.config import DATASETS,SEEDS,CONFIGS,AM_VARIANTS
from src.experiment import evaluate

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",choices=DATASETS,default=DATASETS)
    parser.add_argument("--configs",nargs="+",choices=CONFIGS)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--output",type=Path,default=Path("reproduced"))
    args=parser.parse_args()
    cp=args.output/"runs_all.csv"
    rows=pd.read_csv(cp,float_precision="round_trip").to_dict("records") if cp.exists() else []
    done={(r["dataset"],r["algorithm"],r["seed"]) for r in rows}
    for d in args.datasets:
        configs=args.configs or (AM_VARIANTS if d in DATASETS[:3] else CONFIGS)
        for a,s in product(configs,args.seeds):
            if (d,a,s) in done:
                continue
            row,result=evaluate(d,a,s)
            folder=args.output/"traces"/d/a/str(s)
            folder.mkdir(parents=True,exist_ok=True)
            np.save(folder/"labels.npy",result.labels)
            if "window_history" in result.extra:
                pd.DataFrame(result.extra["window_history"]).assign(dataset=d,algorithm=a,seed=s).to_csv(folder/"windows.csv",index=False)
            rows.append(row)
            pd.DataFrame(rows).to_csv(cp.with_suffix(".tmp"),index=False)
            cp.with_suffix(".tmp").replace(cp)
            done.add((d,a,s))
    files=sorted((args.output/"traces").glob("*/*/*/windows.csv"))
    if files:
        pd.concat([pd.read_csv(f,float_precision="round_trip") for f in files],ignore_index=True).to_csv(args.output/"windows.csv",index=False)

if __name__=="__main__":
    main()
