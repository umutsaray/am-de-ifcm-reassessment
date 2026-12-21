"""Generate manuscript-facing outcome, stability, mechanism and cross-dataset tables."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare,spearmanr
from src.config import DATASETS,CONFIGS
from src.metrics.inference import combined,DIV,BASE,HES,PERF
from src.data.prepare import load

def manuscript_tables(runs, out):
    objectives = ["IFCM", "DE-IFCM", "PSO-IFCM", BASE, DIV, HES]
    refined = ["DE-IFCM-Refined", "PSO-IFCM-Refined", DIV+"-Refined"]
    datasets, objective_rows, agreement_rows = [], [], []
    for dataset in DATASETS:
        X, y = load(dataset)
        labels, counts = np.unique(y, return_counts=True)
        datasets.append(dict(dataset=dataset, n=len(y), p=X.shape[1], k=len(labels),
                             class_sizes=", ".join(f"{k}={v}" for k,v in zip(labels,counts)),
                             majority=counts.max()/len(y)))
        groups = runs[runs.dataset.eq(dataset)].groupby("algorithm")
        objective = {"dataset": dataset}
        for algorithm in objectives:
            values = groups.get_group(algorithm).J
            assert values.count() == 30
            objective[algorithm] = f"{values.mean():.6f} ± {values.std():.6f}"
        objective_rows.append(objective)
        agreement = {"dataset": dataset}
        for algorithm in ["K-Means","FCM",*objectives,*refined]:
            group = groups.get_group(algorithm)
            agreement[algorithm] = (f"{group.adjusted_rand.mean():.6f} ({group.adjusted_rand.std():.6f})"
                                    f" / {group.accuracy.mean():.6f}")
        values = [agreement.pop(a) for a in refined]
        if dataset != "Dermatology" and len(set(values)) != 1:
            raise ValueError(f"Refined results differ on {dataset}: {values}")
        agreement["Refined"] = " | ".join(values) if dataset == "Dermatology" else values[0]
        agreement_rows.append(agreement)
    for name, rows in [("table2_datasets", datasets), ("table3_objective", objective_rows),
                       ("table4_agreement", agreement_rows)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",default="results/runs_all.csv")
    p.add_argument("--windows",default="results/windows.csv")
    p.add_argument("--output",type=Path,default=Path("results/tables"))
    args=p.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    runs=combined(args.runs)
    manuscript_tables(runs,out)
    summary=runs.groupby(["dataset","algorithm"])[PERF+["final_de_objective"]].agg(["mean","std"])
    summary.columns=["_".join(col) for col in summary]
    summary=summary.reset_index()
    majority={d:np.unique(load(d)[1],return_counts=True)[1].max()/len(load(d)[1]) for d in DATASETS}
    summary["majority"]=summary.dataset.map(majority)
    summary.to_csv(out/"outcomes.csv",index=False)
    ranks=[]; omnibus=[]
    for design,configs in [("primary_9",[a for a in CONFIGS if a not in (BASE,HES)]),("all_11",CONFIGS)]:
        for metric in ["accuracy","adjusted_rand"]:
            block=summary.pivot(index="dataset",columns="algorithm",values=metric+"_mean")[list(configs)].round(14)
            test=friedmanchisquare(*block.to_numpy().T)
            omnibus.append(dict(design=design,metric=metric,n=6,k=len(configs),statistic=test.statistic,p=test.pvalue))
            rank=block.rank(axis=1,ascending=False)
            for a in configs:
                ranks.append(dict(design=design,metric=metric,algorithm=a,mean_rank=rank[a].mean(),**rank[a].to_dict()))
    pd.DataFrame(ranks).to_csv(out/"six_ranks.csv",index=False)
    pd.DataFrame(omnibus).to_csv(out/"six_friedman.csv",index=False)
    windows=pd.read_csv(args.windows,float_precision="round_trip")
    windows.groupby(["dataset","algorithm","generation"]).agg(n=("seed","size"),F_next=("next_scale","mean"),
        diversity_ratio=("d_ratio","mean"),hesitation_ratio=("h_ratio","mean"),overrides=("override","sum")).reset_index().to_csv(out/"mechanism.csv",index=False)
    counts=runs[runs.algorithm.eq(DIV)][["dataset","seed","n_overrides"]].rename(columns={"n_overrides":"diversity_overrides"})
    rows=[]
    for (d,a),g in runs.merge(counts,on=["dataset","seed"],validate="many_to_one").groupby(["dataset","algorithm"]):
        med=g.accuracy.median()
        low=g.accuracy<.8*med
        count=g.diversity_overrides
        rho=spearmanr(g.accuracy,count).statistic if min(g.accuracy.nunique(),count.nunique())>1 else np.nan
        rows.append(dict(dataset=d,algorithm=a,minimum=g.accuracy.min(),median=med,cutoff=.8*med,n_low=low.sum(),
                         low_seeds=",".join(map(str,sorted(g.loc[low,"seed"]))),override_mean_low=count[low].mean(),
                         override_mean_other=count[~low].mean(),spearman_accuracy_override=rho))
    pd.DataFrame(rows).to_csv(out/"stability.csv",index=False)

if __name__=="__main__":
    main()
