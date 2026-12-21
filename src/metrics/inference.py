"""Paired tests on prespecified dataset-specific families and Friedman ranks."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,wilcoxon,friedmanchisquare
from src.config import CONFIGS, DATASETS, SEEDS

PERF=["accuracy","f1","adjusted_rand","normalized_mutual_info"]
BASE="AM-DE-IFCM"
DIV=BASE+"+D"
HES=BASE+"+H"
DE="DE-IFCM"
A=[(DIV,DE),(DIV,"IFCM"),(DIV,"PSO-IFCM"),(DIV+"-Refined",DE+"-Refined")]
B=[(BASE,DE),(DIV,BASE),(HES,BASE)]
C=[A[0],*B]

def combined(runs):
    old=pd.read_csv("results/reference_baselines.csv",float_precision="round_trip")
    pure=old[old.algorithm.eq(DE)].set_index(["dataset","seed"]).final_objective
    old["final_de_objective"]=[pure.loc[d,s] if a in (DE,DE+"-Refined") else np.nan for d,a,s in old[["dataset","algorithm","seed"]].itertuples(index=False,name=None)]
    allruns=pd.concat([old,pd.read_csv(runs,float_precision="round_trip")],ignore_index=True)
    assert len(allruns)==1980 and not allruns.duplicated(["dataset","algorithm","seed"]).any()
    assert allruns.groupby(["dataset","algorithm"]).seed.apply(lambda x:set(x)==set(SEEDS)).sum()==66
    # For historical unrefined PSO runs, the recorded final objective is the
    # swarm optimum. Pair by dataset and seed to recover its pre-refinement J.
    pure_pso = allruns.loc[allruns.algorithm.eq("PSO-IFCM")].set_index(["dataset","seed"]).final_objective
    allruns["J"] = allruns.final_de_objective
    pso = allruns.algorithm.isin(["PSO-IFCM","PSO-IFCM-Refined"])
    for idx, row in allruns.loc[pso].iterrows():
        value = row.final_pso_objective
        allruns.at[idx,"J"] = pure_pso.loc[row.dataset,row.seed] if pd.isna(value) else value
    ifcm = allruns.algorithm.eq("IFCM")
    allruns.loc[ifcm,"J"] = allruns.loc[ifcm,"final_objective"]
    return allruns

def atomic_csv(df,path):
    df.to_csv(path,index=False)

def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p); adjusted = np.empty(len(p)); running = 0.0; m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx])); adjusted[idx] = running
    return adjusted


def analyze(df, datasets, out, family_d=None):
    out.mkdir(parents=True,exist_ok=True)
    summary = df.groupby(["dataset","algorithm"])[PERF+["final_de_objective"]].agg(["mean","std"])
    summary.columns = ["_".join(col) for col in summary]
    atomic_csv(summary.reset_index(),out/"summary.csv")
    omni,ranks = [],[]
    families = {"A":[(a,b,m) for a,b in A for m in PERF],
                "B":[(a,b,m) for a,b in B for m in PERF],
                "C":[(a,b,"final_de_objective") for a,b in C]}
    families["D"] = [(BASE,"PSO-IFCM","J"),(DIV,"PSO-IFCM","J")]
    if family_d is not None:
        families["D"] = [(contrast["a"],contrast["b"],contrast["metric"]) for contrast in family_d]
    for family,contrasts in families.items():
        pooled = []
        for d in datasets:
            data = df[df.dataset==d]
            tests = []
            for a,b,metric in contrasts:
                table = data.pivot(index="seed",columns="algorithm",values=metric).loc[list(SEEDS),[a,b]]
                assert np.isfinite(table).all().all()
                # CSV round-trip discrepancies in bounded classification measures.
                diff = table[b].to_numpy()-table[a].to_numpy()
                if metric in PERF:
                    diff = np.round(diff,14)
                nz = diff[diff!=0]
                p,effect,stat = 1.,0.,0.
                if len(nz):
                    result = wilcoxon(diff,alternative="two-sided",method="approx",zero_method="wilcox")
                    stat,p = result.statistic,result.pvalue
                    weights = rankdata(np.abs(nz))
                    effect = np.dot(weights,np.sign(nz))/weights.sum()
                tests.append(dict(dataset=d,a=a,b=b,metric=metric,n=30,n_nonzero=len(nz),
                                  mean_a=table[a].mean(),mean_b=table[b].mean(),median_difference=np.median(diff),
                                  delta_b_minus_a=diff.mean(),statistic=stat,p_raw=p,rank_biserial=effect))
            block = pd.DataFrame(tests)
            block["p_holm"] = holm(block.p_raw.to_numpy())
            block["significant"] = block.p_holm < .05
            pooled.append(block)
        atomic_csv(pd.concat(pooled,ignore_index=True),out/f"family_{family}.csv")
    for d in datasets:
        main_rows = df[(df.dataset==d)&~df.algorithm.isin([BASE,HES])]
        for metric in ("accuracy","adjusted_rand"):
            matrix = main_rows.pivot(index="seed",columns="algorithm",values=metric).round(14)
            assert matrix.shape==(30,9) and not matrix.isna().any().any()
            result = friedmanchisquare(*matrix.to_numpy().T)
            omni.append(dict(dataset=d,metric=metric,n=30,k=9,statistic=result.statistic,p=result.pvalue))
            for a,r in matrix.rank(axis=1,ascending=False,method="average").mean().items():
                ranks.append(dict(dataset=d,metric=metric,algorithm=a,mean_rank=r))
    atomic_csv(pd.DataFrame(omni),out/"friedman.csv")
    atomic_csv(pd.DataFrame(ranks),out/"mean_ranks.csv")

