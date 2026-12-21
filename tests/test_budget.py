import pandas as pd

def test_all_optimizer_budgets():
    runs=pd.concat([pd.read_csv("results/"+f) for f in ("runs_all.csv","reference_baselines.csv")])
    opts=runs[~runs.algorithm.isin(["K-Means","IFCM","FCM"])]
    assert len(opts)==1440 and opts.fitness_evaluations.eq(5000).all()
