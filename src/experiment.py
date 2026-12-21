"""Run one configuration on a prepared matrix using full-data Hungarian alignment."""
from functools import lru_cache
import numpy as np
from src.data.prepare import load
from src.runner import run_algorithm
from src.clustering.cluster_label_mapping import map_clusters_to_labels
from src.metrics.classification_metrics import compute_classification_metrics
from src.metrics.clustering_validity import compute_clustering_metrics

load_data = lru_cache(maxsize=6)(load)

def evaluate(dataset,algorithm,seed):
    X,y=load_data(dataset)
    result=run_algorithm(algorithm,X,len(np.unique(y)),seed)
    labels,_=map_clusters_to_labels(y,result.labels)
    row=dict(dataset=dataset,algorithm=algorithm,seed=seed)
    row.update(compute_classification_metrics(y,labels))
    row.update(compute_clustering_metrics(X,y,result.labels))
    for field in ("final_de_objective","final_objective","final_pso_objective","fitness_evaluations","final_F","n_overrides"):
        row[field]=result.extra.get(field,np.nan)
    return row,result
