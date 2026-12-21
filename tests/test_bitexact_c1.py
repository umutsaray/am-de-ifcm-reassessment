import numpy as np
import pytest
from src.config import DATASETS
from src.data.prepare import load
from src.clustering.de_ifcm import DifferentialEvolutionIFCM
from src.clustering.am_de_ifcm import AdaptiveMutationIFCM

@pytest.mark.parametrize("dataset",DATASETS[:3])
def test_identical_trajectory(dataset):
    X,_=load(dataset)
    options=dict(n_clusters=2,random_state=42,force_full_budget=True)
    baseline=DifferentialEvolutionIFCM(**options).fit(X)
    adaptive=AdaptiveMutationIFCM(**options,c=1.0,variant="Base").fit(X)
    for name in ("centers_","memberships_","labels_","final_de_objective_","final_objective_","de_convergence_"):
        left,right=map(np.asarray,[getattr(baseline,name),getattr(adaptive,name)])
        assert left.shape==right.shape and left.dtype==right.dtype and left.tobytes()==right.tobytes()
    assert len(baseline.de_convergence_history_)==len(adaptive.de_convergence_history_)==100
    for left,right in zip(baseline.de_convergence_history_,adaptive.de_convergence_history_):
        assert left.keys()==right.keys()
        for key in left:
            assert np.asarray(left[key]).tobytes()==np.asarray(right[key]).tobytes()
