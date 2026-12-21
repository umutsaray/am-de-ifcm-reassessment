import numpy as np
import pytest
from src.config import DATASETS
from src.data.prepare import load

@pytest.mark.parametrize("dataset,shape",zip(DATASETS,[(569,30),(400,34),(195,22),(297,22),(215,5),(366,34)]))
def test_processed_dimensions(dataset,shape):
    X,y=load(dataset)
    assert X.shape==shape and y.shape==(shape[0],)
    assert np.isfinite(X).all()
