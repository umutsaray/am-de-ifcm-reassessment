"""Prespecified UCI transformations. Binary columns are passed through."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

RAW = Path("data/raw")
NAMES = {
    "cleveland": "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal target",
    "new_thyroid": "target t3_resin total_thyroxine total_triiodothyronine basal_tsh maximal_tsh_difference",
    "dermatology": "erythema scaling definite_borders itching koebner polygonal_papules follicular_papules oral_mucosa knee_elbow scalp family_history melanin eosinophils pnl papillary_fibrosis exocytosis acanthosis hyperkeratosis parakeratosis clubbing elongation suprapapillary_thinning spongiform_pustule munro_microabscess focal_hypergranulosis granular_loss basal_damage spongiosis saw_tooth follicular_horn perifollicular_parakeratosis inflammatory_infiltrate band_infiltrate age target"
}
FILES = dict(zip(NAMES,["processed.cleveland.data","new-thyroid.data","dermatology.data"]))

def prepare(d):
    raw = pd.read_csv(RAW/FILES[d],header=None,names=NAMES[d].split(),na_values="?").apply(pd.to_numeric,errors="raise")
    rows = raw.copy()
    cats, binary = [],[]
    filled = 0
    if d=="cleveland":
        rows = rows.dropna(subset=["ca","thal"]).copy()
        rows["target"] = (rows.target>0).astype(int)
        cats = ["cp","restecg","slope","thal"]
        binary = ["sex","fbs","exang"]
    elif d=="dermatology":
        filled = int(rows.age.isna().sum())
        rows["age"] = rows.age.fillna(rows.age.median())
        binary = ["family_history"]
    assert not rows.isna().any().any()
    y = rows.pop("target").astype(int)
    numeric = [c for c in rows if c not in cats+binary]
    X = pd.DataFrame(StandardScaler().fit_transform(rows[numeric]),columns=numeric,index=rows.index)
    for col in binary:
        assert set(rows[col])<={0,1}
        X[col] = rows[col]
    for col in cats:
        X = X.join(pd.get_dummies(rows[col],prefix=col,dtype=float))
    schema=[]
    for c in raw:
        role = "target" if c=="target" else "one_hot" if c in cats else "binary" if c in binary else "z_score"
        schema.append(dict(dataset=d,stage="raw",column=c,dtype=str(raw[c].dtype),unique=raw[c].nunique(),missing=raw[c].isna().sum(),role=role))
    for c in X:
        schema.append(dict(dataset=d,stage="processed",column=c,dtype=str(X[c].dtype),unique=X[c].nunique(),missing=0,role="feature"))
    info=dict(dataset=d,raw_n=len(raw),raw_p=len(raw.columns)-1,n=len(X),p=X.shape[1],removed=len(raw)-len(X),ages_filled=filled,k=y.nunique(),counts=json.dumps(y.value_counts().sort_index().to_dict()),majority=y.value_counts(normalize=True).max())
    return X,y,schema,info

