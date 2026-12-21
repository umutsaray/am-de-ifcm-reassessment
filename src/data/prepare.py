"""Recreate the study feature matrices from the six UCI source files."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from src.config import DATASETS
from src.data.uci_new import prepare as prepare_new

CKD_NUM = "age bp sg al su bgr bu sc sod pot hemo pcv wc rc".split()
OUT = Path("data/processed")

def prepare_original(index):
    if index==0:
        columns = [name+"_"+suffix for suffix in ["mean","se","worst"] for name in
                   ["radius","texture","perimeter","area","smoothness","compactness","concavity","concave points","symmetry","fractal_dimension"]]
        raw=pd.read_csv("data/raw/wdbc.data",header=None,names=["id","diagnosis"]+columns)
        features=raw[columns].copy()
        target=raw.diagnosis
    elif index==1:
        raw=pd.read_csv("data/raw/ckd.csv",na_values=["?"]).rename(columns={"wbcc":"wc","rbcc":"rc"})
        features=raw.drop(columns="class").copy()
        for col in features.select_dtypes("object"):
            features[col]=features[col].str.strip()
        for col in CKD_NUM:
            features[col]=pd.to_numeric(features[col],errors="raise")
        target=raw["class"].str.strip()
    else:
        raw=pd.read_csv("data/raw/parkinsons.data")
        features=raw.drop(columns=["name","status"])
        target=raw.status
    numeric = CKD_NUM if index==1 else list(features)
    cats = [col for col in features if col not in numeric]
    transformer=ColumnTransformer([
        ("numeric",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),numeric),
        ("categorical",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(sparse_output=False)),cats)
    ],verbose_feature_names_out=False)
    X=pd.DataFrame(transformer.fit_transform(features),columns=transformer.get_feature_names_out())
    y=LabelEncoder().fit_transform(target)
    return raw,X,y

def prepare_all():
    for line in Path("data/SHA256SUMS").read_text().splitlines():
        digest,name=line.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Checksum mismatch: {name}")
    OUT.mkdir(exist_ok=True)
    audit=[]
    for i,d in enumerate(DATASETS):
        if i<3:
            raw,X,y=prepare_original(i)
            for stage,frame in [("raw",raw),("processed",X)]:
                audit.extend(dict(dataset=d,stage=stage,column=c,dtype=str(frame[c].dtype),unique=frame[c].nunique(),missing=frame[c].isna().sum()) for c in frame)
        else:
            X,y,schema,_=prepare_new(("cleveland","new_thyroid","dermatology")[i-3])
            audit.extend(dict(row,dataset=d) for row in schema)
        X.to_csv(OUT/(d+"_X.csv"),index=False)
        pd.DataFrame({"target":y}).to_csv(OUT/(d+"_y.csv"),index=False)
        # CKD and Step 5 were run before the CSV round trip; preserve original memory layout.
        np.save(OUT/(d+".npy"),X.to_numpy(float))
    pd.DataFrame(audit).to_csv(OUT/"column_audit.csv",index=False)

def load(d):
    if d in [DATASETS[0],DATASETS[2]]:
        X=pd.read_csv(OUT/(d+"_X.csv")).to_numpy(float)
    else:
        X=np.load(OUT/(d+".npy"))
    y=pd.read_csv(OUT/(d+"_y.csv")).target.to_numpy(int)
    return X,y
