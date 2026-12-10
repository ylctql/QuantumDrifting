"""Data and scoring shared by the four-qubit comparison."""
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
PRIOR = Path(os.environ.get("QD_PRIOR_BENCH",ROOT.parent/"2026-12-08-quddpm"))
sys.path.insert(0,str(PRIOR))
EPS = .06
DEV = tuple(range(8101,8104))
TEST = tuple(range(9101,9109))
def rng(seed,stream):
    return np.random.default_rng(np.random.SeedSequence([seed,stream]))

def states(seed,stream,n,cluster=True):
    gen=rng(seed,stream)
    # Generate each entire row from adjacent draws so smaller training sets are prefixes.
    d=15 if cluster else 16
    pair=gen.normal(size=(n,d,2))
    arr=pair[:,:,0]+1j*pair[:,:,1]
    if cluster: arr=np.column_stack((np.ones(n),EPS*arr))
    return arr/np.linalg.norm(arr,axis=1,keepdims=True)

def summary(x,ref):
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=2e-5)
    costs=[]
    for a,b in zip(np.split(x,4),np.split(ref,4),strict=True):
        f=np.clip(abs(a.conj()@b.T)**2,0,1)
        i,j=linear_sum_assignment(1-f)
        costs.append(float((1-f[i,j]).mean()))
    return {"ot":float(np.mean(costs)),"batches":costs,"F0":float((abs(x[:,0])**2).mean())}

def save(path,record):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False),encoding="utf8")
    tmp.replace(path)

