"""Prepare compact interactive threshold plots from held-out refit scores."""
from pathlib import Path
import json
import numpy as np

def chart_data(root):
    R = root / "results"
    F = root / "data/features"
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))
    d=read(R/"selector/metrics.json")
    d["grid"]=read(R/"selector/grid_results.json")
    d["averages"]=[read(R/f"analysis_merged/summary_{tag}.json")["AVG"] for tag in ["all","answerable"]]
    d["cut"]={}
    d["lines"]={}
    test=np.load(F/"features_test_0_400.npz",allow_pickle=False)
    y=test["y"]
    scores=dict(np.load(F/"refit_test_scores.npz",allow_pickle=False))
    scores["rel"]=test["X"][:,0]
    for k,score in scores.items():
        v=d["results"][k]["test"]
        pos=np.sort(score[y==1].astype(float))
        neg=np.sort(score[y==0].astype(float))
        def pair(t):
            return [int(len(a)-np.searchsorted(a,t)) for a in (pos,neg)]
        # At the validation operating point use the published confusion counts.
        d["cut"][k]=[pair(t/1000) for t in range(1001)]
        assert pair(v["threshold"])==[v["tp"],v["fp"]]
        # Quantile samples of the exact ranking, with denser sampling at the top.
        dec=np.sort(np.unique(score))[::-1]
        ix=np.unique(np.round(np.linspace(0,1,600)**2*(len(dec)-1)).astype(int))
        d["lines"][k]=[[0,0]]+[pair(dec[j]) for j in ix]
    return d

