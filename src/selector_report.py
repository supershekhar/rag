"""Redraw the selector report from saved statistics and verified test scores."""
import json
import numpy as np
import model_card as mc
import gen_dataset as gd
from make_figures import plot_training
from matplotlib import pyplot as plt

def reproduce(root,tmp):
    src=root/"results/selector"
    out=tmp/"selector"
    out.mkdir(exist_ok=True)
    m=json.loads((src/"metrics.json").read_text(encoding="utf-8"))
    best=m["best"]
    F=root/"data/features"
    test=np.load(F/"features_test_0_400.npz",allow_pickle=False)
    P=dict(np.load(F/"refit_test_scores.npz",allow_pickle=False))
    P["rel"]=test["X"][:,0]
    weights=gd.load_weights(root/"models/learned_mlp_t600.json")
    for model,scores in P.items():
        old=m["results"][model]["test"]
        checks=mc.metrics(test["y"],scores,old["threshold"])
        for k in ("pr_auc","roc_auc","f1","accuracy"):
            np.testing.assert_allclose(checks[k],old[k],atol=1e-6)
    for path in F.glob("features_*.npz"):
        split=path.stem.split("_")[1]
        d=np.load(path,allow_pickle=False)
        row=m["results"]["mlp"][split]
        got=mc.metrics(d["y"],np.array(gd.mlp_scores(d["X"],weights)),row["threshold"])
        for k in ("tp","tn","fp","fn"):
            if got[k]!=row[k]:
                raise ValueError(f"MLP mismatch {split} {k}")
    plot_training(m,out)
    mc.fig_confusion(m["results"],out,best)
    mc.fig_metrics(m["results"],out)
    mc.fig_curves(test,P,out)
    mc.fig_learning(m["curve"],out)
    mc.fig_importance({k:np.array([v[f] for f in gd.FEATS]) for k,v in m["importance"].items()},best,out)
    sel={(s.split("@")[0],float(s.split("@")[1])):v for s,v in m["selection"].items()}
    gold=np.mean([test["n"][(test["q"]==q)&(test["y"]==1)].sum()/test["tot"][test["q"]==q][0] for q in np.unique(test["q"])])
    mc.fig_selection(sel,[.6,.4,.2,.1,.05],out,gold)
    mc.fig_architecture(out)
    grid=json.loads((src/"grid_results.json").read_text(encoding="utf-8"))
    x=[.3,.4,.5,.6,.7]
    scores={r["method"]:r["recall"] for r in grid}
    values=np.array([[scores[f"cs:combo:{a}:mmr{l}"] for l in x] for a in x])
    fig,ax=plt.subplots(figsize=(7,6))
    ax.imshow(values,cmap="GnBu")
    for i,j in np.ndindex(values.shape):
        ax.text(j,i,f"{values[i,j]:.2%}",ha="center",va="center",color="white" if values[i,j]>(values.min()+values.max())/2 else "#163547")
    ax.set(xticks=range(5),xticklabels=x,yticks=range(5),yticklabels=x,xlabel="MMR λ",ylabel="Relevance weight α",title="Mean evidence recall · 40%, 20% and 10%")
    fig.savefig(out/"grid.png",dpi=160,bbox_inches="tight")
    plt.close(fig)
    print("PASS · selector confusion counts and test scores")

