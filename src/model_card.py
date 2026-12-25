"""Fit and evaluate sentence scorers, then export the MLP for Qwen selection.

All ranges are zero-based and half-open. The final run used 600 training,
100 validation and 400 test questions. Cached features depend on the input
data and embedding configuration. Use a fresh output directory for new data.
"""
import argparse, csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, average_precision_score, roc_auc_score, precision_recall_curve, roc_curve)
import gen_dataset as gd

INK, MUTED, GRID = "#1f2328", "#5b6470", "#e6e8eb"
BLUE, GREEN, VERM, PURPLE, GRAY = "#0072B2", "#009E73", "#D55E00", "#8E44AD", "#7d838c"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})
MODELS = ["lr", "mlp", "rf"]
NAME = {"lr": "Logistic regression", "mlp": "Neural network (MLP)", "rf": "Random forest", "rel": "Relevance only"}
COL = {"lr": GRAY, "mlp": GREEN, "rf": BLUE, "rel": VERM}


def rng_(s):
    a, b = s.split(":")
    return int(a), int(b)


# ------------------------------------------------------------------ features (cached)
def build_features(data, lo, hi, cache, idf, backup=None):
    """One row per sentence: 9 features, gold label, question number, token count, token budgets of the question.
    backup = a second folder (Google Drive): the finished features are copied there at once and restored from there
    after a disconnect, so an hour of embedding work is never lost."""
    bk = os.path.join(backup, os.path.basename(cache)) if backup else None
    if bk and os.path.exists(bk) and not os.path.exists(cache):
        import shutil; shutil.copy(bk, cache); print("features restored from", bk)
    if os.path.exists(cache):
        z = np.load(cache)
        if int(z["lo"]) == lo and int(z["hi"]) == hi:
            print("features loaded from", cache)
            return {k: z[k] for k in z.files}
    X, y, q, n, tot = [], [], [], [], []
    for k in range(lo, hi):
        r = data[k]
        items = gd.make_items(r, idf)
        for i in items:
            X.append(gd.feat_vec(i)); y.append(1 if i["s"]["gid"] else 0); q.append(k); n.append(i["n"])
            tot.append(r["total_tokens"])
        if (k - lo + 1) % 50 == 0:
            print(f"  features: {k - lo + 1}/{hi - lo} questions", flush=True)
    out = dict(X=np.array(X, dtype=np.float32), y=np.array(y, dtype=np.int8), q=np.array(q), n=np.array(n),
               tot=np.array(tot), lo=lo, hi=hi)
    np.savez_compressed(cache, **out)
    if bk:
        import shutil; os.makedirs(backup, exist_ok=True); shutil.copy(cache, bk); print("features backed up to", bk)
    return out


def take(F, lo, hi):
    m = (F["q"] >= lo) & (F["q"] < hi)
    return {k: F[k][m] for k in ("X", "y", "q", "n", "tot")}


# ------------------------------------------------------------------ metrics
def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)), recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)), roc_auc=float(roc_auc_score(y, p)),
                pr_auc=float(average_precision_score(y, p)), threshold=float(thr), tn=int(tn), fp=int(fp), fn=int(fn),
                tp=int(tp), n=int(len(y)), gold_share=float(np.mean(y)), majority_accuracy=float(1 - np.mean(y)))


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-9)
    return float(th[int(np.argmax(f))])


def fit_all(Xtr, ytr, models):
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = (Xtr - mean) / std
    fitted = {}
    for m in models:
        print(f"  training {m} on {len(ytr):,} sentences ({int(ytr.sum()):,} gold)", flush=True)
        fitted[m] = gd.fit_scorer(m, Z, ytr, 0.1 if m == "lr" else 1.0)
    return fitted, mean, std


def predict(clf, X, mean, std):
    return clf.predict_proba((X - mean) / std)[:, 1]


# ------------------------------------------------------------------ selection check (score order only, no MMR)
def selection_table(D, scores, fracs):
    """For each budget: pick sentences by score until the question's token budget is full; count gold / non-gold picked."""
    rows = {}
    qs = np.unique(D["q"])
    for name, s in scores.items():
        for f in fracs:
            tp = fp = fn = tn = 0
            rec = []
            for k in qs:
                m = np.where(D["q"] == k)[0]
                B = int(f * D["tot"][m[0]])
                order = m[np.argsort(-s[m], kind="stable")]
                used, pick = 0, []
                for j in order:
                    if used + D["n"][j] <= B:
                        used += D["n"][j]; pick.append(j)
                sel = np.zeros(len(D["y"]), bool); sel[pick] = True
                yy = D["y"][m].astype(bool); ss = sel[m]
                tp += int((yy & ss).sum()); fp += int((~yy & ss).sum()); fn += int((yy & ~ss).sum()); tn += int((~yy & ~ss).sum())
                rec.append((yy & ss).sum() / max(1, yy.sum()))
            rows[(name, f)] = dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                                   mean_question_recall=float(np.mean(rec)))
    return rows


# ------------------------------------------------------------------ figures
def cm_panel(ax, d, title):
    mat = np.array([[d["tn"], d["fp"]], [d["fn"], d["tp"]]])
    frac = mat / np.maximum(mat.sum(1, keepdims=True), 1)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:,}\n{frac[i, j]:.1%}", ha="center", va="center", fontsize=11,
                    color="white" if frac[i, j] > .6 else "#123456")
    ax.set(xticks=[0, 1], xticklabels=["Not gold", "Gold"], yticks=[0, 1], yticklabels=["Not gold", "Gold"], title=title)
    ax.set_xlabel("Predicted")


def fig_confusion(res, out, best):
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.6))
    for r, split in enumerate(("train", "test")):
        for c, m in enumerate(MODELS):
            cm_panel(axs[r, c], res[m][split], f"{NAME[m]} - {split}")
            if c == 0:
                axs[r, c].set_ylabel("Actual")
    fig.suptitle("Confusion matrices: is a sentence a gold sentence?  (numbers = sentences, % = share of each actual class)", fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{out}/fig9_confusion_matrices.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def fig_metrics(res, out):
    keys = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced acc."), ("precision", "Precision"),
            ("recall", "Recall"), ("f1", "F1"), ("pr_auc", "PR-AUC")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, split in zip(axs, ("train", "test")):
        for i, m in enumerate(MODELS):
            vals = [res[m][split][k] for k, _ in keys]
            ax.bar(np.arange(len(keys)) + (i - 1) * .27, vals, width=.27, color=COL[m], label=NAME[m])
        ax.set(xticks=range(len(keys)), xticklabels=[l for _, l in keys], ylim=(0, 1.05), title=f"{split.capitalize()} questions")
        ax.tick_params(axis="x", labelsize=10)
    axs[0].set_ylabel("Score")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.suptitle("Training vs test: same model, questions it saw vs questions it never saw", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f"{out}/fig10_train_vs_test_metrics.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def fig_curves(Dte, P, out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for m, p in P.items():
        pr, rc, _ = precision_recall_curve(Dte["y"], p); fpr, tpr, _ = roc_curve(Dte["y"], p)
        ap, auc = average_precision_score(Dte["y"], p), roc_auc_score(Dte["y"], p)
        lw = 2.6 if m != "rel" else 1.6
        axs[0].plot(rc, pr, color=COL[m], lw=lw, label=f"{NAME[m]}  (AP {ap:.3f})")
        axs[1].plot(fpr, tpr, color=COL[m], lw=lw, label=f"{NAME[m]}  (AUC {auc:.3f})")
    axs[0].axhline(Dte["y"].mean(), color=MUTED, ls=":", lw=1)
    axs[0].text(0.02, Dte["y"].mean() + .02, "random guessing", color=MUTED, fontsize=9)
    axs[1].plot([0, 1], [0, 1], ls=":", color=MUTED, lw=1)
    axs[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)"); axs[1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC (test)")
    for a in axs:
        a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.legend(loc="lower left" if a is axs[0] else "lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/fig11_pr_roc.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def fig_learning(curve, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for m in MODELS:
        xs = [c["questions"] for c in curve[m]]
        ax.plot(xs, [c["train_ap"] for c in curve[m]], color=COL[m], ls="--", lw=1.4)
        ax.plot(xs, [c["test_ap"] for c in curve[m]], color=COL[m], lw=2.6, marker="o", label=NAME[m])
    ax.set(xlabel="Number of training questions", ylabel="PR-AUC (average precision)", title="Learning curve (solid = test, dashed = train)")
    ax.legend(fontsize=9); ax.set_ylim(0, 1.02)
    fig.tight_layout(); fig.savefig(f"{out}/fig12_learning_curve.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def fig_importance(imp, best, out):
    names = [gd.FEATS[i] for i in np.argsort(imp[best])]
    vals = np.sort(imp[best])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.barh([n.replace("_", " ") for n in names], vals, color=COL[best])
    ax.axvline(0, color=MUTED, lw=.8)
    ax.set(xlabel="Drop in PR-AUC when this feature is shuffled (test)", title=f"What the {NAME[best].lower()} relies on")
    fig.tight_layout(); fig.savefig(f"{out}/fig13_feature_importance.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def fig_selection(sel, fracs, out, gold_tok_share):
    names = list(dict.fromkeys(k[0] for k in sel))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for nme in names:
        c = COL.get(nme, PURPLE) if nme != "random" else "#b8bcc3"
        lab = NAME.get(nme, "Random sentences" if nme == "random" else nme)
        axs[0].plot([100 * f for f in fracs], [sel[nme, f]["mean_question_recall"] for f in fracs], marker="o", color=c, lw=2.4 if nme in MODELS else 1.5, label=lab)
        axs[1].plot([100 * f for f in fracs], [sel[nme, f]["precision"] for f in fracs], marker="o", color=c, lw=2.4 if nme in MODELS else 1.5, label=lab)
    for a in axs:
        a.axvline(100 * gold_tok_share, color=MUTED, ls=":", lw=1.2); a.set_xlabel("Context budget (% of the full context)")
        a.invert_xaxis(); a.set_ylim(0, 1.02)
    axs[0].text(100 * gold_tok_share, 0.04, " gold text = %.1f%% of context" % (100 * gold_tok_share), color=MUTED, fontsize=9, ha="right")
    axs[0].set(ylabel="Gold-sentence recall", title="How much gold evidence is kept"); axs[1].set(ylabel="Precision", title="How much of the kept text is gold")
    axs[0].legend(fontsize=9, loc="lower left")
    fig.suptitle("Selection by score order only (no MMR): flat while the budget is much bigger than the gold text, then it bends", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{out}/fig14_selection_by_budget.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(10, 4.6)); ax.axis("off")
    layers = [("9 input\nfeatures", 9), ("hidden\n16 (ReLU)", 16), ("hidden\n8 (ReLU)", 8), ("output\ngold prob.", 1)]
    xs = [0.08, 0.36, 0.62, 0.88]; pos = []
    for (t, n), x in zip(layers, xs):
        shown = min(n, 9); ys = np.linspace(0.18, 0.82, shown) if shown > 1 else [0.5]
        pos.append([(x, y) for y in ys])
        for (a, b) in pos[-1]:
            ax.add_patch(plt.Circle((a, b), 0.018, color=GREEN if t.startswith("out") else BLUE, zorder=3))
        ax.text(x, 0.06, t, ha="center", va="center", fontsize=11)
    for L in range(3):
        for (a, b) in pos[L]:
            for (c, d) in pos[L + 1]:
                ax.plot([a, c], [b, d], color=GRID, lw=.6, zorder=1)
    ax.set_title("Learned scorer: a sentence's features in, 'is it a gold sentence?' probability out\n"
                 "features: relevance x3 (sentence, normalised, paragraph), density x4, log length, first-in-paragraph", fontsize=11)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.savefig(f"{out}/fig15_mlp_architecture.png", dpi=170, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--train", default="600:1200"); p.add_argument("--val", default="1200:1300"); p.add_argument("--test", default="0:400")
    p.add_argument("--out", default="model_card")
    p.add_argument("--tokenizer", default=gd.QWEN); p.add_argument("--rel", choices=["tfidf", "emb"], default="emb")
    p.add_argument("--rel_model", default=None)

    p.add_argument("--fracs", default="0.6,0.4,0.2,0.1,0.05")
    p.add_argument("--no_curve", action="store_true")
    p.add_argument("--backup", default=None, help="folder (e.g. on Google Drive) where finished features are saved at once")
    p.add_argument("--cached-only", action="store_true", help="Use frozen NPZ arrays without model downloads")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.cached_only:
        gd.set_tokenizer(a.tokenizer); gd.set_rel(a.rel, a.rel_model)
    models = MODELS
    (t0, t1), (v0, v1), (s0, s1) = rng_(a.train), rng_(a.val), rng_(a.test)
    data = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    assert max(t1, v1, s1) <= len(data), f"data has only {len(data)} questions"
    for x, y_ in ((t0, t1), (v0, v1), (s0, s1)):
        assert y_ > x
    spans = sorted([(t0, t1, "train"), (v0, v1, "val"), (s0, s1, "test")])
    for (a0, a1, n1), (b0, b1, n2) in zip(spans, spans[1:]):
        assert a1 <= b0, f"{n1} ({a0}:{a1}) overlaps {n2} ({b0}:{b1}); a fair test needs separate questions"
    idf = gd.build_idf(data)
    F = {}
    for tag, lo, hi in (("train", t0, t1), ("val", v0, v1), ("test", s0, s1)):
        print(f"[{tag}] questions {lo}..{hi - 1}")
        if a.cached_only:
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "features", f"features_{tag}_{lo}_{hi}.npz")
            with np.load(path, allow_pickle=False) as z:
                F[tag] = {k: z[k] for k in z.files}
            continue
        F[tag] = build_features(data, lo, hi, f"{a.out}/features_{tag}_{lo}_{hi}.npz", idf, a.backup)
    Dtr, Dva, Dte = F["train"], F["val"], F["test"]
    print("fitting models")
    fitted, mean, std = fit_all(Dtr["X"], Dtr["y"], models)

    res, P = {}, {}
    for m in models:
        ptr, pva, pte = (predict(fitted[m], D["X"], mean, std) for D in (Dtr, Dva, Dte))
        thr = best_threshold(Dva["y"], pva)                      # threshold chosen on validation questions only
        res[m] = dict(train=metrics(Dtr["y"], ptr, thr), val=metrics(Dva["y"], pva, thr), test=metrics(Dte["y"], pte, thr))
        P[m] = pte
    # baseline: raw relevance as the "classifier" (threshold also chosen on validation)
    rv, rt, rte = Dtr["X"][:, 0], Dva["X"][:, 0], Dte["X"][:, 0]
    thr = best_threshold(Dva["y"], rt)
    res["rel"] = dict(train=metrics(Dtr["y"], rv, thr), val=metrics(Dva["y"], rt, thr), test=metrics(Dte["y"], rte, thr))
    P["rel"] = rte

    np.savez_compressed(os.path.join(a.out,"refit_test_scores.npz"), **{m: P[m] for m in models})
    # table
    lines = [f"questions: train {t0}-{t1 - 1} ({t1 - t0}), validation {v0}-{v1 - 1} ({v1 - v0}), test {s0}-{s1 - 1} ({s1 - s0})",
             f"sentences: train {len(Dtr['y']):,}, val {len(Dva['y']):,}, test {len(Dte['y']):,}; gold share {100 * Dte['y'].mean():.1f}% "
             f"(so a model that says 'never gold' already gets {100 * (1 - Dte['y'].mean()):.1f}% accuracy)", "",
             f"{'model':22s}{'split':7s}{'acc':>7s}{'bal.acc':>9s}{'prec':>7s}{'recall':>8s}{'F1':>7s}{'ROC-AUC':>9s}{'PR-AUC':>8s}   TN / FP / FN / TP"]
    rows = []
    for m in models + ["rel"]:
        for sp in ("train", "val", "test"):
            d = res[m][sp]
            lines.append(f"{NAME[m]:22s}{sp:7s}{d['accuracy']:7.3f}{d['balanced_accuracy']:9.3f}{d['precision']:7.3f}{d['recall']:8.3f}{d['f1']:7.3f}"
                         f"{d['roc_auc']:9.3f}{d['pr_auc']:8.3f}   {d['tn']:,} / {d['fp']:,} / {d['fn']:,} / {d['tp']:,}")
            rows.append(dict(model=m, split=sp, **d))
        lines.append("")
    best = max(models, key=lambda m: res[m]["val"]["pr_auc"])
    lines.append(f"best model on validation PR-AUC: {NAME[best]}")

    # learning curve
    curve = {}
    if not a.no_curve:
        print("learning curve")
        qs_tr = np.unique(Dtr["q"])
        for m in models:
            curve[m] = []
            for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
                kq = qs_tr[: max(5, int(frac * len(qs_tr)))]
                msk = np.isin(Dtr["q"], kq)
                cl, mu, sd = fit_all(Dtr["X"][msk], Dtr["y"][msk], [m])
                c = cl[m]
                curve[m].append(dict(questions=int(len(kq)),
                                     train_ap=float(average_precision_score(Dtr["y"][msk], predict(c, Dtr["X"][msk], mu, sd))),
                                     test_ap=float(average_precision_score(Dte["y"], predict(c, Dte["X"], mu, sd)))))
        lines += ["", "learning curve (test PR-AUC by number of training questions):"]
        for m in models:
            lines.append(f"  {NAME[m]:22s}" + "  ".join(f"{c['questions']}q: {c['test_ap']:.3f}" for c in curve[m]))

    # permutation importance (test), drop in PR-AUC
    print("feature importance")
    rs = np.random.RandomState(0)
    idx = rs.choice(len(Dte["y"]), min(30000, len(Dte["y"])), replace=False)
    imp = {}
    for m in models:
        base = average_precision_score(Dte["y"][idx], predict(fitted[m], Dte["X"][idx], mean, std))
        drops = np.zeros(len(gd.FEATS))
        for j in range(len(gd.FEATS)):
            for _ in range(2):
                Xp = Dte["X"][idx].copy(); Xp[:, j] = rs.permutation(Xp[:, j])
                drops[j] += (base - average_precision_score(Dte["y"][idx], predict(fitted[m], Xp, mean, std))) / 2
        imp[m] = drops
    lines += ["", f"most important features for {NAME[best]} (drop in PR-AUC when shuffled):"]
    for j in np.argsort(-imp[best]):
        lines.append(f"  {gd.FEATS[j]:20s} {imp[best][j]:+.4f}")

    # selection by score order, on the test questions
    fracs = [float(x) for x in a.fracs.split(",")]
    scores = {m: P[m] for m in models}
    scores["rel"] = Dte["X"][:, 0]
    scores["random"] = np.random.RandomState(1).rand(len(Dte["y"]))
    sel = selection_table(Dte, scores, fracs)
    gold_tok = np.mean([Dte["n"][(Dte["q"] == k) & (Dte["y"] == 1)].sum() / Dte["tot"][Dte["q"] == k][0] for k in np.unique(Dte["q"])])
    lines += ["", f"selection by score order on the test questions (gold text = {100 * gold_tok:.1f}% of the full context)",
              f"{'method':22s}{'budget':>8s}{'recall':>9s}{'precision':>11s}   TP / FP / FN"]
    for nme in scores:
        for f in fracs:
            d = sel[nme, f]
            lines.append(f"{NAME.get(nme, nme):22s}{100 * f:7.0f}%{d['mean_question_recall']:9.3f}{d['precision']:11.3f}   {d['tp']:,} / {d['fp']:,} / {d['fn']:,}")

    txt = "\n".join(lines)
    print("\n" + txt)
    open(f"{a.out}/metrics.txt", "w").write(txt)
    json.dump(dict(results=res, curve=curve, importance={m: dict(zip(gd.FEATS, map(float, v))) for m, v in imp.items()},
                   selection={f"{k[0]}@{k[1]}": v for k, v in sel.items()}, best=best), open(f"{a.out}/metrics.json", "w"), indent=1)
    with open(f"{a.out}/metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    fig_confusion(res, a.out, best); fig_metrics(res, a.out); fig_curves(Dte, P, a.out)
    if curve:
        fig_learning(curve, a.out)
    fig_importance(imp, best, a.out); fig_selection(sel, fracs, a.out, gold_tok); fig_architecture(a.out)
    print("\nfigures written to", a.out)
    # Save the fitted estimators and the portable MLP weights.
    clf = fitted["mlp"]
    weights = dict(kind="mlp", feats=gd.FEATS, mean=mean.tolist(), std=std.tolist(),
                   weights=[w.tolist() for w in clf.coefs_], biases=[b.tolist() for b in clf.intercepts_],
                   trained_on=f"questions {t0}..{t1-1} (model_card.py)")
    sample = Dte["X"][:3000]
    np.testing.assert_allclose(gd.mlp_scores(sample, weights), predict(clf, sample, mean, std), atol=1e-4)
    with open(f"{a.out}/learned_mlp_t{t1-t0}.json", "w") as out:
        json.dump(weights, out, indent=2)
    import joblib
    for m in models:
        joblib.dump(dict(kind=m, model=fitted[m], mean=mean, std=std), f"{a.out}/model_{m}.joblib")


if __name__ == "__main__":
    main()
