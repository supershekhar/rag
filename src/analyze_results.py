"""Compute paired Qwen answer statistics using 10,000 question-level resamples."""
import argparse
import json
import os
from pathlib import Path
import numpy as np

from gen_dataset import QWEN, METHODS, FRACS
from merge_results import read_records, EXPECTED
from make_figures import plot_summary

BASELINES = ("relevance_only",)

def analyze(cells, ids, tag, fr, args):
    n = len(ids)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(args.boot, n))
    bm = lambda v: v[idx].mean(axis=1)
    keys = [("full", "1.0"), ("oracle", "1.0")] + [(m, f) for m in METHODS for f in fr]
    S = {}
    for m, f in keys:
        g = lambda k: np.array([cells[(i, m, f)][k] for i in ids], dtype=float)
        f1, em, tk = g("f1"), g("em"), g("ctx_tokens")
        b = bm(f1)
        S[(m, f)] = dict(f1=f1.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                         em=em.mean(), tok=tk.mean(), v=f1)
    full, orc = S[("full", "1.0")], S[("oracle", "1.0")]
    out = [f"# Results ({tag}, {n} questions)", "",
           f"- full context: F1 {full['f1']:.3f} [{full['lo']:.3f}, {full['hi']:.3f}], EM {full['em']:.3f}, {full['tok']:.0f} tokens",
           f"- oracle (2 gold paragraphs): F1 {orc['f1']:.3f} [{orc['lo']:.3f}, {orc['hi']:.3f}], EM {orc['em']:.3f}, {orc['tok']:.0f} tokens", "",
           "## F1 / EM / tokens per method and budget (F1 with 95% bootstrap interval)", "",
           "| Method | Budget | F1 | 95% interval | EM | Avg tokens | Tokens vs full |", "|---|---|---|---|---|---|"]
    out.append(f"| Full context | 100% | {full['f1']:.3f} | [{full['lo']:.3f}, {full['hi']:.3f}] | {full['em']:.3f} | {full['tok']:.0f} | 100% |")
    for f in fr:
        for m in METHODS:
            s = S[(m, f)]
            out.append(f"| {m} | {float(f)*100:.0f}% | {s['f1']:.3f} | [{s['lo']:.3f}, {s['hi']:.3f}] | {s['em']:.3f} | "
                       f"{s['tok']:.0f} | {100*s['tok']/full['tok']:.0f}% |")

    out += ["", "## Paired differences in F1 (positive = first is better)", "",
            "| Comparison | Budget | Mean difference | 95% interval | Interval excludes 0 |", "|---|---|---|---|---|"]
    comps = []
    refs = [x for x in BASELINES if x in METHODS]
    dm = [m for m in METHODS if m not in BASELINES]            # every method that uses density
    for f in fr:
        for ref in refs:
            comps += [(f"{m} vs {ref}", f, (m, f), (ref, f)) for m in dm]
    for f in fr:
        comps += [(f"{m} vs full context", f, (m, f), ("full", "1.0")) for m in METHODS]
    comps += [(f"{METHODS[2]} vs {METHODS[1]}", f, (METHODS[2], f), (METHODS[1], f)) for f in fr]
    D = {}
    for name, f, a, b_ in comps:
        d = S[a]["v"] - S[b_]["v"]
        bd = bm(d)
        lo, hi = np.percentile(bd, 2.5), np.percentile(bd, 97.5)
        D[(name, f)] = (d.mean(), lo, hi)
        out.append(f"| {name} | {float(f)*100:.0f}% | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {'yes' if lo > 0 or hi < 0 else 'no'} |")

    # ---- one number per method: F1 averaged over ALL tested budgets
    avg = {m: np.mean([S[(m, f)]["v"] for f in fr], axis=0) for m in METHODS}
    AV = {}
    out += ["", "## F1 averaged over all tested budgets (one paired test per method instead of one per budget)", "",
            "| Method | Mean F1 over budgets | 95% interval | vs relevance_only | vs full context |", "|---|---|---|---|---|"]
    for m in METHODS:
        b = bm(avg[m])
        row = dict(mean=float(avg[m].mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))
        cells_ = []
        for ref, vec in (("relevance_only", avg.get("relevance_only")), ("full", full["v"])):
            if vec is None or ref == m:
                cells_.append("-")
                continue
            d = avg[m] - vec
            bd = bm(d)
            lo, hi = float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))
            row[ref] = [float(d.mean()), lo, hi]
            cells_.append(f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}")
        AV[m] = row
        out.append(f"| {m} | {row['mean']:.3f} | [{row['lo']:.3f}, {row['hi']:.3f}] | " + " | ".join(cells_) + " |")
    out += ["", "(* = the 95% interval of the paired difference excludes 0)"]

    out += ["", f"## Smallest budget that keeps at least {args.keep*100:.0f}% of the full-context F1", ""]
    for m in METHODS:
        ok = [f for f in fr if S[(m, f)]["f1"] >= args.keep * full["f1"]]
        if ok:
            f = min(ok, key=float)
            out.append(f"- {m}: {float(f)*100:.0f}% budget, {S[(m, f)]['tok']:.0f} tokens "
                       f"({100*S[(m, f)]['tok']/full['tok']:.0f}% of full), F1 {S[(m, f)]['f1']:.3f}")
        else:
            out.append(f"- {m}: no tested budget reaches this level")
    md = "\n".join(out) + "\n"
    open(os.path.join(args.outdir, f"results_{tag}.md"), "w").write(md)
    clean = lambda d: {k: float(v) for k, v in d.items() if k != "v"}
    summ = dict(tag=tag, n=n, fracs=list(fr), methods=list(METHODS), model=args.model_label,
                full=clean(full), oracle=clean(orc),
                AVG=AV,
                S={f"{m}|{f}": clean(s_) for (m, f), s_ in S.items()},
                D={f"{name}|{f}": [float(x) for x in v] for (name, f), v in D.items()})
    spath = os.path.join(args.outdir, f"summary_{tag}.json")
    json.dump(summ, open(spath, "w"), indent=1)

    if not getattr(args, "skip_plot", False):
        plot_summary(summ, Path(args.outdir) / ("figures" if tag == "answerable" else "figures_all"))
    return summ


def evaluate(results, outdir, boot=10000):
    """Use the same complete IDs at every budget. Apply the oracle filter second."""
    cells = read_records([results])
    ids = sorted({key[0] for key in cells})
    complete = [q for q in ids if all((q, m, f) in cells for m, f in EXPECTED)]
    print(f"{len(complete)} complete questions out of {len(ids)}")
    if len(complete) < 10:
        raise ValueError("Too few complete questions for a paired comparison")
    subset = [q for q in complete if cells[q, "oracle", "1.0"]["f1"] >= 0.5]
    args = argparse.Namespace(outdir=outdir, boot=boot, keep=0.95, model_label=QWEN.split("/")[-1])
    Path(outdir).mkdir(exist_ok=True, parents=True)
    summaries = {"all": analyze(cells, complete, "all", list(FRACS), args)}
    if len(subset) >= 10:
        summaries["answerable"] = analyze(cells, subset, "answerable", list(FRACS), args)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    parser.add_argument("--outdir", default="analysis_merged")
    args = parser.parse_args()
    evaluate(args.results, args.outdir)
