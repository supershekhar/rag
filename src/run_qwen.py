"""Generate CT707 baseline answers or one assigned part using Qwen2.5-7B.

The two selection methods share the frozen pool and use a 20/40/60/80% budget.
Results append by complete question. Only resume an unchanged configuration.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import string

import gen_dataset as gd

MODEL = gd.QWEN
SYSTEM = ("You answer questions using only the given context. "
          "Reply with the shortest possible answer (a few words). No explanation.")


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_em(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    em = float(norm(pred) == norm(gold))
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0, em
    pr, rc = ns / len(p), ns / len(g)
    return 2 * pr * rc / (pr + rc), em


def render(chosen):
    """Put selected sentences back in original order, grouped under their paragraph title."""
    out, cur, title, buf = [], None, None, []
    for i in sorted(chosen, key=lambda i: i["idx"]):
        if i["c"] != cur:
            if buf:
                out.append(f"[{title}] " + " ".join(buf))
            cur, title, buf = i["c"], i["title"], []
        buf.append(i["s"]["text"])
    if buf:
        out.append(f"[{title}] " + " ".join(buf))
    return "\n\n".join(out)


# ---------------------------------------------------------------- model
class Qwen:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        self.torch, self.tk = torch, gd.TOK
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": 0})
        self.model.eval()

    def ask(self, ctx, question):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"}]
        text = self.tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tk(text, return_tensors="pt").to(self.model.device)
        try:
            with self.torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=self.tk.eos_token_id)
        except self.torch.cuda.OutOfMemoryError:
            del enc
            self.torch.cuda.empty_cache()
            return None                                  # caller drops the whole question (same for every method)
        return self.tk.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def jobs_for(role):
    if role == "baseline":
        return [("full", "1.0"), ("oracle", "1.0")] + [(gd.METHODS[0], f) for f in gd.FRACS]
    return [(method, f) for method in gd.METHODS[1:] for f in gd.FRACS]


def run(data, outdir, part, role="part", weights=None):
    """Read all 600 rows for IDF before taking the assigned question range."""
    if role not in ("part", "baseline") or part not in range(1, 5):
        raise ValueError("Use a part from 1 to 4 or the baseline role")
    records = [json.loads(line) for line in Path(data).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) != 600 or len({r["id"] for r in records}) != 600:
        raise ValueError("Expected the frozen 600-question hotpot_v4.jsonl")
    start, stop = (0, 400) if role == "baseline" else (100 * (part - 1), 100 * part)
    selected = [r for r in records[start:stop] if r["total_tokens"] <= 6000]
    # Keep the historical coverage mask so the common set stays fixed.
    # Unmatched questions still have predictions for the two MMR methods.
    if role == "baseline":
        mask = Path(__file__).resolve().parents[1] / "data" / "paired_ids.txt"
        paired = set(mask.read_text(encoding="utf-8").splitlines())
        selected = [r for r in selected if r["id"] in paired]
        if len(selected) != len(paired):
            raise ValueError("Incompatible question IDs")
    jobs = jobs_for(role)
    stem = gd.BASE if role == "baseline" else f"{gd.BASE}_p{part}"
    output = Path(outdir) / (stem + ".jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    allowed = {(r["id"], m, f): r["answer"] for r in selected for m, f in jobs}
    done = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"], row["method"], row["frac"]
            if (key in done or key not in allowed or row["model"] != MODEL
                    or row["gold"] != allowed[key] or row["pred"] == "dry"):
                raise ValueError(f"Unexpected record in {output}. Use a separate output folder.")
            done.add(key)
    todo = [r for r in selected if any((r["id"], m, f) not in done for m, f in jobs)]
    print(f"{len(selected)} eligible questions, {len(todo)} remaining", flush=True)
    if not todo:
        return output
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU inference requires a CUDA runtime. Use the main notebook to review saved results.")
    params = gd.load_weights(weights) if role == "part" else None
    gd.set_tokenizer(MODEL)
    gd.set_rel()
    if role == "part":
        gd.set_sim()
    idf = gd.build_idf(records)
    reader = Qwen()
    missed = []
    with output.open("a", encoding="utf-8") as file:
        for j, record in enumerate(todo, 1):
            items = gd.make_items(record, idf)
            batch = []
            for method, frac in jobs:
                if (record["id"], method, frac) in done:
                    continue
                if method == "full":
                    chosen = items
                elif method == "oracle":
                    chosen = [i for i in items if i["ckind"] == "gold"]
                else:
                    chosen = gd.choose(method, items, gd.bud(record, frac), params)
                context = render(chosen)
                answer = reader.ask(context, record["question"])
                if answer is None:
                    missed.append(record["id"])
                    break
                f1, em = f1_em(answer, record["answer"])
                batch.append(dict(id=record["id"], method=method, frac=frac, pred=answer,
                                  gold=record["answer"], f1=f1, em=em,
                                  ctx_tokens=gd.ntok(context), model=MODEL))
            else:
                file.writelines(json.dumps(row) + "\n" for row in batch)
                file.flush()
            print(f"{j}/{len(todo)} questions processed, {len(missed)} out of memory", flush=True)
    if missed:
        raise RuntimeError(f"Saved complete questions. Restart the same part to retry {len(missed)} IDs: {missed}")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="hotpot_v4.jsonl")
    p.add_argument("--outdir", default="runs")
    p.add_argument("--weights", default="learned_mlp_t600.json")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--part", type=int, choices=range(1, 5))
    group.add_argument("--baseline", action="store_true", help="Generate full, oracle and relevance answers")
    args = p.parse_args()
    print(run(args.data, args.outdir, args.part or 1, "baseline" if args.baseline else "part", args.weights))
