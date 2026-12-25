"""Build noisy HotpotQA v4, score evidence and tune the hand-scored comparator.

The nine features and MMR selection order match the recorded experiment.
Use the 2,000-row file for training and the frozen 600-row file for Qwen.
"""

import argparse, json, math, random, re, string
from collections import Counter, defaultdict
from functools import lru_cache

STOP = set("a an the of and or to in on at for with by from is are was were be been it its this that these "
           "those as which who whom whose has have had not no but also many people often some other more "
           "about into can may one two".split())
ECHO_T = [
    "Many people are curious about {a} and {b}, and questions about {a} come up often in discussion.",
    "Discussions of {a} and {b} are common, and there is a lot that could be said about {b}.",
    "The subject of {a} is closely related to {b}, which is something many people find interesting.",
    "People often ask about {a}, and the same goes for {b} in a wide range of contexts.",
]

# "varied" style (default): filler and echo text are assembled from word banks, so no two are exactly alike
F_OPEN = ["It is worth noting that", "As is often the case,", "In general terms,", "Over time,", "Many observers agree that",
          "By most accounts,", "For many readers,", "In a broad sense,", "From one point of view,", "At the time,", ""]
F_SUBJ = ["this subject", "the matter", "the topic", "the situation", "this question", "the overall picture",
          "this area", "the discussion"]
F_PRED = ["has been discussed in many different contexts", "is seen differently by different groups",
          "has attracted a fair amount of general attention", "tends to vary from one source to another",
          "was shaped by a variety of factors", "is considered to be an important and interesting one",
          "can be understood in several ways", "is more complex than it first appears",
          "has grown in importance over the years", "is covered in a number of general references"]
F_TAIL = ["", " for a number of general reasons", " and many people have shared their views",
          " in a wide range of settings", " according to a variety of references", " for those who are interested"]
ECHO_V = ECHO_T + [
    "Discussions of {a} and {b} are common, and there is a lot that could be said about {c}.",
    "There is a long-running interest in {a}, and writers have often connected it with {b}.",
    "Anyone looking into {a} will sooner or later come across {b} as well as {c}.",
    "Opinions about {a} differ, and the link between {a} and {b} is discussed by many.",
    "Readers who care about {b} often want to know more about {a} too.",
    "A number of general sources mention {a}, {b} and {c} together without going into detail.",
    "Questions such as those about {a} are frequently raised alongside {b}.",
    "Interest in {c} has grown, and so has attention to {a} and {b}.",
    "It is common to find {a} discussed together with {b} in general overviews.",
]
SUFFIXES = tuple(sorted(["ations", "ation", "ments", "ment", "ings", "ing", "ers", "er", "ors", "or", "ed", "es", "s",
                         "ly", "ions", "ion"], key=len, reverse=True))

STEM = True
SIM = REL = "emb"
QWEN = "Qwen/Qwen2.5-7B-Instruct"
EMB_MODEL = "sentence-transformers/all-mpnet-base-v2"
REL_MODEL = "BAAI/bge-base-en-v1.5"
_MODELS = {}
METHODS = ["relevance_only", "cs:combo:0.6:mmr0.6", "learned:mlp:mmr0.6"]
FRACS = ("0.8", "0.6", "0.4", "0.2")
BASE = "results_qwen2.5-7b-instruct_v4f"

SYN = {"film": "movie", "films": "movies", "movie": "film", "directed": "helmed", "founded": "established",
       "established": "founded", "located": "situated", "famous": "renowned", "known": "recognized",
       "released": "issued", "published": "issued", "wrote": "authored", "written": "authored", "played": "portrayed",
       "member": "participant", "company": "firm", "large": "big", "small": "little", "began": "started",
       "started": "began", "career": "profession", "series": "show", "show": "series", "album": "record",
       "band": "group", "group": "band", "created": "made", "produced": "made", "died": "passed away",
       "built": "constructed", "constructed": "built", "became": "turned into", "player": "athlete",
       "former": "previous", "currently": "presently", "approximately": "roughly", "first": "initial",
       "largest": "biggest", "main": "principal", "several": "many", "novel": "book", "writer": "author",
       "author": "writer", "actor": "performer", "actress": "performer", "singer": "vocalist",
       "university": "college", "college": "university", "school": "academy", "studied": "trained",
       "lives": "resides", "worked": "was employed", "teacher": "instructor", "popular": "well liked",
       "reviews": "critiques", "received": "got", "translated": "rendered", "ran": "continued", "lead": "main",
       "role": "part", "drama": "dramatic work", "comedy": "humorous work", "person": "individual"}
HEDGE_PRE = ["Reportedly,", "According to some accounts,", "As noted elsewhere,", "In brief,", "By most accounts,"]
HEDGE_POST = [" as reported", " according to several sources", " by most accounts", " as is widely stated"]


def paraphrase(text, rng, strength=1.0):
    """Reword a sentence without touching names, numbers or capitalised words: swap known words for synonyms, drop one or
    two plain lower-case words, add a hedge. Inherited evidence labels can be imperfect after edits."""
    w = text.split()
    out = []
    for k, x in enumerate(w):
        core = x.strip(string.punctuation)
        low = core.lower()
        if k > 0 and low in SYN and core == low and rng.random() < 0.8 * strength:
            x = x.replace(core, SYN[low])
        out.append(x)
    plain = [k for k, x in enumerate(out) if k > 0 and x.isalpha() and x.islower() and x not in STOP and len(x) > 4]
    for k in sorted(rng.sample(plain, min(len(plain), 1 + int(strength > 0.9))), reverse=True):
        out.pop(k)
    s = " ".join(out)
    if rng.random() < 0.6 * strength:
        s = f"{rng.choice(HEDGE_PRE)} {s[0].lower() + s[1:]}" if s[:1].isupper() and not s[1:2].isupper() else s
    elif s.endswith("."):
        s = s[:-1] + rng.choice(HEDGE_POST) + "."
    return s


def _load_emb(name):
    if name not in _MODELS:
        from sentence_transformers import SentenceTransformer
        _MODELS[name] = SentenceTransformer(name)
    return _MODELS[name]


def encode(name, texts, kind):
    """Normalised embeddings. kind = 'query' or 'passage'; the prefixes that bge / e5 models need are added here."""
    low = name.lower()
    if "bge" in low and kind == "query":
        texts = ["Represent this sentence for searching relevant passages: " + x for x in texts]
    elif "e5" in low:
        texts = [("query: " if kind == "query" else "passage: ") + x for x in texts]
    return _load_emb(name).encode(list(texts), normalize_embeddings=True, show_progress_bar=False, batch_size=64)


def set_rel(name="emb", model=None):
    """Fail visibly if the selected embedding model is unavailable."""
    global REL, REL_MODEL
    REL, REL_MODEL = name, model or REL_MODEL
    if name == "emb":
        _load_emb(REL_MODEL)


def set_sim(name="emb", model=None):
    global SIM, EMB_MODEL
    SIM, EMB_MODEL = name, model or EMB_MODEL
    if name == "emb":
        _load_emb(EMB_MODEL)


TOK = None   # optional HF tokenizer; default counts whitespace-separated words


def set_tokenizer(name):
    global TOK
    if name:
        from transformers import AutoTokenizer
        TOK = AutoTokenizer.from_pretrained(name)


def tok(s): return re.findall(r"[a-z0-9]+", s.lower())
def ntok(s): return len(TOK.encode(s, add_special_tokens=False)) if TOK else len(s.split())


@lru_cache(maxsize=None)
def _stem(w):
    if any(ch.isdigit() for ch in w):
        return w
    for suf in SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            w = w[: -len(suf)]
            break
    return w[:-1] if len(w) > 4 and w.endswith("e") else w


def terms(text):
    """Content words of a text: lower-case, stop words removed, crudely stemmed."""
    ws = [w for w in tok(text) if w not in STOP]
    return [_stem(w) for w in ws] if STEM else ws


# ---------------------------------------------------------------- loading
def load_examples(n, seed, local=None):
    if local:
        raw = json.load(open(local, encoding="utf-8"))
        exs = [dict(_id=r["_id"], question=r["question"], answer=r["answer"],
                    titles=[t for t, _ in r["context"]], sents=[s for _, s in r["context"]],
                    sp=[(t, i) for t, i in r["supporting_facts"]]) for r in raw]
    else:
        from datasets import load_dataset
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        exs = [dict(_id=r["id"], question=r["question"], answer=r["answer"],
                    titles=r["context"]["title"], sents=r["context"]["sentences"],
                    sp=list(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))) for r in ds]
    random.Random(seed).shuffle(exs)
    return exs[:n]


# ---------------------------------------------------------------- building
def S(text, gid=None, kind="orig"): return dict(text=text, gid=gid, kind=kind)


def varied_filler(rng):
    f = f"{rng.choice(F_OPEN)} {rng.choice(F_SUBJ)} {rng.choice(F_PRED)}{rng.choice(F_TAIL)}.".strip()
    return f[0].upper() + f[1:]


def filler(rng, title=None, p_title=0.3):
    f = varied_filler(rng)
    if title and rng.random() < p_title:
        f = f"Regarding {title}, " + f[0].lower() + f[1:]
    return f


def echo_sentence(rng, kws):
    a, b = rng.sample(kws, 2)
    return rng.choice(ECHO_V).format(a=a, b=b, c=rng.choice(kws))


def rand_date(rng2, year):
    return f"{year}-{rng2.randint(1, 12):02d}-{rng2.randint(1, 28):02d}"


def build_example(ex, rng, dil, n_echo, n_dup, keep_dist, rng2, para=1.0):
    gold = {}
    for t, i in ex["sp"]:
        gold.setdefault(t, set()).add(i)
    chunks = []
    dist_idx = [k for k, t in enumerate(ex["titles"]) if t not in gold]
    keep = set(rng.sample(dist_idx, min(keep_dist, len(dist_idx))))
    for k, (t, ss) in enumerate(zip(ex["titles"], ex["sents"])):
        if t in gold:                                     # gold paragraph: untouched
            sents = [S(s.strip(), gid=f"{t}:{i}" if i in gold[t] else None) for i, s in enumerate(ss)]
            chunks.append(dict(title=t, kind="gold", dup_of=None, sentences=sents))
        elif k in keep:                                   # distractor paragraph: diluted
            sents = []
            for s in ss:
                if not s.strip():
                    continue
                sents.append(S(s.strip()))
                for _ in range(dil):
                    sents.append(S(filler(rng, t), kind="filler"))
            chunks.append(dict(title=t, kind="distractor", dup_of=None, sentences=sents))

    # echo-fluff: shares the question's words, carries no facts
    kws = [w for w in dict.fromkeys(tok(ex["question"])) if w not in STOP and len(w) > 2]
    for e in range(n_echo):
        if len(kws) < 2:
            break
        sents = []
        for _ in range(rng.randint(3, 4)):
            sents.append(S(echo_sentence(rng, kws), kind="echo"))
        chunks.append(dict(title=f"Overview of {kws[e % len(kws)]}", kind="echo", dup_of=None, sentences=sents))

    # near-duplicates: copy of a chunk, one non-gold sentence dropped, one filler sentence added
    pool = [c for c in chunks if c["kind"] in ("gold", "distractor")]
    golds = [c for c in pool if c["kind"] == "gold"]
    for d in range(n_dup):
        if not pool:
            break
        src = rng.choice(golds) if (d < 2 and golds) else rng.choice(pool)
        sents = [dict(s) for s in src["sentences"]]
        drop = [i for i, s in enumerate(sents) if s["gid"] is None and s["kind"] == "orig"]
        if drop and len(sents) > 2:
            sents.pop(rng.choice(drop))
        if para > 0:                                      # v4: reworded copy (a different order, synonyms, hedges)
            for s in sents:
                if s["kind"] == "orig":
                    s["text"] = paraphrase(s["text"], rng, para)
            rng.shuffle(sents)
        sents.insert(rng.randint(0, len(sents)), S(filler(rng), kind="filler"))
        for s in sents:
            if s["kind"] == "orig":
                s["kind"] = "dup"
        chunks.append(dict(title=src["title"], kind="dup", dup_of=src["title"], sentences=sents))


    # Keep the original per-question date stream for file compatibility.
    gold_year, src_date = {}, {}
    for c in chunks:
        if c["kind"] == "gold":
            gold_year[c["title"]] = rng2.randint(2022, 2024)
            src_date[c["title"]] = c["date"] = rand_date(rng2, gold_year[c["title"]])
        elif c["kind"] in ("distractor", "echo"):
            c["date"] = rand_date(rng2, rng2.randint(2015, 2024))
            if c["kind"] == "distractor":
                src_date[c["title"]] = c["date"]
    for c in chunks:
        if c["kind"] == "dup":
            c["date"] = src_date[c["dup_of"]]

    rng.shuffle(chunks)
    for i, c in enumerate(chunks):
        c["chunk_id"] = i
    gold_tok = sum(ntok(ex["sents"][ex["titles"].index(t)][i]) for t, i in ex["sp"])
    return dict(id=ex["_id"], question=ex["question"], answer=ex["answer"], chunks=chunks, contra=[],
                gold_tokens=gold_tok, total_tokens=sum(ntok(s["text"]) for c in chunks for s in c["sentences"]))


def cmd_build(a):
    rng = random.Random(a.seed)
    examples = load_examples(a.n, a.seed, a.local)
    if len(examples) != a.n:
        raise ValueError("Insufficient source questions for this build")
    with open(a.out, "x", encoding="utf-8") as out:
        for ex in examples:
            row = build_example(ex, rng, dil=4, n_echo=5, n_dup=4, keep_dist=4,
                                rng2=random.Random(f"{a.seed}:{ex['_id']}"))
            row["budgets"] = {str(f): int(f * row["total_tokens"]) for f in (1.0, 0.8, 0.6, 0.4, 0.2)}
            print(json.dumps(row), file=out)
    print(f"Wrote {len(examples)} questions to {a.out}")


DENSITIES = ["novel", "tfidf", "entnum", "lexical", "combo"]   # combo = mean of novel and entnum (each min-max normalised)

def vec(words, idf):
    c = Counter(words)
    return {w: (1 + math.log(n)) * idf.get(w, 1.0) for w, n in c.items()}


def cos(u, v):
    if not u or not v:
        return 0.0
    num = sum(x * v.get(w, 0.0) for w, x in u.items())
    den = math.sqrt(sum(x * x for x in u.values())) * math.sqrt(sum(x * x for x in v.values()))
    return num / den if den else 0.0


def build_idf(rows):
    df, N = Counter(), 0
    for r in rows:
        for c in r["chunks"]:
            for s in c["sentences"]:
                N += 1
                df.update(set(terms(s["text"])))
    return {w: math.log((N + 1) / (n + 1)) + 1 for w, n in df.items()}


def density(text, idf):
    return sum(idf.get(w, 1.0) for w in set(terms(text))) / max(1, ntok(text))     # unique TF-IDF mass per token


def dens_entnum(text):
    """Share of words that are numbers or names (contain a digit, or are capitalised and not the first word). No model."""
    w = text.split()
    return sum(1 for k, x in enumerate(w) if any(c.isdigit() for c in x) or (k > 0 and x[:1].isupper())) / max(1, len(w))


def dens_lexical(text):
    """Content-word ratio (lexical density): share of the words that are not stop words."""
    return len(terms(text)) / max(1, len(tok(text)))


def dens_novel(tw, qt, idf, n):
    """Information NOT already in the question: idf mass of the sentence's distinct content words that the question
    does not contain, per token. An echo sentence (repeats the question's words) scores ~0; a sentence that brings
    new names / numbers scores high."""
    return sum(idf.get(w, 1.0) for w in set(tw) - qt) / max(1, n)


def bud(r, f):
    """Token budget of question r at fraction f (any fraction works, e.g. 0.1 or 0.05, even if the file was built without it)."""
    return r["budgets"].get(str(f), int(float(f) * r["total_tokens"]))


def make_items(r, idf):
    """One record per sentence: relevance to the question (sentence and chunk level), density, vector, length, date."""
    qt = set(terms(r["question"]))
    q = vec(terms(r["question"]), idf)
    items, idx = [], 0
    for c in r["chunks"]:
        c_rel = cos(q, vec(terms(" ".join(s["text"] for s in c["sentences"])), idf))
        for pos, s in enumerate(c["sentences"]):
            tw = terms(s["text"])
            sv = vec(tw, idf)
            d = density(s["text"], idf)
            items.append(dict(s=s, c=c["chunk_id"], title=c["title"], ckind=c["kind"], date=c.get("date"),
                              c_rel=c_rel, rel=cos(q, sv), dens=d, sv=sv, tw=set(tw), qt=qt,
                              dens_all={"novel": dens_novel(tw, qt, idf, ntok(s["text"])), "tfidf": d, "entnum": dens_entnum(s["text"]), "lexical": dens_lexical(s["text"])},
                              n=ntok(s["text"]), idx=idx, pos=pos))
            idx += 1
    if REL == "emb" and items:                           # embedding relevance, aware of the paragraph title
        qv = encode(REL_MODEL, [r["question"]], "query")[0]
        Es = encode(REL_MODEL, [f'{i["title"]}. {i["s"]["text"]}' for i in items], "passage")
        by_chunk = defaultdict(list)
        for i in items:
            by_chunk[i["c"]].append(i)
        cids = list(by_chunk)
        Ec = encode(REL_MODEL, [by_chunk[c][0]["title"] + ". " + " ".join(x["s"]["text"] for x in by_chunk[c]) for c in cids],
                    "passage")
        crel = {c: max(0.0, float(Ec[k] @ qv)) for k, c in enumerate(cids)}
        for k, i in enumerate(items):
            i["rel"] = max(0.0, float(Es[k] @ qv))
            i["c_rel"] = crel[i["c"]]
    # per-question min-max normalisation, so relevance and density can be added on one 0..1 scale
    def norm01(vals):
        lo, hi = min(vals), max(vals)
        return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in vals]
    rn = norm01([i["rel"] for i in items])
    dn = {k: norm01([i["dens_all"][k] for i in items]) for k in DENSITIES if k != "combo"}
    dn["combo"] = [(a + b) / 2 for a, b in zip(dn["novel"], dn["entnum"])]
    for n_, i in enumerate(items):
        i["dens_all"]["combo"] = dn["combo"][n_]
    for n_, i in enumerate(items):
        i["rel_n"] = rn[n_]
        i["dens_n"] = {k: dn[k][n_] for k in DENSITIES}
    return items


def pick_relevance(items, B):
    """Baseline: rank chunks by relevance, fill budget chunk by chunk, truncating at sentence level."""
    groups = defaultdict(list)
    for i in items:
        groups[i["c"]].append(i)
    used, chosen = 0, []
    for cid in sorted(groups, key=lambda c: -groups[c][0]["c_rel"]):
        for i in groups[cid]:
            if used + i["n"] <= B:
                used += i["n"]
                chosen.append(i)
    return chosen


def _embed(items):
    """MPNet sentence embeddings of one question's sentences (normalised), cached on the first item."""
    if "_emb" not in items[0]:
        import numpy as np
        items[0]["_emb"] = np.asarray(encode(EMB_MODEL, [i["s"]["text"] for i in items], "passage"))
    return items[0]["_emb"]


def pair_cos(items, a, b):
    """Similarity of two sentences, cached per question: word-vector cosine (SIM='tfidf') or MPNet cosine (SIM='emb')."""
    cache = items[0].setdefault("_cos", {}) if items else {}
    key = (a, b) if a < b else (b, a)
    if key not in cache:
        if SIM == "emb":
            E = _embed(items)
            cache[key] = float(E[a] @ E[b])
        else:
            cache[key] = cos(items[a]["sv"], items[b]["sv"])
    return cache[key]


def pick_mmr(items, B, sc, lam):
    """Select whole sentences, updating the maximum similarity after each pick."""
    top = max(sc) if sc and max(sc) > 0 else 1.0
    sc = [x / top for x in sc]                                  # 0..1, so lam is meaningful for every score type
    order = sorted(range(len(items)), key=lambda k: -sc[k])
    used, chosen = 0, []
    remaining = [k for k in order if items[k]["n"] <= B]
    best_sim = {k: 0.0 for k in remaining}                  # max cosine of each candidate to the chosen set
    while remaining:
        fit = [k for k in remaining if used + items[k]["n"] <= B]
        if not fit:
            break
        k = max(fit, key=lambda k: lam * sc[k] - (1 - lam) * best_sim[k])
        used += items[k]["n"]
        chosen.append(k)
        remaining.remove(k)
        for j in remaining:
            best_sim[j] = max(best_sim[j], pair_cos(items, j, k))
    return [items[k] for k in chosen]


FEATS = ["relevance", "relevance_norm", "chunk_relevance", "dens_novel", "dens_entnum", "dens_tfidf", "dens_lexical",
         "log_length", "first_in_paragraph"]

def feat_vec(i):
    return [i["rel"], i["rel_n"], i["c_rel"], i["dens_n"]["novel"], i["dens_n"]["entnum"], i["dens_n"]["tfidf"],
            i["dens_n"]["lexical"], math.log(1 + i["n"]), float(i["pos"] == 0)]


def load_weights(path):
    """Validate the saved MLP before using its column order and scaling."""
    import numpy as np
    with open(path, encoding="utf-8") as src:
        w = json.load(src)
    if w.get("kind") != "mlp" or w.get("feats", FEATS) != FEATS:
        raise ValueError("Expected the nine-feature CT707 MLP")
    for key, shape in (("mean", (9,)), ("std", (9,))):
        a = np.asarray(w[key])
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid MLP {key}")
    if np.any(np.asarray(w["std"]) <= 0):
        raise ValueError("Invalid MLP standard deviation")
    for key, shapes in (("weights", [(9, 16), (16, 8), (8, 1)]), ("biases", [(16,), (8,), (1,)])):
        if [np.shape(v) for v in w[key]] != shapes or not all(np.isfinite(v).all() for v in w[key]):
            raise ValueError(f"Invalid MLP {key}")
    return w


def mlp_scores(X, w):
    import numpy as np
    X = (np.asarray(X) - w["mean"]) / w["std"]
    for k, (weight, bias) in enumerate(zip(w["weights"], w["biases"])):
        X = X @ np.asarray(weight) + bias
        if k < len(w["weights"]) - 1:
            X = np.maximum(X, 0.0)
    return (1 / (1 + np.exp(-np.clip(X[:, 0], -30, 30)))).tolist()


def choose(method, items, B, weights=None):
    if method == METHODS[0]:
        return pick_relevance(items, B)
    if method == METHODS[2]:
        if weights is None:
            raise ValueError("Load learned_mlp_t600.json before selecting with the MLP")
        scores = mlp_scores([feat_vec(i) for i in items], weights)
        return pick_mmr(items, B, scores, 0.6)
    if method.startswith("cs:combo:"):
        _, _, alpha, mmr = method.split(":")
        a = float(alpha)
        scores = [a * i["rel_n"] + (1 - a) * i["dens_n"]["combo"] for i in items]
        return pick_mmr(items, B, scores, float(mmr.removeprefix("mmr")))
    raise ValueError(f"Unsupported selection method {method}")


def fit_scorer(kind, Z, y, C=1.0):
    """Fit one of the learned scorers on standardised features Z and gold labels y. kind = lr | mlp | rf.
    The model card uses a validation split for scorer selection."""
    import numpy as np
    if kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        rng = np.random.RandomState(0)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        idx = np.concatenate([neg, rng.choice(pos, size=len(neg), replace=True)])      # balance the classes by repeating gold sentences
        return MLPClassifier(hidden_layer_sizes=(16, 8), alpha=1e-2, early_stopping=True, validation_fraction=0.15,
                             max_iter=500, random_state=0).fit(Z[idx], y[idx])
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5, class_weight="balanced",
                                      n_jobs=-1, random_state=0).fit(Z, y)
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(class_weight="balanced", C=C, max_iter=2000).fit(Z, y)


def cmd_tune(a):
    """Grid search for the best content-score setting: density measure x alpha x lambda.
    The objective is the mean gold-sentence recall at the tight budgets; ties are broken by less junk."""
    data = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    idf = build_idf(data)
    if len(data) < a.start + a.n:
        raise ValueError("The grid requires rows 600 through 1199")
    data = data[a.start:a.start + a.n]
    fr = [str(float(x)) for x in a.fracs.split(",")]
    dens = a.densities.split(",")
    alphas = a.alphas.split(",")
    lams = [float(x) for x in a.lambdas.split(",")]
    combos = [f"cs:{d}:{al}:mmr{lam:g}" for d in dens for al in alphas for lam in lams]
    stat = {m: dict(rec=[], junk=[], rep=[]) for m in combos}
    for qi, r in enumerate(data):
        gids = {s["gid"] for c in r["chunks"] for s in c["sentences"] if s["gid"]}
        items = make_items(r, idf)
        for m in combos:
            for f in fr:
                got = choose(m, items, bud(r, f))
                stat[m]["rec"].append(len({i["s"]["gid"] for i in got if i["s"]["gid"]} & gids) / len(gids))
                tt = sum(i["n"] for i in got) or 1
                stat[m]["junk"].append(sum(i["n"] for i in got if i["s"]["kind"] in ("filler", "echo", "dup")) / tt)
                ks = [i["idx"] for i in got]
                stat[m]["rep"].append(sum(1 for x in ks if any(pair_cos(items, x, y) > 0.8 for y in ks if y < x)) / max(1, len(ks)))
        if (qi + 1) % 50 == 0:
            print(f"  tuned on {qi + 1}/{len(data)} questions", flush=True)
    rows = sorted(((sum(v["rec"]) / len(v["rec"]), sum(v["junk"]) / len(v["junk"]), sum(v["rep"]) / len(v["rep"]), m)
                   for m, v in stat.items()), key=lambda x: (-round(x[0], 4), x[1]))
    print(f"\n{len(data)} questions | objective = mean gold recall at budgets {a.fracs} | {len(combos)} settings tried")
    print(f"  {'setting':28s} {'recall':>8s} {'junk':>8s} {'repeat':>8s}")
    for rec, junk, rp, m in rows[: a.top]:
        print(f"  {m:28s} {rec:8.4f} {junk:8.3f} {rp:8.3f}")
    print("\nbest setting for each density measure:")
    for d in dens:
        rec, junk, rp, m = next(x for x in rows if x[3].startswith(f"cs:{d}:"))
        print(f"  {m:28s} {rec:8.4f} {junk:8.3f} {rp:8.3f}")
    print(f"\nBEST: {rows[0][3]}")
    if a.out:
        json.dump([dict(method=m, recall=r_, junk=j, repeat=p_) for r_, j, p_, m in rows], open(a.out, "w"), indent=1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Generate the v4 dataset in a fresh location")
    build.add_argument("--local", help="Optional original HotpotQA distractor JSON")
    build.add_argument("--n", type=int, default=2000)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--out", default="hotpot_v4_2000.jsonl")
    tune = sub.add_parser("tune", help="Compare 25 alpha and lambda combinations")
    tune.add_argument("--data", default="hotpot_v4_2000.jsonl")
    tune.add_argument("--out", default="grid_results.json")
    tune.set_defaults(start=600, n=600, fracs="0.4,0.2,0.1", densities="combo",
                      alphas="0.3,0.4,0.5,0.6,0.7", lambdas="0.3,0.4,0.5,0.6,0.7", top=25)
    args = cli.parse_args()
    set_tokenizer(QWEN)
    if args.command == "build":
        cmd_build(args)
    else:
        set_rel()
        set_sim()
        cmd_tune(args)
