"""CT707 release entry point. All new work stays under build/."""
import argparse, csv, gzip, hashlib, json, math, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"src"))
from merge_results import read_records, EXPECTED, from_parts
from gen_dataset import METHODS, FRACS, BASE

R, TMP = ROOT/"results", ROOT/"build"
SMALL, BIG = TMP/"hotpot_v4.jsonl", TMP/"hotpot_v4_2000.jsonl"
WEIGHTS = ROOT/"models/learned_mlp_t600.json"
DATA = ROOT/"data/hotpot_v4_2000.jsonl.gz"
GOLD = R/"analysis_merged"
MERGED = "results_v4f_merged.jsonl"
PAIRED = "results_paired_362q.jsonl"
def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def unpack():
    TMP.mkdir(exist_ok=True)
    with gzip.open(DATA, "rb") as f:
        lines = f.readlines()
    require(len(lines)==2000, "Wrong corpus length")
    for path, lineset in [(SMALL,lines[:600]), (BIG,lines)]:
        content = b"".join(lineset)
        if path.exists():
            require(path.read_bytes()==content, f"Unrecognized local data in {path}. Move it before retrying.")
        else:
            path.write_bytes(content)
    print("Ready under build/ · 2,000 source rows and 600 reader rows")

def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write(path, seq):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for r in seq:
            print(json.dumps(r),file=f)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate():
    require((ROOT/"index.html").read_bytes()==(ROOT/"docs/index.html").read_bytes(),
            "Offline and Pages copies differ")
    if not __debug__:
        raise RuntimeError("Use regular Python without -O")
    for line in (ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ",1)
        require(digest(ROOT/name)==h, f"Checksum mismatch in {name}")
    unpack()
    records=read(BIG)
    ids = [r["id"] for r in records]
    require(len(set(ids))==2000,"Question IDs repeat")
    test=records[:400]
    eligible={r["id"] for r in test if r["total_tokens"]<=6000}
    source={r["id"]:r for r in test}
    paired=set((ROOT/"data/paired_ids.txt").read_text(encoding="utf-8").splitlines())
    require(len(eligible)==382 and len(paired)==362 and paired<=eligible,"Question coverage")
    rows=read_records(sorted((R/"raw").glob("*.jsonl")))
    weight=digest(WEIGHTS)
    clean={}
    for key,v in rows.items():
        i,m,f=key
        require(i in eligible and v["gold"]==source[i]["answer"] and v["ctx_tokens"]>0, str(key))
        if f=="0.8":
            keep=v["selected_ids"]
            size=sum(len(c["sentences"]) for c in source[i]["chunks"])
            require(v["weights_sha256"]==weight and v["source_index"]==ids.index(i)
                    and keep==sorted(set(keep)) and 0<=min(keep)<=max(keep)<size
                    and 0<v["selected_tokens"]<=v["budget_tokens"]==int(.8*source[i]["total_tokens"]),str(key))
        clean[key]={k:v[k] for k in ("id","method","frac","pred","gold","f1","em","ctx_tokens","model")}
    require(len(clean)==5228==sum(len(read(p)) for p in (R/"raw").glob("*.jsonl")),"Unexpected raw count")
    require(clean==read_records([R/MERGED]),"Merged rows differ from parts")
    subset={k:v for k,v in clean.items() if k[0] in paired}
    require(len(subset)==5068 and subset==read_records([R/PAIRED]),"Paired rows differ")
    for m,f in EXPECTED:
        require({k[0] for k in rows if k[1:]==(m,f)}==(eligible if m in METHODS[1:] else paired),str((m,f)))
    filtered={i for i in paired if subset[i,"oracle","1.0"]["f1"]>=.5}
    require(len(filtered)==305,"Oracle filter")
    write(TMP/MERGED,clean.values())
    write(TMP/PAIRED,subset.values())
    print("PASS · 5,228 scored predictions · 5,068 paired rows · 362 primary and 305 filtered questions")

def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(v,w) for v,w in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10)
    return a==b

def analyze(path,dest,compare):
    from analyze_results import evaluate
    from answer_plots import answer_figures
    summaries=evaluate(path,dest)
    require(set(summaries)=={"all","answerable"},"Incomplete report")
    for tag,s in summaries.items():
        answer_figures(s,dest)
        if compare:
            saved=json.loads((GOLD/f"summary_{tag}.json").read_text(encoding="utf-8"))
            require(same(saved,s),f"Mismatch in {tag} statistics")
            print(f"PASS · {tag} · metrics and 10,000-resample intervals")
    print("Report",dest)

def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",nargs="?",default="verify",choices=["verify","unpack","replay","site","refit","generate","report"])
    p.add_argument("--job", choices=["baseline","1","2","3","4","all"],default="all")
    p.add_argument("--run",default="fresh",help="Generation/report run name under build/")
    p.add_argument("--weights",type=Path,default=WEIGHTS)
    a=p.parse_args()
    if a.task=="unpack":
        unpack()
    elif a.task in ("replay","verify","site"):
        validate()
        if a.task=="replay":
            analyze(TMP/MERGED,TMP/"analysis_merged",True)
            from selector_report import reproduce
            reproduce(ROOT,TMP)
        if a.task!="verify":
            subprocess.run([sys.executable,str(ROOT/"src/build_site.py")],check=True,cwd=ROOT)
    elif a.task=="refit":
        unpack()
        subprocess.run([sys.executable,str(ROOT/"src/model_card.py"),"--cached-only","--data",str(BIG),"--out",str(TMP/"refit")],check=True)
    else:
        require(a.run and a.run.replace("-","").replace("_","").isalnum(),"Use a simple run name")
        folder=TMP/"runs"/a.run
        if a.task=="generate":
            from run_qwen import run as generate
            unpack()
            folder.mkdir(parents=True,exist_ok=True)
            weights=a.weights.resolve()
            meta=folder/"run.json"
            config={"weights":digest(weights),"data":digest(SMALL),"mask":digest(ROOT/"data/paired_ids.txt"),
                    "code":[digest(ROOT/"src"/f) for f in ("gen_dataset.py","run_qwen.py")]}
            if meta.exists():
                require(json.loads(meta.read_text(encoding="utf-8"))==config,"Choose a fresh --run name for changed inputs")
            else:
                require(not any(folder.glob("*.jsonl")), "Missing run metadata")
                meta.write_text(json.dumps(config,indent=2))
            for job in (["baseline","1","2","3","4"] if a.job=="all" else [a.job]):
                generate(SMALL,folder,1 if job=="baseline" else int(job),"baseline" if job=="baseline" else "part",weights)
        else:
            merged=from_parts(folder,folder/MERGED)
            new=read_records([merged])
            ref=read_records([R/MERGED])
            require(new.keys()==ref.keys(),"The fresh run has missing or unexpected IDs. Resume unfinished jobs.")
            changed=[k for k in ref if ref[k]["pred"]!=new[k]["pred"]]
            write(folder/"changed.jsonl",({"id":i,"method":m,"frac":f,"old":ref[i,m,f]["pred"],"new":new[i,m,f]["pred"]} for i,m,f in changed))
            paired=set((ROOT/"data/paired_ids.txt").read_text(encoding="utf-8").splitlines())
            write(folder/PAIRED,(v for k,v in new.items() if k[0] in paired))
            print("Answers with changed text",len(changed))
            analyze(merged,folder/"analysis_merged",False)

if __name__=="__main__":
    run()

