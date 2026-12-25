"""Reassemble the self-contained website from the archived run."""
from pathlib import Path
import json,base64,gzip,csv,statistics,io
root=Path(__file__).resolve().parents[1]
results=root/"results"
web=root/"web"
load=lambda p:list(map(json.loads,(results/(p+'.jsonl')).read_bytes().splitlines()))
key=lambda r:(r['id'],r['method'],int(float(r['frac'])*100))
idx=lambda l:{key(x):x for x in l}
P=load('results_paired_362q')
M=idx(load('results_v4f_merged'))
T=idx(load('raw/v4f_80'))
assert len(T)==1126 and all(all(r[k2]==v for k2,v in M[k].items()) for k,r in T.items())
A=idx(P)
ids={r['id'] for r in P}
assert len(P)==len(A)==5068 and len(ids)==362 and all(M[k]==v for k,v in A.items())
methods=['learned:mlp:mmr0.6','cs:combo:0.6:mmr0.6','relevance_only','full','oracle']
names=['MLP + MMR','Hand-tuned + MMR','Paragraph relevance','Full context','Gold paragraphs']
B=[20,40,60,80]
K=[(m,b) for b in B for m in methods[:3]]+[('full',100),('oracle',100)]
compact=lambda d:json.dumps(d,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c')
enc=lambda x:base64.b64encode(x).decode()
rows=[];sources={}
for n,q in enumerate(map(json.loads,(root/'build/hotpot_v4.jsonl').open(encoding='utf-8'))):
 i=q['id']
 if i not in ids: continue
 assert n<400
 answers=[]
 for m,b in K:
  r=A[i,m,b]
  assert r['gold']==q['answer'] and r['model']=='Qwen/Qwen2.5-7B-Instruct'
  answers.append([r['pred'],r['f1'],r['em'],r['ctx_tokens']])
 traces=[T[i,m,80] for m in methods[:3]]
 assert all(t['source_index']==n for t in traces)
 g=[];src=[];ix=0
 for c in q['chunks']:
  lines=[]
  for s in c['sentences']:
   gold=c['kind']=='gold' and s['gid'] is not None
   bits=sum(1<<j for j,t in enumerate(traces) if ix in t['selected_ids'])
   lines.append([s['text'].strip(),bits+(8 if gold else 0)])
   if gold:g.append([c['title'],s['text'].strip(),bits])
   ix+=1
  src.append([c['title'],c['kind'],lines])
 assert all(0<=min(t['selected_ids'])<=max(t['selected_ids'])<ix and len(t['selected_ids'])==len(set(t['selected_ids'])) for t in traces)
 sources[n]=enc(gzip.compress(compact(src).encode(),compresslevel=7,mtime=0))
 rows.append(dict(n=n,id=i,q=q['question'].strip(),a=q['answer'],r=answers,g=g))
ci=[];pair=[]
for sub in ['all','answerable']:
 data=[d for d in rows if sub=='all' or d['r'][13][1]>=.5]
 assert len(data)==(362 if sub=='all' else 305)
 def csvrows(f):return list(csv.DictReader(io.StringIO((results/'analysis_merged'/(f+'_'+sub+'.csv')).read_bytes().decode('utf-8-sig'))))
 bounds=[]
 for j,(m,b) in enumerate(K):
  r=next(v for v in csvrows('results') if v['Method']==names[methods.index(m)] and v['Target']==('Oracle' if m=='oracle' else str(b)+'%'))
  for x,label in enumerate(['F1','EM','Mean tokens'],1):
   assert abs(statistics.mean(d['r'][j][x] for d in data)-float(r[label]))<1e-8
  bounds.append([float(r['CI low']),float(r['CI high'])])
 ci.append(bounds)
 pairs={}
 for v in csvrows('paired_differences'):
  a,b=v['Comparison'].replace('full context','full').split(' vs ')
  def index(m):return K.index((m,100 if m=='full' else int(v['Target'][:-1])))
  l,h=index(a),index(b)
  assert abs(statistics.mean(d['r'][l][1]-d['r'][h][1] for d in data)-float(v['Delta F1']))<1e-8
  pairs[f'{l}-{h}']=[float(v['CI low']),float(v['CI high'])]
 pair.append(pairs)
print(len(rows),len(sources),len(compact(sources)), len(compact(rows)),len(pair[0]),'verified')
bundle=('const data='+compact(rows)+',cis='+compact(ci)+',pairs='+compact(pair)+',sources='+compact(sources)+';')


from chart_data import chart_data
bundle+='const study='+compact(chart_data(root))+';'
page=(web/"layout.html").read_text(encoding="utf-8")
for w in ['400','700']: page=page.replace('FONT'+w,base64.b64encode((web/(w+".woff")).read_bytes()).decode())
page=page.replace("</style>",(web/"analysis.css").read_text(encoding="utf-8")+"</style>")
page=page.replace("DATAFILE",bundle).replace("APPCODE",(web/'analysis.js').read_text(encoding='utf-8')+'\n'+(web/'ui.js').read_text(encoding="utf-8"))
page=page.replace('</head>','<!--\n'+(web/'OFL.txt').read_text(encoding="utf-8").replace('--','- -')+'\n-->\n</head>')
target=root/"build/index.html"
target.write_bytes(page.encode("utf-8"))
print("Website rebuilt at",target)
