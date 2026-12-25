const MK=['mlp','rf','lr','rel'],MN=['MLP','Random forest','Logistic regression','Relevance only'],MC=['#00896c','#7865d8','#cd722d','#587286'],spl=['train','val','test'],splNames=['Training','Validation','Test'],measures={f1:'Sentence F1',pr_auc:'Average precision',roc_auc:'ROC AUC',accuracy:'Accuracy',balanced_accuracy:'Balanced accuracy',precision:'Precision',recall:'Recall'};
let section=0,model=0,split=2,cut=null,curve=0,feature=0,setting=study.grid.findIndex(v=>v.method==='cs:combo:0.6:mmr0.6'),keep=95,which=0,point=0,trainmode=0;
const modelData=(i,s=split)=>study.results[MK[i]][spl[s]],cohortName=()=>sub?'305 filtered questions':'362 paired questions';
const group=(labels,state,k,handler='analysisView()')=>`<div class="seg mini">${labels.map((t,i)=>`<button aria-pressed="${k===i}" onclick="${state}=${i};${handler}">${t}</button>`).join('')}</div>`;
function chooseModel(i){model=i;cut=null;if(i!==3)feature=i;else if(curve===2)curve=0;analysisView()}
function analysisView(){
 $('heading').textContent='Analysis';
 let sec=['Sentence models','Merged results'];
 $('budgets').innerHTML='';
 let top=document.querySelector('.studyToggle');
 if(!top){top=document.createElement('div');top.className='seg studyToggle';document.querySelector('.head').append(top)}
 top.hidden=false;top.innerHTML=sec.map((n,i)=>`<button aria-pressed="${section===i}" onclick="section=${i};analysisView()">${n}</button>`).join('');
 $('meta').innerHTML=`<span class="row">${ico('data',15)}HotpotQA</span><i class="sep"></i><span class="row">${ico('set',15)}${section?cohortName():['600','100','400'][split]+' questions · '+fmt(modelData(model).n)+' sentences'}</span>`;
 $('actions').innerHTML=(section?select('sample','Question set',[[0,'All paired · 362'],[1,'Oracle F1 ≥ 0.5 · 305']],sub,'sub=+this.value;calculate();analysisView()'):select('split','Evaluation split',splNames.map((x,i)=>[i,x+' split']),split,'split=+this.value;cut=null;analysisView()'))+`<button id="download" class="action" onclick="exportStudy()" aria-label="Export CSV" title="Export recorded metrics">${ico('download')}<span>Export CSV</span></button>`;
 $('footer').innerHTML=`<span>CT707 &nbsp;·&nbsp; ${section?'Qwen2.5-7B-Instruct · Paired predictions':'Sentence classification · Recorded metrics'}</span><span>${section?'10,000 paired bootstrap samples':'Training 600 &nbsp; · &nbsp; Validation 100 &nbsp; · &nbsp; Test 400'}</span>`;
 if(section)mergedStudy();else modelStudy();
}
function modelStudy(){
 const m=modelData(model);
 $('body').innerHTML=`<div class="modelstrip">${MK.map((k,i)=>`<button class="card modeltile" aria-pressed="${i===model}" onclick="chooseModel(${i})" style="--mc:${MC[i]}"><span class="row">${dot(MC[i])}${MN[i]}</span><span class="num">${pct(modelData(i).f1)}<small>F1</small></span><span class="sm">${pct(modelData(i).pr_auc)}% AP</span><span class="miniBars" aria-hidden="true">${spl.map((s,j)=>`<i style="height:${pct(modelData(i,j).f1)}%;opacity:${j===split?1:.36}"></i>`).join('')}</span></button>`).join('')}</div>
 <div class="duo"><article class="card lab"><div class="labtitle"><h2>Model performance</h2>${group(['Precision–recall','ROC','Learning'],'curve',curve,'if(curve===2&&model===3)model=0;analysisView()')}</div>
 <div class="legend">${MN.map((n,i)=>i===3&&curve===2?'':`<button class="row legendbtn" onclick="chooseModel(${i})" aria-pressed="${i===model}">${dot(MC[i])}${n}</button>`).join('')}</div>
 <div id="modelplot" class="chartBox"></div><div id="chartCaption" class="sm"></div></article>
 <article class="card lab"><div class="between"><h2>Confusion matrix</h2><span class="numbadge">${splNames[split]}</span></div>
 <p class="sm">${MN[model]} · ${fmt(m.tp+m.fn)} evidence sentences</p>
 <div class="cmgrid" id="matrix"></div><div class="between"><label for="threshold" id="cutLabel" class="sm"></label>${split==2?`<button class="link" onclick="cut=null;updateCut()">Reset</button>`:''}</div>
 ${split===2?`<input type="range" min="0" max="1000" step="1" id="threshold" aria-label="Test decision threshold" oninput="cut=+this.value;updateCut()">`:''}
 <div class="statsmini" id="live"></div></article></div>
 <article class="card" style="margin-bottom:17px"><div class="pad between wrapline"><h2>Recorded scores · ${splNames[split]}</h2>${group(splNames,'split',split,'cut=null;analysisView()')}</div>
 <div class="scroll"><table class="squeeze"><thead><tr><th>Model</th>${['F1','Avg. precision','ROC AUC','Accuracy','Balanced acc.','Precision','Recall'].map(x=>'<th>'+x+'</th>').join('')}</tr></thead><tbody>
 ${MK.map((k,i)=>`<tr class="${model===i?'highlight':''}"><td><button onclick="chooseModel(${i})">${dot(MC[i])}${MN[i]}</button></td>${Object.keys(measures).map(key=>{let val=modelData(i)[key],best=val===Math.max(...MK.map((_,j)=>modelData(j)[key]));return `<td>${best?'<b class="up">':''}${pct(val)}${best?'</b>':''}</td>`}).join('')}</tr>`).join('')}
 </tbody></table></div></article>
 <div class="duo equal"><article class="card lab"><div class="between"><h2>Feature importance</h2>${select('feature','Feature importance classifier',MN.slice(0,3).map((m,i)=>[i,m]),feature,'feature=+this.value;features()')}</div><p class="sm">Drop in test average precision when a feature is shuffled · points</p><div id="featureBars"></div></article>
 <article class="card lab"><h2>Relevance and diversity</h2><p class="sm">Mean evidence recall · α by row, MMR λ by column</p><div class="heat" id="heat"></div><div id="gridDetail"></div></article></div>`;
 features();heat();updateCut()
}
function operating(){
 const v=modelData(model);
 if(split!==2||cut===null)return v;
 const [tp,fp]=study.cut[MK[model]][cut],fn=v.fn+v.tp-tp,tn=v.tn+v.fp-fp;
 return {tp,fp,tn,fn,precision:tp/(tp+fp||1),recall:tp/(tp+fn),f1:2*tp/(2*tp+fn+fp),threshold:cut/1000}
}
function updateCut(){
 const v=operating(),original=split!==2||cut===null;
 $('matrix').innerHTML=['tp','fp','fn','tn'].map((k,i)=>`<div class="tile ${['tp','err','err',''][i]}"><span>${['True positives','False positives','False negatives','True negatives'][i]}</span><b>${fmt(v[k])}</b></div>`).join('');
 $('cutLabel').textContent=(original?'Validation threshold':'Simulated threshold')+' · '+v.threshold.toFixed(original?5:3);
 if($('threshold'))$('threshold').value=Math.round(v.threshold*1000);
 $('live').innerHTML=['precision','recall','f1'].map((k,i)=>`<div><span class="sm">${['Precision','Recall','F1'][i]}</span><b>${pct(v[k])}${i==2?'':'%'}</b></div>`).join('');
 drawStudy()
}
function features(){
 let labels=['Relevance','Scaled relevance','Paragraph match','Novelty','Entities & numbers','TF-IDF density','Lexical diversity','Log length','First sentence'];
 let pairs=Object.values(study.importance[MK[feature]]).map((v,i)=>[v,labels[i]]).sort((a,b)=>b[0]-a[0]);
 $('featureBars').innerHTML=pairs.map(([v,n])=>`<div class="barrow"><span>${n}</span><div class="bartrack"><i style="width:${100*Math.abs(v)/pairs[0][0]}%;background:${MC[feature]}"></i></div><b>${pct(v)}</b></div>`).join('')
}
function heat(){
 let ix=[3,4,5,6,7],v=study.grid.map(x=>x.recall),lo=Math.min(...v),hi=Math.max(...v),html='<span>α / λ</span>'+ix.map(i=>`<span>0.${i}</span>`).join('');
 for(let a of ix){html+=`<span>0.${a}</span>`;for(let l of ix){
 let i=study.grid.findIndex(d=>d.method===`cs:combo:0.${a}:mmr0.${l}`),strength=(v[i]-lo)/(hi-lo);
 html+=`<button onclick="setting=${i};heat()" aria-pressed="${i===setting}" aria-label="Alpha 0.${a}, lambda 0.${l}, recall ${pct(v[i])} percent" style="background:hsl(166 51% ${94-strength*69}%);color:${strength>.66?'white':'#14362f'}">${pct(v[i])}</button>`}}
 $('heat').innerHTML=html;
 let t=study.grid[setting],s=t.method.split(':');
 $('gridDetail').innerHTML=`<div class="between sm"><b>α ${s[2]} &nbsp;·&nbsp; λ ${s[3].slice(3)}</b>${t.method==='cs:combo:0.6:mmr0.6'?'<span class="numbadge">Evaluated setting</span>':setting==0?'<span class="numbadge">Highest recall</span>':'<button class="link" onclick="setting=study.grid.findIndex(d=>d.method===&quot;cs:combo:0.6:mmr0.6&quot;);heat()">Evaluated setting</button>'}</div><div class="statsmini">${['Recall','Noise share','Repetition'].map((x,i)=>`<div><span class="sm">${x}</span><b>${pct([t.recall,t.junk,t.repeat][i])}%</b></div>`).join('')}</div><p class="sm" style="margin-top:10px">Grid budgets · 40%, 20% and 10%</p>`;
}


function mergedStudy(){
 const avg=study.averages[sub],keys=['learned:mlp:mmr0.6','cs:combo:0.6:mmr0.6','relevance_only'];
 $('body').innerHTML=`<div class="benchstrip">${keys.map((k,i)=>`<article class="card modeltile"><span class="row">${dot(C[i])}${N[i]}</span><span class="num">${pct(avg[k].mean)} <small>Mean F1</small></span><span class="sm">95% CI &nbsp;${pct(avg[k].lo)} – ${pct(avg[k].hi)}</span></article>`).join('')}</div>
 <div class="duo"><article class="card lab"><div class="between"><h2>Quality versus context size</h2><span class="numbadge" id="ptTitle"></span></div><div class="legend">${[0,1,2,3].map(label).join('')}</div>
 <div class="chartBox" id="modelplot"></div><div class="between sm" id="ptInfo"></div></article>
 <article class="card lab"><div class="between"><h2>Gain over relevance</h2>${group(['MLP','Hand-tuned'],'which',which,'showGains()')}</div><p class="sm">Paired F1 difference · 95% intervals</p><div id="gains"></div><div id="gaininfo"></div></article>
 </div><article class="card lab"><div class="between"><h2>Minimum context needed</h2><span class="numbadge" id="retained"></span></div><label class="sm" for="retention">Target share of full-context F1</label><input id="retention" type="range" min="85" max="100" step="0.5" value="${keep}" oninput="keep=+this.value;needed()"><div id="minimum"></div></article>
 <p class="sm" style="margin:14px 0">Mean F1 averages the four compressed budgets equally. The 100% point is the shared full-context reference.</p>`;
 needed();showGains()
}
function needed(){
 const target=means[12][1]*keep/100;
 $('retained').textContent=keep+'% · '+pct(target)+' F1';
 $('minimum').innerHTML=[0,1,2].map(m=>{
 const j=B.findIndex((_,j)=>means[id(j,m)][1]>=target),v=means[id(j,m)];
 return `<div class="compactline"><div class="between">${label(m)}<span><b>${B[j]}%</b> &nbsp; · &nbsp; ${fmt(v[3])} tokens &nbsp; · &nbsp; ${pct(v[1])} F1</span></div><div class="bartrack" style="margin-top:8px"><i style="width:${100*v[3]/means[12][3]}%;background:${C[m]}"></i></div></div>`
 }).join('')
}
function showGains(){
 const bounds=B.slice(0,4).map((_,j)=>pairs[sub][id(j,which)+'-'+id(j,2)]),gain=j=>means[id(j,which)][1]-means[id(j,2)][1];
 const lo=Math.min(-.01,...bounds.flat()),hi=Math.max(.01,...bounds.flat()),pos=z=>6+88*(z-lo)/(hi-lo);
 $('gains').innerHTML=bounds.map(([l,h],j)=>`<button class="gain ${j===point?'active':''}" onclick="point=${j};showGains()" aria-pressed="${j===point}" title="95% CI ${signed(l)} to ${signed(h)}"><span>${B[j]}%</span><span class="gainaxis"><em style="left:${pos(0)}%"></em><i style="left:${pos(l)}%;width:${pos(h)-pos(l)}%;background:${C[which]}66"></i><u style="background:${C[which]};left:${pos(gain(j))}%"></u></span><b>${signed(gain(j))}</b></button>`).join('');
 $('gaininfo').innerHTML=`<div class="insight"><b>${B[point]}% budget · ${signed(gain(point))} F1 pts</b><br>95% CI &nbsp; ${bounds[point].map(signed).join(' to ')}</div><button class="link row slidecap" onclick="b=point;base=2;go(1)">View saved answers ${ico('arrow')}</button>`;
 drawStudy()
}
function drawStudy(){
 const el=$('modelplot');if(!el)return;
 const w=el.clientWidth,h=el.clientHeight,l=39,r=w-17,t=14,f=h-34;
 let lines=[],xt=[],yt=[],xname,yname,active=-1,marker=null;
 if(section){
 const vv=means.slice(0,13).map(a=>100*a[1]),min=Math.floor(Math.min(...vv)-.3),max=Math.ceil(Math.max(...vv)+.4);
 xname='Mean context tokens';yname='Answer F1';
 xt=[0,1000,2000,3000,4000];yt=Array.from({length:5},(_,i)=>min+(max-min)*i/4);
 lines=[0,1,2].map(m=>B.map((_,j)=>[means[id(j,m)][3],means[id(j,m)][1]*100]));
 $('ptTitle').textContent=B[point]+'% budget';
 $('ptInfo').innerHTML=lines.map((line,i)=>`<span class="row">${dot(C[i])}${fmt(line[point][0])} tokens · <b>${line[point][1].toFixed(1)} F1</b></span>`).join('')
 }else if(curve===2){
 xt=[0,150,300,450,600];xname='Training questions';yname='Test AP (%)';active=model;
 lines=MK.slice(0,3).map(k=>study.curve[k].map(q=>[q.questions,100*q.test_ap]));
 const lo=Math.floor(Math.min(...lines.flat().map(p=>p[1]))/5)*5,hi=Math.ceil(Math.max(...lines.flat().map(p=>p[1]))/5)*5;
 yt=Array.from({length:(hi-lo)/5+1},(_,i)=>lo+i*5);
 $('chartCaption').textContent='Test average precision at 60, 150, 300, 450 and 600 training questions.'
 }else{
 xt=yt=[0,20,40,60,80,100];xname=curve?'False positive rate (%)':'Recall (%)';yname=curve?'True positive rate (%)':'Precision (%)';active=model;
 const coord=(v,tp,fp)=>curve?[100*fp/(v.tn+v.fp),100*tp/(v.tp+v.fn)]:[100*tp/(v.tp+v.fn),tp+fp?100*tp/(tp+fp):100];
 lines=MK.map((k,i)=>study.lines[k].map(([tp,fp])=>coord(modelData(i,2),tp,fp)));
 const v=operating();if(split===2)marker=coord(v,v.tp,v.fp);
 $('chartCaption').textContent='Test curves · '+MN[model]+' · '+(curve?'ROC AUC '+modelData(model,2).roc_auc.toFixed(3):'Average precision '+modelData(model,2).pr_auc.toFixed(3))+(split===2?' · '+(cut===null?'Recorded threshold':'Simulated threshold'):'')
 }
 const X=v=>l+(r-l)*(v-xt[0])/(xt.at(-1)-xt[0]),Y=v=>f-(f-t)*(v-yt[0])/(yt.at(-1)-yt[0]),col=section?C:MC;
 let svg=`<svg role="img" aria-label="${yname} versus ${xname}" viewBox="0 0 ${w} ${h}">`;
 yt.forEach(a=>{svg+=`<path d="M${l} ${Y(a)}H${r}" stroke="#dde6e8" stroke-dasharray="4 4"/><text text-anchor="end" x="${l-7}" y="${Y(a)+4}">${+a.toFixed(1)}</text>`});
 xt.forEach(a=>svg+=`<text text-anchor="middle" x="${X(a)}" y="${f+16}">${a>=1000?(a/1000)+'k':a}</text>`);
 svg+=`<text x="${(l+r)/2}" text-anchor="middle" y="${h-2}">${xname}</text><text x="${l}" y="1">${yname}</text>`;
 if(section)svg+=`<rect x="${X(lines[0][point][0])-14}" y="${t}" height="${f-t}" width="28" rx="6" fill="#00896c10"/>`;
 if(!section&&curve===1)svg+=`<path d="M${l} ${f}L${r} ${t}" stroke="#c9d3d5" stroke-dasharray="4 4"/>`;
 for(const i of lines.map((_,i)=>i).reverse().sort((i,j)=>Number(i===active)-Number(j===active))){
 const line=lines[i],strong=active<0||i===active;
 svg+=`<polyline stroke="${col[i]}" opacity="${strong?1:.58}" stroke-width="${strong?2.6:1.6}" points="${line.map(([x,y])=>X(x).toFixed(2)+','+Y(y).toFixed(2)).join(' ')}" stroke-linejoin="round" fill="none"/>`;
 if(section||curve===2)line.forEach(([x,y],j)=>{
 let action=section?(j===4?'b=4;go(0)':`point=${j};showGains()`):`chooseModel(${i})`;
 svg+=`<circle class="marker" onclick="${action}" cx="${X(x)}" cy="${Y(y)}" r="${section&&point===j?6:4.3}" fill="${section&&j===4?C[3]:col[i]}" stroke="white" stroke-width="1.5"><title>${section?(j===4?N[3]:N[i]+' · '+B[j]+'%'):MN[i]} · ${fmt(x)} ${section?'tokens':'questions'} · ${y.toFixed(2)} ${section?'F1':'AP'}</title></circle>`})
 }
 if(marker)svg+=`<circle cx="${X(marker[0])}" cy="${Y(marker[1])}" r="12" fill="${MC[model]}" opacity=".18"/><circle cx="${X(marker[0])}" cy="${Y(marker[1])}" r="6" fill="${MC[model]}" stroke="white" stroke-width="2"/>`;
 el.innerHTML=svg+'</svg>'
}
function exportStudy(){
 if(section){const old=page;page=0;try{downloadCSV()}finally{page=old}return}
 const keys=Object.keys(modelData(0)),rows=[['Model','Split',...keys],...MK.flatMap((k,i)=>spl.map((s,j)=>[MN[i],s,...keys.map(key=>modelData(i,j)[key])]))];
 const a=document.createElement('a');a.download='CT707_selector_metrics.csv';a.href=URL.createObjectURL(new Blob([rows.map(row=>row.join(',')).join('\r\n')],{type:'text/csv'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}

