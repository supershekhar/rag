
const $=id=>document.getElementById(id),esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;'),fmt=x=>Math.round(x).toLocaleString('en-US'),pct=x=>(x*100).toFixed(1),signed=x=>(x>=0?'+':'−')+pct(Math.abs(x)),B=[20,40,60,80,100],N=['MLP + MMR','Hand-tuned + MMR','Paragraph relevance','Full context','Gold paragraphs'],C=['#00896c','#7865d8','#d47b30','#50677b','#97a6b0'],O=['Improved','Unchanged','Declined'],OC=['#099574','#cbd6dc','#dc7966'],KEY='ct707-explorer-bookmarks-v1';
const paths={
overview:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
q:'M4 3h16v14H9l-5 4zM8 8h8m-8 4h5',
save:'M6 3h12v18l-6-4-6 4z',download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
down:'m6 9 6 6 6-6',right:'m9 6 6 6-6 6',left:'m15 6-6 6 6 6',arrow:'M4 12h16m-6-6 6 6-6 6',
data:'M4 6c0-5 16-5 16 0S4 11 4 6v12c0 5 16 5 16 0V6M4 12c0 5 16 5 16 0',
model:'m12 2 9 5v10l-9 5-9-5V7l9-5ZM3 7l9 5 9-5m-9 5v10',
set:'M5 4h15v12H5zM2 8v12h14M9 8h7m-7 4h4',
f1:'M2 13h5l3-9 4 16 3-10 2 3h3',target:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0ZM12 12h.01',
tokens:'m12 3 10 5-10 5L2 8ZM2 12l10 5 10-5M2 16l10 5 10-5',
search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0ZM15 15l6 6',check:'M4 12l5 5L20 6',
lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3m-4 4v3',file:'M5 2h9l5 5v15H5zM14 2v5h5M9 12h6m-6 4h6'};
const ico=(k,s=16,f=false)=>`<svg aria-hidden="true" width="${s}" height="${s}" viewBox="0 0 24 24" stroke="currentColor" fill="${f?'currentColor':'none'}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="${paths[k]}"/></svg>`;
const dot=c=>`<i class="dot" style="--c:${c}"></i>`,label=i=>`<span class="row">${dot(C[i])}${N[i]}</span>`;
function select(id,title,items,cur,fn,plain=false){return `<label class="select ${plain?'plain':''}"><select id="${id}" aria-label="${title}" onchange="${fn}">${items.map(([v,t])=>`<option value="${v}" ${cur==v?'selected':''}>${t}</option>`).join('')}</select>${ico('down',14)}</label>`}
let sub=0,b=0,page=0,metric=1,base=2,ref=0,current=72,term='',filter=-1,rows=data,shown=[],saved=new Set(),means,traceMode=0,matrix=false;
try{saved=new Set(JSON.parse(localStorage.getItem(KEY)||'[]'))}catch{}
const id=(j,m=0)=>j==4?12:j*3+m,main=()=>id(b),other=()=>b==4?id(ref):id(b,base),out=d=>1-Math.sign(d.r[main()][1]-d.r[other()][1]),vers=()=>b===4?'Full context vs MLP + MMR at '+B[ref]+'%':'MLP + MMR vs '+N[base],tabnames=['Overview','Questions','Saved','Analysis'];
function calculate(){rows=sub?data.filter(d=>d.r[13][1]>=.5):data;means=rows[0].r.map((_,j)=>[0,...[1,2,3].map(k=>rows.reduce((t,d)=>t+d.r[j][k],0)/rows.length)])}
function nav(){$('nav').innerHTML=[0,1,3,2].map(j=>`<button ${page==j?'aria-current="page"':''} onclick="go(${j})">${ico(['overview','q','save','f1'][j])}${tabnames[j]}${j==2&&saved.size?`<span class="counter">${saved.size}</span>`:''}</button>`).join('')}
function go(p,f=-1){page=p;term='';filter=f;matrix=false;render();window.scrollTo(0,0)}
function changeBudget(j){if(b===j)return;if(j===4||b===4)filter=-1;b=j;render();$('budgets').children[j].focus({preventScroll:true})}
function render(){
 nav();if(document.querySelector('.studyToggle'))document.querySelector('.studyToggle').hidden=true;document.querySelector('.budget').hidden=page===3;
 if(page===3){analysisView();return}
 $('actions').innerHTML=select('sample','Question set',[[0,'All paired · 362'],[1,'Oracle F1 ≥ 0.5 · 305']],sub,'sub=+this.value;calculate();render()')+`<button id="download" class="action" onclick="downloadCSV()" aria-label="Export CSV" title="${page?'Export matching predictions':'Export performance across all budgets'}">${ico('download')}<span>Export CSV</span></button>`;
 $('heading').textContent=['Context performance','Question explorer','Saved questions'][page];
 $('meta').innerHTML=[['data','HotpotQA'],['model','Qwen2.5-7B-Instruct'],['set',rows.length+(sub?' filtered':' paired')+' questions']].map(([k,t])=>`<span class="row">${ico(k,15)}${t}</span>`).join('<i class="sep"></i>');
 $('budgets').innerHTML=B.map((v,j)=>`<button aria-pressed="${b==j}" onclick="changeBudget(${j})">${v}%</button>`).join('');
 $('footer').innerHTML=`<span>CT707 &nbsp;·&nbsp; HotpotQA v4 &nbsp;·&nbsp; ${sub?'Oracle answer F1 ≥ 0.5':'Complete paired set'}</span><span>${ico('file',14)} Recorded predictions &nbsp;·&nbsp; Qwen2.5-7B-Instruct</span>`;
 if(page)questions();else overview()
}
function wave(){
 return `<svg class="wave" viewBox="0 0 240 160" preserveAspectRatio="none" aria-hidden="true">${Array.from({length:32},(_,i)=>`<path d="M-12 ${106+i*2} C60 ${140-i*3.6} 85 ${170-i*4.4} 144 ${82+i*1.9} S232 ${8+i*2.1} 273 ${45+i*2.4}" stroke="#62efba" fill="none" stroke-width=".85" opacity="${.8-i*.014}"/>`).join('')}</svg>`
}
function ring(x){return `<svg class="visual" width="78" height="78" viewBox="0 0 80 80" aria-hidden="true"><g fill="none" stroke-width="7"><circle cx="40" cy="40" r="32" stroke="#e6efed"/><circle cx="40" cy="40" r="32" stroke="#109b7c" pathLength="100" stroke-dasharray="${100*x} 100" transform="rotate(-90 40 40)" stroke-linecap="round"/></g><path d="M30 40l7 7 14-15" stroke="#17866c" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>`}
function blocks(x){return `<svg class="visual" width="84" height="74" viewBox="0 0 84 74" aria-hidden="true">${Array.from({length:80},(_,i)=>`<rect x="${i%10*8.5}" y="${64-9*Math.floor(i/10)}" rx="1.6" width="6.1" height="6.5" fill="${i<Math.round(x*80)?'#159674':'#e2ebeb'}"/>`).join('')}</svg>`}
function overview(){
 const a=means[main()],t=a[3]/means[12][3],full=b===4,delta=a[1]-means[other()][1];
 $('body').innerHTML=`<div class="kpis">
 <article class="card kpi lead"><div class="label">${ico('f1',17)} Answer F1 · ${full?N[3]:N[0]}</div><div class="num">${pct(a[1])}</div><div class="sm"><b class="${delta>=0?'up':'down'}">${signed(delta)} pts</b> &nbsp;vs ${full?'MLP at '+B[ref]+'%':base===2?'paragraph relevance':'hand-tuned + MMR'}</div>${wave()}</article>
 <article class="card kpi"><div class="label">${ico('target',17)} Exact match</div><div class="num">${pct(a[2])}<small>%</small></div><div class="sm">${fmt(a[2]*rows.length)} of ${rows.length} answers matched</div>${ring(a[2])}</article>
 <article class="card kpi"><div class="label">${ico('tokens',17)} Mean context tokens</div><div class="num">${fmt(a[3])}</div><div class="sm">${full?'Full context · 100% budget':`<b class="up">${pct(1-t)}% fewer</b> than full context`}</div>${blocks(t)}</article>
 </div><div class="mainrow"><article class="card chart">
 <div class="between"><h2>Quality by context budget</h2><div class="seg mini" role="group" aria-label="Chart metric">${['F1','Exact match'].map((t,j)=>`<button aria-pressed="${metric==j+1}" onclick="metric=${j+1};overview()">${t}</button>`).join('')}</div></div>
 <div class="legend">${[0,1,2,3].map(label).join('')}</div><div class="plot" id="plot"></div></article>
 <article class="card outcomes" id="outcomes"></article></div>
 <article class="card"><div class="between pad"><h2>${full?'MLP + MMR across budgets':'Method comparison · '+B[b]+'%'}</h2><button class="link row" onclick="go(1)">Explore questions ${ico('arrow')}</button></div>
 <div class="scroll"><table><thead><tr><th>${full?'Context':'Method'}</th><th>Answer F1</th><th>95% CI · F1</th><th>Exact match</th><th>Mean tokens</th><th>Share of full</th></tr></thead><tbody>
 ${indices().map(([j,name,c])=>{let v=means[j],r=v[3]/means[12][3];return `<tr class="${j==main()?'highlight':''}"><td><span class="row">${dot(C[c])}${name}</span></td><td><b>${pct(v[1])}</b></td><td class="muted">${cis[sub][j].map(pct).join(' – ')}</td><td>${pct(v[2])}%</td><td>${fmt(v[3])}</td><td><span class="meter"><i style="width:${r*100}%;--c:${C[c]}"></i></span>${pct(r)}%</td></tr>`}).join('')}</tbody></table></div></article>`;
 draw();outcomes()
}
function indices(){return (b==4?[[12,N[3],3],...[3,2,1,0].map(j=>[id(j),N[0]+' · '+B[j]+'%',0])]:[...[0,1,2].map(m=>[id(b,m),N[m],m]),[12,N[3]+' · 100%',3]]).concat([[13,'Gold paragraphs · Oracle',4]])}
function compareSelect(){return b==4?select('comparison','Comparison budget',[0,1,2,3].map(j=>[j,'MLP + MMR · '+B[j]+'%']),ref,'ref=+this.value;render()',true):select('comparison','Comparison method',[[2,N[2]],[1,N[1]]],base,'base=+this.value;render()',true)}
function outcomes(){
 const counts=O.map((_,i)=>rows.filter(d=>out(d)==i).length),v=means[main()][1]-means[other()][1],bounds=pairs[sub][main()+'-'+other()]||pairs[sub][other()+'-'+main()].map(x=>-x).reverse();
 $('outcomes').innerHTML=`<h2>Paired F1 outcomes</h2><div class="row versus">${b===4?N[3]:N[0]} vs ${compareSelect()}</div>
 <div class="stack">${counts.map((n,i)=>n?`<button style="flex:${n};--c:${OC[i]}" aria-label="${O[i]} · ${n} questions" onclick="go(1,${i})"></button>`:'').join('')}</div>
 ${counts.map((n,i)=>`<button class="outline" onclick="go(1,${i})"><span class="row">${dot(OC[i])}${O[i]}</span><b>${n}</b><span class="muted">${pct(n/rows.length)}%</span>${ico('right',14)}</button>`).join('')}
 <div class="delta"><div><div class="between"><span>Mean F1 difference</span><b class="${v>=0?'up':'down'}">${signed(v)} pts</b></div><p class="sm">95% paired CI &nbsp; ${bounds.map(signed).join(' to ')} points</p></div></div>`
}


function draw(){if(page===3){drawStudy();return}
 const plot=$('plot');if(!plot)return;
 const w=plot.clientWidth,h=plot.clientHeight,L=34,R=w-25,T=18,F=h-33;
 const v=(j,m)=>means[id(j,m)][metric]*100,all=means.slice(0,13).map(a=>100*a[metric]),step=2,lo=Math.floor((Math.min(...all)-.45)/step)*step,hi=Math.ceil((Math.max(...all)+.45)/step)*step;
 const x=j=>L+(R-L)*j/4,y=v=>F-(F-T)*(v-lo)/(hi-lo),s=(R-L)/4;
 let svg=`<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="group" aria-label="${metric===1?'Answer F1':'Exact match percentage'} by context budget">`;
 for(let a=lo;a<=hi;a+=step)svg+=`<text x="${L-11}" y="${y(a)+4}" text-anchor="end">${a}${metric==2?'%':''}</text><path d="M${L} ${y(a)}H${R}" stroke="#e5eaed" stroke-dasharray="4 4"/>`;
 svg+=`<rect x="${x(b)-19}" y="${T-9}" width="38" height="${F-T+14}" rx="7" fill="#069175" opacity=".052"/><line x1="${x(b)}" x2="${x(b)}" y1="${T-9}" y2="${F+5}" stroke="#91c7bb" stroke-dasharray="3 4"/>`;
 for(let m of [2,1,0]){
  svg+=`<polyline points="${B.map((_,j)=>x(j)+','+y(v(j,m))).join(' ')}" stroke="${C[m]}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" fill="none"/>`;
  for(let j=0;j<4;j++)svg+=`<circle cx="${x(j)}" cy="${y(v(j,m))}" r="${j==b?5.6:4.2}" fill="${C[m]}" stroke="white" stroke-width="1.7"/>`;
 }
 svg+=`<circle cx="${x(4)}" cy="${y(v(4,0))}" r="5.6" fill="${C[3]}" stroke="white" stroke-width="1.7"/>`;
 B.forEach((val,j)=>{
  const methods=j===4?[3]:[0,1,2];
  const title=val+'% · '+methods.map(m=>N[m]+' '+v(j,m).toFixed(1)).join(', ');
  if(j===b)svg+=`<rect fill="#e0f3ed" x="${x(j)-22}" y="${F+11}" width="44" height="22" rx="6"/>`;
  svg+=`<text x="${x(j)}" y="${F+26}" text-anchor="middle" style="${j==b?'font-weight:700;fill:#006950':''}">${val}%</text><rect class="zone" tabindex="0" role="button" aria-label="${title}" x="${Math.max(0,x(j)-s/2)}" width="${Math.min(w,x(j)+s/2)-Math.max(0,x(j)-s/2)}" y="0" height="${h}" data-j="${j}"/>`
 });
 plot.innerHTML=svg+'</svg><div class="tip" hidden></div>';
 const tip=plot.querySelector('.tip');
 plot.querySelectorAll('.zone').forEach(zone=>{
  const j=+zone.dataset.j;
  function show(){tip.innerHTML=`<b>${B[j]}% context · ${metric===1?'F1':'Exact match'}</b>${(j===4?[3]:[0,1,2]).map(m=>`<div class="between">${label(m)}<b>${v(j,m).toFixed(1)}${metric==2?'%':''}</b></div>`).join('')}`;tip.hidden=false;tip.style.top='6px';tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,x(j)+(j<2?14:-tip.offsetWidth-14)))+'px'}
  zone.onmouseenter=zone.onfocus=show;zone.onmouseleave=zone.onblur=()=>tip.hidden=true;
  zone.onclick=()=>changeBudget(j);zone.onkeydown=e=>{if([' ','Enter'].includes(e.key)){e.preventDefault();changeBudget(j)}if(e.key==='Escape')tip.hidden=true}
 })
}
const empty=(title,body,button,fn,icon='search')=>`<div class="empty">${ico(icon,28)}<h2>${title}</h2><p>${body}</p><button class="action" onclick="${fn}">${button}</button></div>`;
function questions(){
 if(page===2&&!saved.size){$('body').innerHTML='<div class="card">'+empty('No saved questions','Bookmarked questions appear here.','Explore questions','go(1)','save')+'</div>';$('download').disabled=true;shown=[];return}
 $('body').innerHTML=`<div class="qgrid"><aside class="card rail"><div class="filters"><label class="lookup">${ico('search')}<input type="search" id="query" class="field" aria-label="Search questions, IDs and answers" placeholder="Search questions or answers" value="${esc(term)}" oninput="term=this.value;refreshList()"></label>${select('filter','F1 outcome',[[-1,'All outcomes'],...O.map((s,j)=>[j,s])],filter,'filter=+this.value;refreshList()')}<div class="sm" id="total"></div></div><div class="qitems" id="items"></div></aside>
 <section id="detail" class="detail"></section></div>`;
 refreshList()
}
function refreshList(){
 const words=term.toLowerCase().trim().split(/\s+/);
 shown=rows.filter(d=>(page!==2||saved.has(d.n))&&(filter<0||out(d)===filter)&&words.every(w=>('q'+d.n+' '+d.q+' '+d.a+' '+d.id+' '+d.r.map(r=>r[0]).join(' ')).toLowerCase().includes(w)));
 $('total').textContent=shown.length+' '+(shown.length===1?'question':'questions');$('download').disabled=!shown.length;
 if(!shown.some(d=>d.n===current)&&shown.length)current=shown[0].n;
 $('items').innerHTML=shown.map(d=>`<button id="q${d.n}" onclick="pick(${d.n})"><div class="between sm"><span class="row">Q${d.n}${saved.has(d.n)?ico('save',12,true):''}</span><span class="row">${dot(OC[out(d)])} ${O[out(d)]}</span></div><span class="short">${esc(d.q)}</span></button>`).join('');
 if(shown.length)pick(current);else{$('detail').innerHTML='<div class="card">'+empty('No matching questions','No results in the current set.','Clear filters','sub=0;calculate();go(page)')+'</div>'}
}
function move(n){let q=shown[shown.findIndex(d=>d.n===current)+n];if(q)pick(q.n)}
document.addEventListener('keydown',e=>{if(e.altKey||e.ctrlKey||e.metaKey||['INPUT','SELECT','TEXTAREA','SUMMARY'].includes(e.target.tagName))return;
if((page===1||page===2)&&shown.length&&['ArrowLeft','ArrowRight'].includes(e.key)&&!e.target.closest('.passages,.scroll')){e.preventDefault();move(e.key==='ArrowLeft'?-1:1)}
})
function bookmark(){
 if(saved.has(current))saved.delete(current);else saved.add(current);
 try{localStorage.setItem(KEY,JSON.stringify([...saved]))}catch{}
 nav();if(page==2&&!saved.size)questions();else refreshList()
}
function pick(n){
 current=n;let i=shown.findIndex(d=>d.n===n),d=shown[i],on=saved.has(n);
 const rail=$('items'),btn=$('q'+n);rail.querySelector('[aria-current]')?.removeAttribute('aria-current');btn.setAttribute('aria-current','true');
 reveal(rail,btn);
 $('detail').innerHTML=`<article class="card pad"><div class="between"><div class="row muted"><b>Q${d.n}</b><span class="badge ${['','neutral','bad'][out(d)]}">${O[out(d)]}</span></div>
 <div class="row"><button class="iconbutton ${on?'active':''}" aria-label="${on?'Remove bookmark':'Save question'}" title="${on?'Remove bookmark':'Save question'}" aria-pressed="${on}" onclick="bookmark()">${ico('save',17,on)}</button><span class="sm">${i+1} / ${shown.length}</span>
 <button class="iconbutton" aria-label="Previous question" onclick="move(-1)" ${i?'':'disabled'}>${ico('left')}</button><button class="iconbutton" aria-label="Next question" onclick="move(1)" ${i+1<shown.length?'':'disabled'}>${ico('right')}</button></div></div>
 <h2>${esc(d.q)}</h2><div class="reference"><span>Reference answer</span><b>${esc(d.a)}</b></div>
 <div class="sm" style="margin-top:12px">${vers()} &nbsp; · &nbsp; ${signed(d.r[main()][1]-d.r[other()][1])} F1 pts</div></article>
 <article class="card"><div class="between pad"><h2>Model answers</h2><div class="seg mini" role="group" aria-label="Answer view"><button aria-pressed="${!matrix}" onclick="matrix=false;pick(current)">${B[b]}% budget</button><button aria-pressed="${matrix}" onclick="matrix=true;pick(current)">All budgets</button></div></div>
 <div class="scroll">${matrix?matrixTable(d):responseTable(d)}</div></article>
 <article class="card pad"><div class="between"><h2>Reference evidence</h2><span class="sm">HotpotQA annotations</span></div>
 ${d.g.map(([title,s,bits])=>`<div class="evidence"><b>${esc(title)}</b>${esc(s)}${b===3?`<div class="row wrapline" style="margin-top:8px">${[0,1,2].map(m=>`<span class="badge ${(bits>>m)&1?'':'neutral'}">${N[m]} · ${(bits>>m)&1?'kept':'omitted'}</span>`).join('')}</div>`:''}</div>`).join('')||'<p>No annotated sentences.</p>'}
 <details class="trace" ontoggle="if(this.open)sourceView()"><summary>${b===3?'Selected passages · 80%':b===4?'Full input passages':'Original passages · Full context'}</summary><div id="trace"></div></details></article>`
}
function responseTable(d){
 return `<table class="responses"><thead><tr><th>Method</th><th class="answer">Prediction</th><th>F1</th><th>Tokens</th><th>Exact match</th></tr></thead><tbody>${indices().map(([j,name,c])=>{const [a,f,e,t]=d.r[j];return `<tr class="${main()===j?'highlight':''}"><td><span class="row">${dot(C[c])}${name}</span></td><td class="answer">${esc(a)||'—'}</td><td data-label="F1">${pct(f)}</td><td data-label="Tokens">${fmt(t)}</td><td><span class="badge ${e?'':'neutral'}">${e?'Exact':'Not exact'}</span></td></tr>`}).join('')}</tbody></table>`
}
function matrixTable(d){
 const cell=j=>`<td>${esc(d.r[j][0])||'—'}<small>${pct(d.r[j][1])} F1 · ${fmt(d.r[j][3])} tokens</small></td>`;
 return `<table class="matrix"><thead><tr><th>Budget</th>${[0,1,2].map(i=>`<th>${label(i)}</th>`).join('')}</tr></thead><tbody>${[0,1,2,3].map(j=>`<tr class="${j===b?'highlight':''}"><td>${B[j]}%</td>${[0,1,2].map(m=>cell(id(j,m))).join('')}</tr>`).join('')}<tr class="${b==4?'highlight':''}"><td>100%</td>${cell(12).replace('<td>','<td colspan="3">Full context · ')}</tr><tr><td>Oracle</td>${cell(13).replace('<td>','<td colspan="3">Gold paragraphs · ')}</tr></tbody></table>`
}


async function sourceView(){
 const container=$('trace'),n=current,mode=b===3?traceMode:3;if(!container)return;
 try{
 const bytes=Uint8Array.from(atob(sources[n]),c=>c.charCodeAt(0));
 const parts=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
 const selected=parts.map(([t,k,ss])=>[t,k,ss.filter(([,z])=>mode===3||((z>>mode)&1))]).filter(p=>p[2].length);
 const count=selected.reduce((a,p)=>a+p[2].length,0);
 container.innerHTML=`<div class="between wrapline">${b===3?select('method','Context selection',[0,1,2,3].map(i=>[i,N[i]]),mode,'traceMode=+this.value;sourceView()'):''}<span class="sm">${selected.length} passages · ${count} sentences</span><span class="sm refmark">Annotated evidence</span></div>
 <div class="passages" tabindex="0">${selected.map(([t,k,ss])=>`<h3>${esc(t)} <span class="badge neutral">${({gold:'Gold paragraph',echo:'Keyword echo',dup:'Duplicate',distractor:'Distractor'})[k]}</span></h3><p>${ss.map(([s,z])=>z&8?`<mark class="refmark">${esc(s)}</mark>`:esc(s)).join(' ')}</p>`).join('')}</div>`
 }catch{container.innerHTML='<p>Passage view requires a browser with gzip decompression support.</p>'}
}
function downloadCSV(){
 let r=[],name=page?'predictions':'performance',set=sub?'Oracle F1 >= 0.5':'Paired',keys=Array.from({length:14},(_,j)=>[j,j===13?'Oracle':j===12?'100%':B[Math.floor(j/3)]+'%',N[j>=12?j-9:j%3]]);
 if(!page){r.push(['Cohort','Questions','Target','Method','Mean F1 (0–100)','F1 CI low','F1 CI high','Exact match (%)','Mean context tokens','Share of full (%)']);
 for(let [j,target,m] of keys)r.push([set,rows.length,target,m,100*means[j][1],...cis[sub][j].map(x=>x*100),100*means[j][2],means[j][3],100*means[j][3]/means[12][3]])}
 else{
 r.push(['Cohort','Question number','HotpotQA ID','Question','Reference','Target','Method','Prediction','F1 (0–100)','Exact match (0 or 1)','Context tokens']);
 for(let d of shown)for(let [j,target,m] of keys){
 let [ans,f,e,t]=d.r[j];r.push([set,'Q'+d.n,d.id,d.q,d.a,target,m,ans,100*f,e,t])}}
 const quote=v=>'"'+(typeof v==='string'&&/^\s*[=+@-]/.test(v)?"'":'')+String(v).replaceAll('"','""')+'"';
 let csv='\ufeff'+r.map(row=>row.map(quote).join(',')).join('\r\n'),a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8;'}));a.download='CT707_'+name+'_'+(page?shown.length:rows.length)+'q.csv';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
calculate();render();window.addEventListener('resize',()=>{draw();if(page&&$('items')&&$('q'+current))reveal($('items'),$('q'+current))});window.addEventListener('beforeprint',draw);window.addEventListener('afterprint',draw);


function reveal(rail,btn){
 const a=btn.getBoundingClientRect(),r=rail.getBoundingClientRect();
 if(a.y<r.y)rail.scrollTop+=a.y-r.y;else if(a.bottom>r.bottom)rail.scrollTop+=a.bottom-r.bottom;
 if(a.x<r.x)rail.scrollLeft+=a.x-r.x;else if(a.right>r.right)rail.scrollLeft+=a.right-r.right;
}
