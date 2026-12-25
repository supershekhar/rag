"""Restore the original answer plots and tables for both paired cohorts."""
from pathlib import Path
import csv, json, shutil
from make_figures import LABELS, COLORS
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from gen_dataset import METHODS, FRACS

def write_csv(path, header, records):
    with open(path,'w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(header)
        w.writerows(records)

def answer_figures(s, dest):
    tag=s['tag']
    title=('All paired questions' if tag=='all' else 'Oracle F1 ≥ 0.5')+f"    /    n = {s['n']}"
    full,oracle=s['full'],s['oracle']
    fr=s['fracs']
    assert tuple(fr)==FRACS
    targets=[100]+[round(float(f)*100) for f in fr]
    def series(m):
        return [full]+[s['S'][m+'|'+f] for f in fr]
    def save(fig,name):
        fig.savefig(dest/(name+'_'+tag+'.png'),dpi=180,facecolor='white',bbox_inches='tight')
        plt.close(fig)
    def style(ax):
        ax.grid(axis='y',alpha=.23)
        ax.spines[['top','right']].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.1))
    for ax,metric,caption in zip(axes,('f1','em'),('Answer F1 with 95% intervals','Exact match')):
        for m,label,colour,mk in zip(METHODS,LABELS,COLORS,['s','^','o']):
            vals=series(m)
            ax.plot(targets,[v[metric] for v in vals],marker=mk,color=colour,label=label,lw=2.2)
            if metric=='f1':
                ax.fill_between(targets,[v['lo'] for v in vals],[v['hi'] for v in vals],color=colour,alpha=.10)
        ax.scatter([100],[full[metric]],marker='D',color='#213746',label='Full context',zorder=5,s=48)
        ax.axhline(oracle[metric],color='#777777',linestyle='--',label='Oracle')
        ax.set_xticks(targets,[str(t)+'%' for t in targets])
        ax.set_xlim(106,14)
        ax.set_title(caption,loc='left',fontsize=12,weight='bold')
        ax.set_xlabel('Target context budget')
        style(ax)
    fig.suptitle(title,fontsize=14,weight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,fontsize=9,frameon=False)
    fig.tight_layout(rect=[0,.09,1,.96])
    save(fig,'f1_em_vs_budget')
    fig,ax=plt.subplots(figsize=(8.4,5))
    for m,label,colour,mk in zip(METHODS,LABELS,COLORS,['s','^','o']):
        vals=series(m)
        ax.plot([v['tok'] for v in vals],[v['f1'] for v in vals],marker=mk,color=colour,label=label,lw=2)
    ax.scatter([oracle['tok']],[oracle['f1']],marker='*',color='#64748b',label='Oracle',s=105)
    ax.scatter([full['tok']],[full['f1']],marker='D',color='#213746',label='Full context',zorder=5,s=48)
    ax.set_xlabel('Mean rendered context tokens')
    ax.set_ylabel('Mean answer F1')
    ax.set_title(title,loc='left',weight='bold')
    style(ax)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,fontsize=9,frameon=False)
    fig.tight_layout()
    save(fig,'f1_vs_tokens')
    def line(label,target,v):
        return [label,target,v['f1'],v['lo'],v['hi'],v['em'],v['tok'],v['tok']/full['tok']]
    rows=[line('Full context','100%',full)]
    for f in fr:
        for label,m in zip(LABELS,METHODS):
            rows.append(line(label,f"{float(f):.0%}",s['S'][m+'|'+f]))
    rows.append(line('Gold paragraphs','Oracle',oracle))
    write_csv(dest/f'results_{tag}.csv',['Method','Target','F1','CI low','CI high','EM','Mean tokens','Share of full tokens'],rows)
    write_csv(dest/f'paired_differences_{tag}.csv',['Comparison','Target','Delta F1','CI low','CI high'],
        [[k.rsplit('|',1)[0],f"{float(k.rsplit('|',1)[1]):.0%}",*v] for k,v in s['D'].items()])

