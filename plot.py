"""Optional regeneration of Figure 1. Requires Matplotlib."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
rows=list(csv.DictReader(open('derived/topics.csv',encoding='utf8')))
rows.sort(key=lambda r:float(r['narrowing']))
fig,ax=plt.subplots(figsize=(6.45,3.46))
plt.rcParams['font.family']='Liberation Sans'
fig.subplots_adjust(left=.236,right=.965,top=.891,bottom=.159)
ax.set_axisbelow(True)
ax.set_xlim(0,.277);ax.set_ylim(-.65,15.65)
ax.set_yticks(range(16),[r['topic'] for r in rows],fontsize=9.05,fontname='Liberation Sans')
ax.tick_params(axis='both',length=0,pad=4)
ax.set_xticks([0,.05,.10,.15,.20,.25],['0','0.05','0.10','0.15','0.20','0.25'],fontsize=9.2,fontname='Liberation Sans')
ax.grid(axis='x',color='#d0d0d0',linewidth=.55)
for sp in ax.spines.values():sp.set_visible(False)
for j,r in enumerate(rows):
    x=float(r['change_specific_loss']);y=float(r['change_vague_loss'])
    ax.plot([x,y],[j,j],'-',color='#676767',lw=1.2)
    ax.plot(x,j,'o',color='#111111',markersize=4.5)
    ax.plot(y,j,'s',markerfacecolor='white',markeredgewidth=.96,markeredgecolor='#111111',markersize=4.25)
ax.set_xlabel('Increase in mean loss after subtraction (nats per token)',fontname='Liberation Sans',fontsize=9.4,labelpad=5)
fig.legend([Line2D([],[],ls='none',marker='o',color='black',ms=4.5),Line2D([],[],ls='none',marker='s',color='black',markerfacecolor='white',ms=4.25)],['Specific ending','Vague ending'],loc='upper center',bbox_to_anchor=(.56,1.016),ncol=2,prop={'size':9.4,'family':'Liberation Sans'},frameon=False,handletextpad=.1,columnspacing=1.5)
fig.savefig('derived/figure1.png',dpi=400,facecolor='white')
