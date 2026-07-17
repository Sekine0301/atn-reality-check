# -*- coding: utf-8 -*-
# UNIFIED upstream figure: 4 rows (A / T1 / T2 / N) x 4 cols (L0..L3 confounding gradient). Reads atn4_upstream_values.json.
import json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
OD='./output/pvs_fw_research/paper1_figs'
J=json.load(open(OD+'/atn4_upstream_values.json',encoding='utf-8'))
LEVELS=J['levels']; OUT=J['outcomes']; MARK=J['markers']; D=J['data']
gc={'adv':'#6941c6','ref':'#1f6feb','flu':'#1a7f37'}
band=0.10
SUB={'A':'amyloid','T1':'early tau','T2':'tangles','N':'atrophy (neg r)'}
COLLAB={'L0':'L0  Unadjusted\n(no covariate)','L1':'L1  + demographics\n(age/sex/APOE4)',
        'L2':'L2  + baseline A, N\n(current-figure level)','L3':'L3  + baseline tau\n(full ATN)'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.linewidth':0.9})
nrow,ncol=len(OUT),len(LEVELS)
fig,axes=plt.subplots(nrow,ncol,figsize=(17.0,21.5),sharex=True,sharey=True)
fig.subplots_adjust(left=0.155,right=0.985,top=0.905,bottom=0.068,wspace=0.08,hspace=0.20)
n=len(MARK); ys=list(range(n,0,-1))
for ri,o in enumerate(OUT):
    for ci,lv in enumerate(LEVELS):
        ax=axes[ri][ci]
        ax.axvspan(-band,band,color='#f3f3f6',zorder=0); ax.axvline(0,color='#444',lw=1.0,zorder=1)
        for y,m in zip(ys,MARK):
            d=D['%s|%s|%s'%(o['id'],lv['id'],m['col'])]
            e,lo,hi,nn=d['e'],d['lo'],d['hi'],d['n']
            if e is None:
                ax.text(0,y,'low-N (N=%d)'%(nn or 0),va='center',ha='center',fontsize=7,color='#c00',style='italic'); continue
            c=gc[m['grp']]; ci_excl=(lo>0 or hi<0)                 # 3-state: solid=meaningful, faded=sig-but-negligible, open=n.s.
            face = c if (ci_excl and abs(e)>=band) else (to_rgba(c,0.30) if ci_excl else 'white')
            ax.errorbar(e,y,xerr=[[max(e-lo,0)],[max(hi-e,0)]],fmt='o',color=c,ecolor=c,elinewidth=1.6,capsize=3.0,
                        ms=10 if m['grp']=='flu' else 8,mfc=face,mew=1.7,zorder=3)
            ax.text(0.985,y,'%d'%nn,va='center',ha='right',fontsize=7.0,color='#bbb',transform=ax.get_yaxis_transform())
        ax.set_xlim(-0.52,0.50); ax.set_xticks([-0.4,-0.2,0,0.2,0.4]); ax.set_ylim(0.4,n+0.8)
        for s in ['top','right','left']: ax.spines[s].set_visible(False)
        if ri==0: ax.set_title(COLLAB[lv['id']],fontsize=10.4,fontweight='bold',pad=8)
        if ri==nrow-1: ax.set_xlabel('partial r  →  future slope',fontsize=9.2)
axes[0][0].set_yticks(ys); axes[0][0].set_yticklabels([m['label'] for m in MARK],fontsize=10.6)
for t,m in zip(axes[0][0].get_yticklabels(),MARK): t.set_color(gc[m['grp']]); t.set_fontweight('bold' if m['grp']=='flu' else 'normal')
for ri,o in enumerate(OUT):
    axes[ri][0].text(-0.66,n/2+0.3,o['id'],rotation=90,va='center',ha='center',fontsize=17,fontweight='bold',
                     color='#25324f',transform=axes[ri][0].get_yaxis_transform())
    axes[ri][0].text(-0.50,n/2+0.3,SUB[o['id']],rotation=90,va='center',ha='center',fontsize=9,color='#888',
                     transform=axes[ri][0].get_yaxis_transform())
fig.suptitle(u'Is each marker upstream of A, T1, T2, or N?  —  full 10-marker set, ATN cascade under a 4-step confounding gradient',
             fontsize=14.5,fontweight='bold',x=0.06,ha='left',y=0.984)
fig.text(0.06,0.966,u'Rows = A (amyloid), T1 (plasma p-tau217, early tau), T2 (tau-PET tangles), N (hippocampal volume).  Columns = confounders removed step by step (none → full ATN + baseline tau).  CSF-BOLD fast/slow = separate TRs.',
         ha='left',fontsize=9.4,color='#555')
fig.text(0.06,0.953,u'Solid = meaningful (95%CI excludes 0 AND |r|>=0.10);  faded = significant but negligible (CI excludes 0 yet |r|<0.10);  open = n.s. (CI crosses 0).  Sign: A/T1/T2 +r = more accumulation, N -r = more atrophy.  ADNI.',
         ha='left',fontsize=9.4,color='#555')
leg=[Line2D([0],[0],marker='o',color='none',mfc='#555',mec='#555',ms=9,label='meaningful (CI≠0 & |r|≥0.10)'),
     Line2D([0],[0],marker='o',color='none',mfc=to_rgba('#555',0.30),mec='#555',mew=1.5,ms=9,label='significant but |r|<0.10'),
     Line2D([0],[0],marker='o',color='none',mfc='white',mec='#555',mew=1.5,ms=9,label='n.s. (CI crosses 0)'),
     Patch(fc='#f3f3f6',label='Null zone |r|<0.10'),
     Patch(fc='#6941c6',label='Advanced neurofluid/glymphatic MRI'),Patch(fc='#1f6feb',label='Reference (WMH, vascular)'),
     Patch(fc='#1a7f37',label='Accessible plasma (GFAP)')]
fig.legend(handles=leg,loc='lower center',ncol=4,fontsize=9.2,frameon=False,bbox_to_anchor=(0.5,0.012))
p=OD+'/F_atn4_upstream.png'; plt.savefig(p,dpi=200,facecolor='white'); print('saved',p)
