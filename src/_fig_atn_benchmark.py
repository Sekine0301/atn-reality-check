# -*- coding: utf-8 -*-
# 【内部ベンチマーク図】「効果量が弱い=下手な測定では?」への反証。
# 同一ADNI pipelineで ATN本体(海馬/皮質/A/T)は d=1.5-2.3 の巨大効果を回収 → pipelineは健全。
# 同pipelineで advanced markerが弱いのは「計測失敗でなくmarkerの性質」。
# 全て実計算(この解析ラン)。AD vs CN |Cohen d|。
import csv, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
LT='./output/pvs_fw_research/stats/frozen_v1.2/pvs_fw_clinical_linked_v1.2_FINAL.csv'
R=[x for x in csv.DictReader(open(LT,encoding='utf-8-sig')) if (x.get('cohort') or '')=='ADNI']
def raw(x,c):
    v=(x.get(c,'') or '').strip()
    try: return float(v)
    except: return np.nan
def f(x,c):
    if c=='chp_qc':
        cp=raw(x,'chp_ml'); iv=raw(x,'ss_icv'); return cp/iv*1000 if (cp==cp and 0<cp<=8 and iv==iv and iv>0) else np.nan
    if c=='wmh_log':
        w=raw(x,'wmh_ml'); return np.log(w+1) if w==w else np.nan
    return raw(x,c)
def cohen(col):
    A=np.array([f(x,col) for x in R if (x.get('dx') or '')=='AD']); B=np.array([f(x,col) for x in R if (x.get('dx') or '')=='CN'])
    A=A[~np.isnan(A)];B=B[~np.isnan(B)]
    if len(A)<20 or len(B)<20: return None
    sp=np.sqrt(((len(A)-1)*A.var(ddof=1)+(len(B)-1)*B.var(ddof=1))/(len(A)+len(B)-2))
    return abs((A.mean()-B.mean())/sp),len(A),len(B)
ROWS=[('Tau PET  (T)','tau_meta_suvr','atn'),('Amyloid PET  (A)','abeta_centiloid','atn'),
      ('Hippocampus  (N)','ss_hippo_icvnorm','atn'),('Cortex  (N)','ss_cortex_icvnorm','atn'),
      ('WMH','wmh_log','adv'),('Choroid plexus','chp_qc','adv'),('DTI-ALPS','alps_mean','adv'),('PVS (count)','pvs_bg_count','adv')]
D={}
print('marker            |d|   nAD/nCN')
for lab,col,g in ROWS:
    r=cohen(col); D[lab]=(r,g)
    if r: print('  %-16s %.2f  %d/%d'%(lab,r[0],r[1],r[2]))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.linewidth':0.9})
fig,ax=plt.subplots(figsize=(12.8,7.2))
labs=[r[0] for r in ROWS]; ys=np.arange(len(labs))[::-1]
ATN='#1f6feb'; ADV='#6941c6'
for y,(lab,col,g) in zip(ys,ROWS):
    r=D[lab][0];
    if not r: continue
    c=ATN if g=='atn' else ADV
    ax.barh(y,r[0],color=c,alpha=0.9,height=0.66)
    ax.text(r[0]+0.03,y,'%.2f'%r[0],va='center',ha='left',fontsize=12,color=c,fontweight='bold')
    ax.text(r[0]+0.30,y,'(AD %d / CN %d)'%(r[1],r[2]),va='center',ha='left',fontsize=8.2,color='#adb2ba')
# 効果量の目安線
for xv,tl in [(0.2,'small'),(0.5,'medium'),(0.8,'large')]:
    ax.axvline(xv,color='#c8ccd2',ls=':',lw=1.0,zorder=0); ax.text(xv,len(labs)-0.35,tl,fontsize=8,color='#9aa0ab',ha='center')
ax.axhline(3.5,color='#333',lw=1.1,ls='-')  # ATN | advanced 境界
ax.text(2.55,5.5,'CLASSICAL ATN\n(same pipeline)',fontsize=11,color=ATN,fontweight='bold',ha='left',va='center')
ax.text(2.55,1.5,'EMERGING\nmarkers',fontsize=11,color=ADV,fontweight='bold',ha='left',va='center')
ax.set_yticks(ys); ax.set_yticklabels(labs,fontsize=13)
for t,(lab,col,g) in zip(ax.get_yticklabels(),ROWS): t.set_color(ATN if g=='atn' else ADV); t.set_fontweight('bold')
ax.set_xlim(0,3.05); ax.set_ylim(-0.6,len(labs)-0.1); ax.tick_params(axis='y',length=0)
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.set_xlabel(u'|Cohen d|,  AD vs CN  (larger = stronger group separation)',fontsize=11)
fig.suptitle(u'The pipeline is not the problem: it recovers d = 1.5–2.3 for ATN, yet the emerging markers are weak',fontsize=13.6,fontweight='bold',y=0.975)
fig.text(0.5,0.93,u'All eight |Cohen d| are computed in the SAME ADNI pipeline. Classical ATN shows the expected very large AD-vs-CN effects, so the measurement is sound —',ha='center',fontsize=9.2,color='#555')
fig.text(0.5,0.90,u'the emerging markers are weak within that same sound pipeline, so their weakness is a property of the markers, not measurement failure.',ha='center',fontsize=9.2,color='#555')
leg=[Patch(fc=ATN,label='Classical ATN (reference standard)'),Patch(fc=ADV,label='Emerging non-ATN markers')]
fig.legend(handles=leg,loc='lower center',ncol=2,fontsize=10.5,frameon=False,bbox_to_anchor=(0.5,0.005))
plt.tight_layout(rect=[0,0.06,1,0.915])
import os; od='./output/pvs_fw_research/paper1_figs'; os.makedirs(od,exist_ok=True)
p=od+'/F_atn_benchmark.png'; plt.savefig(p,dpi=200,facecolor='white'); print('saved',p)
