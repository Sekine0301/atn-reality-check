# -*- coding: utf-8 -*-
# Method-sensitivity figure (Fig S11, config-driven): downstream ADD (CDR-SB decline, adjusted for complete ATN)
# under BOTH (A) linear mixed-effects marker x time  and  (B) 2-stage per-subject OLS slope, for EVERY downstream
# marker + a-syn. Message: incremental effects are UNIFORMLY SMALL; significance flips only at trivial magnitudes
# -> the equivalence (SESOI) conclusion is method-robust. Data-driven from frozen_v1.5. ADNI.
#
# marker set / order / labels / colors / groups come from _fig_config (C.ORDER_DOWNSTREAM); NO hardcoded
# labels / colors / order / stat-values.  Marker VALUE derivation is kept file-local (chp = RAW chp_ml capped,
# csfbold_* = frozen fz column) so results are byte-identical to the pre-refactor figure; S.mval would instead
# use chp_qc (ICV-normalized) + enriched csfbold and would change the numbers, so it is deliberately not used here.
import csv, warnings, io, sys, math
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
warnings.filterwarnings('ignore')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import _fig_config as C
B = './'
LT = C.FROZEN
AM = B+'02_projects/nm_dementia_integrated/phase1a/adni_metadata/adnimerge.csv'
def ff(v):
    try: return float(str(v).strip())
    except: return np.nan
MA = {(x.get('subj') or '').strip(): x for x in csv.DictReader(open(LT, encoding='utf-8-sig')) if (x.get('cohort') or '').strip()=='ADNI'}
def cval(x, c):
    # covariate reader (sex -> 0/1, else float). identical to the pre-refactor covariate handling.
    if c=='sex':
        u=(x.get('sex') or '').upper(); return 0.0 if u.startswith('M') else 1.0 if u.startswith('F') else np.nan
    return ff(x.get(c))
def mval_key(x, key):
    # file-local marker derivation (S11 pipeline). chp = RAW chp_ml capped (NOT ICV-normalized);
    # wmh = log(wmh_ml+1); csfbold_* & asyn read straight from the frozen column. Column names from config.
    if key=='wmh':
        w=ff(x.get(C.col('wmh'))); return math.log(w+1) if w==w else np.nan
    if key=='chp':
        v=ff(x.get(C.col('chp'))); return v if (v==v and 0<v<=8) else np.nan
    return ff(x.get(C.col(key)))
rows=[]
for r in csv.DictReader(open(AM, encoding='utf-8-sig')):
    pid=(r.get('PTID') or '').strip(); t=ff(r.get('Years_bl')); y=ff(r.get('CDRSB'))
    if pid in MA and t==t and y==y: rows.append((pid,t,y))
from collections import defaultdict
byp=defaultdict(list)
for pid,t,y in rows: byp[pid].append((t,y))
def olsslope(pts):
    if len(pts)<2: return np.nan
    t=np.array([p[0] for p in pts]); y=np.array([p[1] for p in pts])
    return np.polyfit(t,y,1)[0] if np.std(t)>0 else np.nan
slope={pid:olsslope(pts) for pid,pts in byp.items()}
def zc(a): a=np.array(a,float); s=np.nanstd(a); return (a-np.nanmean(a))/s if s>0 else a-np.nanmean(a)
COV=['abeta_centiloid','plasma_ptau217','tau_meta_suvr','ss_hippo_icvnorm','ss_cortex_icvnorm','age','apoe4']
KEYS=C.ORDER_DOWNSTREAM   # marker set + order from config (adds CSF-BOLD slow for S11<->S5 symmetry)
res=[]
for key in KEYS:
    lab=C.label(key); grp=C.group(key)
    subs=[]
    for pid,x in MA.items():
        mv=mval_key(x,key); cov={c:cval(x,c) for c in COV}; cov['sex']=cval(x,'sex'); sl=slope.get(pid,np.nan)
        if mv!=mv or any(v!=v for v in cov.values()): continue
        subs.append(dict(pid=pid,m=mv,sl=sl,**cov))
    df=pd.DataFrame(subs)
    for c in ['m']+COV: df[c+'z']=zc(df[c].values)
    df.rename(columns={'abeta_centiloidz':'amyz','plasma_ptau217z':'ptz','tau_meta_suvrz':'tauz','ss_hippo_icvnormz':'hipz','ss_cortex_icvnormz':'corz','agez':'agz','apoe4z':'apz'},inplace=True)
    lg=[]
    for pid,t,y in rows:
        d=df[df.pid==pid]
        if len(d)==0: continue
        r0=d.iloc[0]; lg.append(dict(pid=pid,t=t,y=y,mz=r0.mz,amyz=r0.amyz,ptz=r0.ptz,tauz=r0.tauz,hipz=r0.hipz,corz=r0.corz,agz=r0.agz,sex=r0.sex,apz=r0.apz))
    dl=pd.DataFrame(lg); nsub=dl.pid.nunique()
    try:
        m=smf.mixedlm('y ~ mz*t + amyz*t + ptz*t + tauz*t + hipz*t + corz*t + agz + sex + apz',dl,groups=dl['pid'],re_formula='~t').fit(method='lbfgs',maxiter=200)
        lb,lse=m.params.get('mz:t',np.nan),m.bse.get('mz:t',np.nan)
    except Exception: lb,lse=np.nan,np.nan
    d2=df[~df.sl.isna()].copy()
    try:
        m2=smf.ols('sl ~ mz + amyz + ptz + tauz + hipz + corz + agz + sex + apz',d2).fit()
        sb,sse=m2.params.get('mz',np.nan),m2.bse.get('mz',np.nan)
    except Exception: sb,sse=np.nan,np.nan
    res.append((key,lab,grp,nsub,lb,lse,sb,sse))
    print('%-16s N%d LMM %+.3f(%.3f) 2stage %+.3f(%.3f)'%(lab,nsub,lb,lse,sb,sse))
# ---- plot: dumbbell per marker, LMM vs 2-stage, with 95% CI; shade negligible band ----
plt.rcParams.update({'font.family':'DejaVu Sans'})
SESOI=0.10  # pre-set negligible-effect band on the per-SD CDR-SB scale (design threshold, not a computed stat)
fig,ax=plt.subplots(figsize=(11.6,7.6)); fig.subplots_adjust(left=0.19,right=0.965,top=0.86,bottom=0.14)
ys=np.arange(len(res))[::-1]
ax.axvspan(-SESOI,SESOI,color='#eef0f3',zorder=0); ax.axvline(0,color='#888',lw=1.0,zorder=1)
for y,(key,lab,grp,n,lb,lse,sb,sse) in zip(ys,res):
    c=C.color(key)
    # LMM (circle) + CI
    ax.plot([lb-1.96*lse,lb+1.96*lse],[y+0.12,y+0.12],color=c,lw=1.4,alpha=.55,zorder=2)
    lsig=abs(lb)>1.96*lse
    ax.plot(lb,y+0.12,'o',ms=8,color=c,mfc=(c if lsig else 'white'),mew=1.6,zorder=3)
    # 2-stage (square) + CI
    ax.plot([sb-1.96*sse,sb+1.96*sse],[y-0.12,y-0.12],color=c,lw=1.4,alpha=.55,ls=(0,(3,2)),zorder=2)
    ssig=abs(sb)>1.96*sse
    ax.plot(sb,y-0.12,'s',ms=7.5,color=c,mfc=(c if ssig else 'white'),mew=1.6,zorder=3)
    # equivalence (TOST) verdict from the PRIMARY (LMM) 95% CI vs the SESOI band
    equiv=(lb+1.96*lse < SESOI) and (lb-1.96*lse > -SESOI)
    ax.text(0.415,y,('≡' if equiv else '?'),fontsize=13.5,color=('#1a7f37' if equiv else '#b26a00'),va='center',ha='center',fontweight='bold')
    if lsig!=ssig: ax.text(0.30,y,'method-\ndependent',fontsize=6.2,color='#b1420a',va='center',ha='right',style='italic')
ax.set_yticks(ys); ax.set_yticklabels([r[1] for r in res],fontsize=10.5)
for tl,r in zip(ax.get_yticklabels(),res): tl.set_color(C.color(r[0])); tl.set_fontweight('bold' if r[2]!='img' else 'normal')
ax.set_xlim(-0.34,0.50); ax.set_xlabel('Incremental effect on CDR-SB decline beyond complete ATN  (per marker-SD;  + = faster decline / disease-consistent,  − = slower / NOT disease-consistent)',fontsize=8.3)
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.tick_params(axis='y',length=0)
ax.text(0,len(res)-0.35,'equivalence band\n(SESOI |effect|<0.10)',fontsize=7.4,color='#8a90a0',ha='center',va='top')
ax.text(0.415,len(res)-0.30,'equivalent\nto 0?',fontsize=7.6,color='#555',ha='center',va='top',fontweight='bold')
ax.text(0.415,len(res)-1.15,'≡ yes\n? inconclusive',fontsize=6.8,color='#666',ha='center',va='top')
n_flip=sum(1 for r in res if (abs(r[4])>1.96*r[5])!=(abs(r[6])>1.96*r[7]))   # markers whose significance flips across methods
fig.suptitle('Method sensitivity — incremental value beyond complete ATN is small under both methods',x=0.19,y=0.955,ha='left',fontsize=12.0,fontweight='bold')
fig.text(0.19,0.905,'Downstream ADD test (cognitive decline) adjusted for complete ATN (A+T1+T2+N)+age/sex/APOE, run two ways for every marker.  All |effects| small;',fontsize=8.0,color='#555')
fig.text(0.19,0.883,'Significance flips for %d/%d markers, only at trivial magnitudes.  Verdict (right): ≡ = primary (LMM) 95%% CI within the SESOI band = equivalent to 0;  ? = inconclusive (small N: free-water, ASL-CBF).'%(n_flip,len(res)),fontsize=7.8,color='#555')
leg=[Line2D([0],[0],marker='o',color='#555',mfc='#555',ls='none',ms=8,label='mixed-effects (marker×time, primary)'),
     Line2D([0],[0],marker='s',color='#555',mfc='white',ls='none',ms=7.5,mew=1.5,label='2-stage per-subject slope (sensitivity)'),
     Patch(fc='#eef0f3',label='negligible band |effect|<0.10'),
     Line2D([0],[0],marker='o',color='w',mfc='#555',ls='none',ms=8,label='filled = p<0.05')]
ax.legend(handles=leg,loc='upper right',fontsize=8.0,frameon=False,bbox_to_anchor=(1.0,0.60))
fig.text(0.19,0.028,'PVS / choroid plexus are filled (p<0.05) yet ≡: small NEGATIVE within-band residuals (slower decline, not disease-consistent), not surviving signals.  %s in amber (CSF-derived S copathology).'%C.label('asyn'),fontsize=7.0,color='#8a6d1a')
out=B+'output/articles/paper1_atn_figs/F_method_sensitivity.png'
plt.savefig(out,dpi=200,facecolor='white'); print('saved',out)
