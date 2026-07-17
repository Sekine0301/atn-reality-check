# -*- coding: utf-8 -*-
# UNIFIED upstream: A / T1 / T2 / N outcomes x 4-step confounding gradient (L0 none -> L3 full ATN incl baseline tau).
# A=abeta_centiloid_slope, T1=plasma_ptau217_slope(built here), T2=tau_meta_suvr_slope, N=ss_hippo_ml_slope(neg=atrophy).
# Estimand = partial-r(baseline marker, future slope | controls), participant bootstrap 95%CI. ADNI. No hardcode -> JSON.
import csv, json, datetime
import numpy as np
BASE='./'
LT=BASE+'output/pvs_fw_research/stats/frozen_v1.2/pvs_fw_clinical_linked_v1.2_FINAL.csv'
UP=BASE+'output/pvs_fw_research/UPENN_PLASMA_FUJIREBIO_QUANTERIX_12Jul2026.csv'
rng=np.random.RandomState(42)
R=[x for x in csv.DictReader(open(LT,encoding='utf-8-sig')) if (x.get('cohort') or '').strip()=='ADNI']
# CSF-BOLD slow-TR lives only in frozen v1.3 -> join by subj (fast/slow are different TRs: never pooled)
LT13=BASE+'output/pvs_fw_research/stats/frozen_v1.3/pvs_fw_clinical_linked_v1.3_FINAL.csv'
slowd={(r.get('subj') or '').strip():(r.get('csfbold_slow_coupling_fz') or '') for r in csv.DictReader(open(LT13,encoding='utf-8-sig'))}
for r in R: r['csfbold_slow_coupling_fz']=slowd.get((r.get('subj') or '').strip(),'')
def pdate(s):
    s=(s or '').strip()
    for f in ('%Y-%m-%d','%m/%d/%Y','%Y/%m/%d','%d/%m/%Y'):
        try: return datetime.datetime.strptime(s,f).date().toordinal()
        except: pass
    return None
def ols(pts):
    if len(pts)<2: return None
    mn=min(o for o,_ in pts); xs=[(o-mn)/365.25 for o,_ in pts]; ys=[v for _,v in pts]
    n=len(xs); sx=sum(xs); sy=sum(ys); sxx=sum(x*x for x in xs); sxy=sum(xs[i]*ys[i] for i in range(n)); d=n*sxx-sx*sx
    return None if abs(d)<1e-9 else (n*sxy-sx*sy)/d
from collections import defaultdict
pt=defaultdict(list)
for x in csv.DictReader(open(UP,encoding='utf-8-sig')):
    pid=(x.get('PTID') or '').strip(); o=pdate(x.get('EXAMDATE','')); v=(x.get('pT217_F') or '').strip()
    if pid and o and v:
        try: pt[pid].append((o,float(v)))
        except: pass
ptau217_slope={pid:ols(sorted(p)) for pid,p in pt.items()}
for r in R:
    sl=ptau217_slope.get((r.get('subj') or '').strip()); r['plasma_ptau217_slope']='' if sl is None else '%.6f'%sl
def f(x,c):
    if c=='wmh_log':
        try: return np.log(float((x.get('wmh_ml') or '').strip())+1)
        except: return np.nan
    if c=='sex':
        u=(x.get('sex') or '').upper(); return 0.0 if u.startswith('M') else 1.0 if u.startswith('F') else np.nan
    if c=='chp_ml':                              # choroid plexus: QC drop implausible volumes (0,8] cm^3
        try: v=float((x.get('chp_ml') or '').strip())
        except: return np.nan
        return v if 0<v<=8 else np.nan
    v=(x.get(c,'') or '').strip()
    try: return float(v)
    except: return np.nan
def resid(y,X):
    Xn=np.column_stack([np.ones(len(y))]+X) if X else np.ones((len(y),1)); b,_,_,_=np.linalg.lstsq(Xn,y,rcond=None); return y-Xn@b
def pr_boot(a,b,ctrl,rows,nb=1000):
    A=np.array([f(x,a) for x in rows]);B=np.array([f(x,b) for x in rows]);C=[np.array([f(x,cc) for x in rows]) for cc in ctrl]
    m=~np.isnan(A)&~np.isnan(B)
    for c in C: m&=~np.isnan(c)
    A,B=A[m],B[m];C=[c[m] for c in C]; n=len(A)
    if n<30: return None,None,None,n
    def pc(idx):
        aa=resid(A[idx],[c[idx] for c in C]); bb=resid(B[idx],[c[idx] for c in C]); sa,sb=aa.std(),bb.std()
        return np.nan if sa<1e-9 or sb<1e-9 else np.corrcoef(aa,bb)[0,1]
    est=pc(np.arange(n)); bs=[pc(rng.choice(n,n,replace=True)) for _ in range(nb)]; bs=[b for b in bs if b==b]
    return est,np.percentile(bs,2.5),np.percentile(bs,97.5),n
LEVELS=[('L0','none',[]),
        ('L1','+demographics',['age','sex','apoe4']),
        ('L2','+baseline A,N',['age','sex','apoe4','abeta_centiloid','ss_hippo_icvnorm','ss_cortex_icvnorm']),
        ('L3','+baseline tau (full ATN)',['age','sex','apoe4','abeta_centiloid','ss_hippo_icvnorm','ss_cortex_icvnorm','plasma_ptau217','tau_meta_suvr'])]
OUT=[('A','abeta_centiloid_slope','amyloid PET Centiloid slope  (A)'),
     ('T1','plasma_ptau217_slope','plasma p-tau217 slope  (early tau, T1)'),
     ('T2','tau_meta_suvr_slope','tau-PET meta-SUVR slope  (tangles, T2)'),
     ('N','ss_hippo_ml_slope','hippocampal volume slope  (N; neg=atrophy)')]
MARK=[('DTI-ALPS','alps_mean','adv'),('PVS burden','pvs_bg_count','adv'),('Choroid plexus','chp_ml','adv'),
      ('CSF-BOLD (fast)','csfbold_fast_coupling_fz','adv'),('CSF-BOLD (slow)','csfbold_slow_coupling_fz','adv'),
      ('Free water','fw_wm_mean','adv'),('WMH','wmh_log','ref'),('ASL-CBF','asl_cbf_global','ref'),
      ('plasma GFAP','plasma_gfap','flu'),('plasma NfL','nfl_q','flu')]
J={'levels':[{'id':l[0],'label':l[1],'controls':l[2]} for l in LEVELS],
   'outcomes':[{'id':o[0],'col':o[1],'label':o[2]} for o in OUT],
   'markers':[{'label':m[0],'col':m[1],'grp':m[2]} for m in MARK],'data':{}}
for oid,ocol,olab in OUT:
    print('\n===== %s : %s ====='%(oid,olab))
    for lid,llab,ctrl in LEVELS:
        line='  %s %-24s'%(lid,llab)
        vals=[]
        for mlab,mcol,g in MARK:
            e,lo,hi,nn=pr_boot(mcol,ocol,ctrl,R)
            J['data']['%s|%s|%s'%(oid,lid,mcol)]={'e':e,'lo':lo,'hi':hi,'n':nn}
            vals.append('%s=%s(N%d)'%(mlab.split()[0][:4],('%+.2f'%e if e is not None else 'NA'),nn or 0))
        print(line,' '.join(vals))
op=BASE+'output/pvs_fw_research/paper1_figs/atn4_upstream_values.json'
json.dump(J,open(op,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('\nsaved JSON ->',op)
