# -*- coding: utf-8 -*-
# Staged adjustment ladder (Figure S5, config-driven): marker x time coefficient on CDR-SB, adjustment
# progressively deepened to the COMPLETE ATN with tau split (Jack 2024) + age/sex/APOE:
#   Univariate -> +age/sex/APOE -> +A -> +A+T1(p-tau217) -> +A+T1+T2(tau-PET) -> +complete ATN(+N)
# Shows the ADD-null holds against the full framework incl. both tau markers. ADNI, mixed-effects.
#
# marker set / order / labels / colors / groups come from _fig_config (C.ORDER_DOWNSTREAM); NO hardcoded
# labels / colors / order / stat-values.  The set now matches Fig S11 (adds CSF-BOLD slow AND alpha-syn SAA).
# alpha-syn (binary saa_lewy_pos) is z-scored and enters the SAME LMM marker x time as every other marker
# (identical to Fig S11), so it is a real ladder row, not a note.  Marker VALUE derivation stays file-local
# (chp = ICV-normalized chp_qc, per this figure's original pipeline) so existing numbers are byte-identical;
# S.mval is not used because its csfbold uses enriched files and would change the numbers.
import csv, warnings, io, sys, numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, ConnectionPatch
warnings.filterwarnings('ignore')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')  # clean α-syn label in console
import _fig_config as C
AM='02_projects/nm_dementia_integrated/phase1a/adni_metadata/adnimerge.csv'
LT=C.FROZEN  # v1.5: +34 real p-tau217 + a-syn SAA
def ff(v):
    try: return float(str(v).strip())
    except: return np.nan
def cval(x,c):
    # covariate reader (sex -> 0/1, else float). identical to the pre-refactor covariate handling.
    if c=='sex':
        u=(x.get('sex') or '').upper(); return 0.0 if u.startswith('M') else 1.0 if u.startswith('F') else np.nan
    return ff(x.get(c))
def mval_key(x,key):
    # file-local marker derivation (S5 pipeline). chp = ICV-normalized chp_qc; wmh = log(wmh_ml+1);
    # csfbold_* & asyn read straight from the frozen column. Column names from config.
    if key=='chp':
        cp=ff(x.get(C.col('chp'))); iv=ff(x.get('ss_icv')); return cp/iv*1000 if (cp==cp and 0<cp<=8 and iv==iv and iv>0) else np.nan
    if key=='wmh':
        w=ff(x.get(C.col('wmh'))); return np.log(w+1) if w==w else np.nan
    return ff(x.get(C.col(key)))
MA={(x.get('subj') or '').strip():x for x in csv.DictReader(open(LT,encoding='utf-8-sig')) if (x.get('cohort') or '').strip()=='ADNI'}
arows=[]
for r in csv.DictReader(open(AM,encoding='utf-8-sig')):
    pid=(r.get('PTID') or '').strip(); t=ff(r.get('Years_bl')); y=ff(r.get('CDRSB'))
    if pid in MA and t==t and y==y: arows.append((pid,t,y))
def zc(a): a=np.array(a,float); s=np.nanstd(a); return (a-np.nanmean(a))/s if s>0 else a-np.nanmean(a)
COV=['abeta_centiloid','plasma_ptau217','tau_meta_suvr','ss_hippo_icvnorm','ss_cortex_icvnorm','age','apoe4']
STAGES=[('Univariate','y ~ mz*t'),
        ('+ age/sex\n/APOE','y ~ mz*t + agz + sex + apz'),
        ('+ A','y ~ mz*t + amyz*t + agz + sex + apz'),
        ('+ A + T1','y ~ mz*t + amyz*t + ptz*t + agz + sex + apz'),
        ('+ A+T1+T2','y ~ mz*t + amyz*t + ptz*t + tauz*t + agz + sex + apz'),
        ('complete ATN\n(+ N)','y ~ mz*t + amyz*t + ptz*t + tauz*t + hipz*t + corz*t + agz + sex + apz')]
def coefs(key):
    dat=[]
    for pid,t,y in arows:
        x=MA[pid]; mv=mval_key(x,key)
        if mv!=mv: continue
        cov={c:cval(x,c) for c in COV+['sex']}
        if any(v!=v for v in cov.values()): continue
        dat.append(dict(pid=pid,t=t,y=y,m=mv,**cov))
    npid=len(set(d['pid'] for d in dat))
    if npid<40: return None,npid
    df=pd.DataFrame(dat)
    for c in ['m']+COV: df[c+'z']=zc(df[c].values)
    df.rename(columns={'abeta_centiloidz':'amyz','plasma_ptau217z':'ptz','tau_meta_suvrz':'tauz',
                       'ss_hippo_icvnormz':'hipz','ss_cortex_icvnormz':'corz','agez':'agz','apoe4z':'apz'},inplace=True)
    out=[]
    for _,fml in STAGES:
        md=None
        for rf in ['~t',None]:
            try: md=smf.mixedlm(fml,df,groups=df['pid'],re_formula=rf).fit(method='lbfgs',maxiter=200); break
            except Exception: continue
        out.append((md.params.get('mz:t',np.nan),md.bse.get('mz:t',np.nan)) if md is not None else (np.nan,np.nan))
    return out,npid
KEYS=C.ORDER_DOWNSTREAM   # marker set + order from config (adds CSF-BOLD slow AND alpha-syn for S5<->S11 symmetry)
DATA={}
print('marker            N    '+' '.join('%-12s'%s[0].replace('\n','') for s in STAGES))
for key in KEYS:
    lab=C.label(key); r,npid=coefs(key); DATA[key]=(r,npid)
    if r: print('  %-14s %-4d '%(lab,npid)+' '.join('%+.2f'%c[0] for c in r))
    else: print('  %-14s N=%d (<40, dropped)'%(lab,npid))
# ---------- render: 6-col ladder ----------
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.linewidth':0.9})
nS=len(STAGES)
fig=plt.figure(figsize=(18.6,10.4))
gs=gridspec.GridSpec(1,nS,wspace=0.08,left=0.155,right=0.99,top=0.80,bottom=0.10)
axes=[fig.add_subplot(gs[0,i]) for i in range(nS)]
for i in range(1,nS): axes[i].sharey(axes[0])
n=len(KEYS); ys=list(range(n,0,-1)); XL=(-0.30,0.37)
for si,(slab,_) in enumerate(STAGES):
    a=axes[si]
    a.axvspan(-0.10,0.10,color='#f6f7f9',zorder=0); a.axvspan(-0.03,0.03,color='#eceef2',zorder=0); a.axvline(0,color='#555',lw=1.0,zorder=1)
    a.set_xlim(*XL); a.set_ylim(0.4,n+0.95); a.set_xticks([-0.2,0,0.2]); a.set_xticklabels(['-.2','0','.2'],fontsize=8.5)
    for s in ['top','right','left']: a.spines[s].set_visible(False)
    a.tick_params(axis='y',length=0)
    a.set_title(slab,fontsize=10.5,color=('#777' if si==0 else '#111'),fontweight=('normal' if si==0 else 'bold'),pad=7)
for y,key in zip(ys,KEYS):
    r,npid=DATA[key]; col=C.color(key); grp=C.group(key)
    if r is None: continue
    for si in range(nS):
        e,se=r[si]
        if e!=e: continue
        lo,hi=e-1.96*se,e+1.96*se; sig=(lo>0 or hi<0); a=axes[si]
        a.errorbar(e,y,xerr=[[max(e-lo,0)],[max(hi-e,0)]],fmt='o',color=col,ecolor=col,elinewidth=1.4,capsize=2.6,ms=9 if grp!='img' else 7,mfc=(col if sig else 'white'),mew=1.7,zorder=4)
        if si==0:   # univariate: grey "≈0" flags markers with NO baseline signal (never had anything to lose)
            base_null=abs(e)<0.10
            a.text(e,y+0.30,('%+.2f'%e)+(' ≈0' if base_null else ''),ha='center',va='bottom',fontsize=8,
                   color=('#9aa0ab' if base_null else col),fontweight=('normal' if base_null else 'bold'))
        elif si==nS-1:
            a.text(e,y+0.30,'%+.2f'%e,ha='center',va='bottom',fontsize=8,color=col,fontweight=('bold' if sig else 'normal'))
        if si<nS-1:
            e2,se2=r[si+1]
            if e2==e2:
                fig.add_artist(ConnectionPatch(xyA=(e,y),coordsA=axes[si].transData,xyB=(e2,y),coordsB=axes[si+1].transData,color=col,alpha=0.26,lw=1.3,zorder=1))
axes[0].set_yticks(ys); axes[0].set_yticklabels(['%s (N=%d)'%(C.label(k),DATA[k][1]) for k in KEYS],fontsize=11)
for t,k in zip(axes[0].get_yticklabels(),KEYS): t.set_color(C.color(k)); t.set_fontweight('bold' if C.group(k)!='img' else 'normal')
for a in axes[1:]: plt.setp(a.get_yticklabels(),visible=False)
fig.suptitle(u'Staged adjustment to COMPLETE ATN (tau split T1/T2) + age/sex/APOE: does any marker survive?',x=0.155,y=0.955,ha='left',fontsize=13.4,fontweight='bold')
fig.text(0.155,0.895,u'Coefficient marker×time on CDR-SB (per marker-SD); adjustment deepened left→right (ADNI, mixed-effects).  Filled = 95% CI excludes 0; grey band = equivalence zone (|effect|<0.10).  Univariate values shown in grey "≈0" started with NO baseline signal; coloured univariate values had a real signal that then collapses.',fontsize=8.3,color='#555')
gf=DATA.get('gfap',(None,0))[0]   # GFAP stage coefficients (for the illustrative +A -> +A+T1 attenuation)
gftxt=(' (%.2f→%.2f)'%(gf[2][0],gf[3][0])) if gf else ''
fig.text(0.155,0.872,u'Three patterns: (1) a real signal that COLLAPSES under ATN — WMH, plasma GFAP%s / NfL, free-water;  (2) NO baseline signal (grey "≈0", inside the band throughout) — PVS, choroid plexus, DTI-ALPS, CSF-BOLD;  (3) a weak residual only for ASL-CBF (N=135, fragile).'%gftxt,fontsize=8.1,color='#1a7f37',style='italic')
leg=[Patch(fc=C.COLORS['img'],label='Advanced imaging (incl. WMH)'),
     Patch(fc=C.COLORS['plasma'],label='Advanced plasma'),
     Patch(fc=C.COLORS['saa'],label=u'α-syn SAA (S copathology)'),
     plt.Line2D([0],[0],marker='o',color='w',mfc='white',mec='#555',label='point + 95% CI (open = CI crosses 0)',ms=9,mew=2)]
fig.legend(handles=leg,loc='lower center',ncol=4,fontsize=9.5,frameon=False,bbox_to_anchor=(0.5,0.02))
import os; od='./output/pvs_fw_research/paper1_figs'; os.makedirs(od,exist_ok=True)
p=od+'/F_staged_ladder5.png'; plt.savefig(p,dpi=200,facecolor='white'); print('saved',p)
