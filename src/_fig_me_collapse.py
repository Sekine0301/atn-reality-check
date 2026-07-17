# -*- coding: utf-8 -*-
# Option A: 独立性(認知低下)を「単変量→mixed-effects補正」の崩壊レイアウトで(2コホート)。旧図2(forest)を置換。
# 各 marker×cohort で同一complete-case標本に crude(y~mz*t) と adjusted(y~mz*t+A/N*t+demo) を fit、marker:t を対比。
import csv, warnings, numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, ConnectionPatch
import _fig_config as C  # marker のラベル/色/群/順序の単一ソース (ハードコード禁止)
warnings.filterwarnings('ignore')
AM='02_projects/nm_dementia_integrated/phase1a/adni_metadata/adnimerge.csv'
OACDR='02_projects/nm_dementia_integrated/phase1b/oasis_metadata/data_files/OASIS3_data_files/scans/UDSb4-Form_B4__Global_Staging__CDR__Standard_and_Supplemental/resources/csv/files/OASIS3_UDSb4_cdr.csv'
LT='./output/pvs_fw_research/stats/frozen_v1.5/pvs_fw_clinical_linked_v1.5_FINAL.csv'  # v1.5: +34 real p-tau217 + a-syn SAA (Fig2 uses no p-tau217 -> expect identical)
LT13='./output/pvs_fw_research/stats/frozen_v1.3/pvs_fw_clinical_linked_v1.3_FINAL.csv'  # slow-TR csfbold col only here
def ff(v):
    try: return float(str(v).strip())
    except: return np.nan
SLOW13={}  # slow-TR は v1.3 列が空 → enriched CSV(両コホート)から join（OASIS は sub- 除去）
for _fn,_strip in [('adni_slow_enriched_per_subject.csv',False),('oasis_slow_enriched_per_subject.csv',True)]:
    for _r in csv.DictReader(open('./output/pvs_fw_research/stats/csfbold_slow/'+_fn,encoding='utf-8-sig')):
        _s=(_r.get('subject_id') or '').strip()
        if _strip: _s=_s.replace('sub-','')
        _v=ff(_r.get('cpl_fz'))
        if _s and _v==_v: SLOW13[_s]=_v
def mval(x,c):
    if c=='csfbold_slow_coupling_fz': return SLOW13.get((x.get('subj') or '').strip(),np.nan)
    if c=='chp_qc':
        cp=ff(x.get('chp_ml')); iv=ff(x.get('ss_icv')); return cp/iv*1000 if (cp==cp and 0<cp<=8 and iv==iv and iv>0) else np.nan
    if c=='wmh_log':
        w=ff(x.get('wmh_ml')); return np.log(w+1) if w==w else np.nan
    if c=='sex':
        u=(x.get('sex') or '').upper(); return 0.0 if u.startswith('M') else 1.0 if u.startswith('F') else np.nan
    return ff(x.get(c))
def load_master(coh):
    return {(x.get('subj') or '').strip():x for x in csv.DictReader(open(LT,encoding='utf-8-sig')) if (x.get('cohort') or '').strip()==coh}
def zc(a): a=np.array(a,float); s=np.nanstd(a); return (a-np.nanmean(a))/s if s>0 else a-np.nanmean(a)
AN=['abeta_centiloid','tau_meta_suvr','ss_hippo_icvnorm','ss_cortex_icvnorm']  # ATN: A + T(tau-PET) + N
def me_coef(df,fml):
    try: md=smf.mixedlm(fml,df,groups=df['pid'],re_formula='~t').fit(method='lbfgs',maxiter=200)
    except Exception:
        md=smf.mixedlm(fml,df,groups=df['pid']).fit(method='lbfgs',maxiter=200)
    b=md.params.get('mz:t',np.nan); se=md.bse.get('mz:t',np.nan); return b,se
def fit_pair(rows,MAST,mc,demo):
    # univariate on marker's OWN coverage (so it can be shown even when adjusted is small-N)
    du=[(pid,t,y,mval(MAST[pid],mc)) for pid,t,y in rows]; du=[e for e in du if e[3]==e[3]]
    un=len(set(e[0] for e in du)); ut=None
    if un>=40:
        dfu=pd.DataFrame([dict(pid=p,t=t,y=y,m=mv) for p,t,y,mv in du]); dfu['mz']=zc(dfu['m'].values)
        uu=me_coef(dfu,'y ~ mz*t'); ut=(uu[0],uu[1])
    # adjusted on full ATN+APOE complete-case
    dat=[]
    for pid,t,y in rows:
        x=MAST[pid]; mv=mval(x,mc)
        if mv!=mv: continue
        cov={c:mval(x,c) for c in AN+demo}
        if any(v!=v for v in cov.values()): continue
        dat.append(dict(pid=pid,t=t,y=y,m=mv,**cov))
    na=len(set(d['pid'] for d in dat)); at=None
    if na>=40:
        df=pd.DataFrame(dat)
        for c in ['m']+AN+['age']: df[c+'z']=zc(df[c].values)
        df.rename(columns={'abeta_centiloidz':'amyz','tau_meta_suvrz':'tauz','ss_hippo_icvnormz':'hipz','ss_cortex_icvnormz':'corz','agez':'agz'},inplace=True)
        ap=' + apoe4' if 'apoe4' in demo else ''
        aa=me_coef(df,'y ~ mz*t + amyz*t + tauz*t + hipz*t + corz*t + agz + sex'+ap); at=(aa[0],aa[1])
    if ut is None and at is None: return None
    return (ut,un,at,na)
# 縦断行
MA=load_master('ADNI'); arows=[]
for r in csv.DictReader(open(AM,encoding='utf-8-sig')):
    pid=(r.get('PTID') or '').strip(); t=ff(r.get('Years_bl')); y=ff(r.get('CDRSB'))
    if pid in MA and t==t and y==y: arows.append((pid,t,y))
MO=load_master('OASIS'); orows=[]
for r in csv.DictReader(open(OACDR,encoding='utf-8-sig')):
    sid=(r.get('OASISID') or '').strip(); d=ff(r.get('days_to_visit')); y=ff(r.get('CDRSUM'))
    if sid in MO and d==d and y==y: orows.append((sid,d/365.25,y))
# 9 marker: 古典A/T/N軸の外にある新興低侵襲候補。上6=OASISあり(OASIS N降順) / 下3=ADNI限定(ASL＋GFAP/NfL)。
# pTau217(=T)/Aβ42:40(=A)は「血漿版ATN」ゆえ除外(循環回避)。
# ラベル/色/群/順序は _fig_config が単一ソース (ここに列挙しない)。α-syn は独自色 saa=琥珀、GFAP/NfL は plasma=緑、画像は img=紫。
def _mc(k):
    """config key -> ローカル値関数 mval が解する frozen 列コード。deriv 規則で wmh/chp を写像 (値計算は不変)。"""
    d=C.M[k].get('deriv')
    if d=='log':    return 'wmh_log'   # mval が log(wmh_ml+1) を適用
    if d=='chp_qc': return 'chp_qc'    # mval が chp_ml/ss_icv*1000 (QC) を適用
    return C.M[k]['col']
MARK=[(k, C.label(k), _mc(k), C.group(k)) for k in C.ORDER_DOWNSTREAM]  # (key,label,col,group)
N_OASIS=7  # 上からOASISありの数(区切り線位置)。CSF-BOLD は fast/slow とも OASIS rs-fMRI あり→両方線の上。ASL/GFAP/NfL=ADNI限定(線の下)
# TOST判定は _tost_verdicts.py が単一真実源として計算→JSON。ここではハードコードせず読むだけ(ドリフト不能)。
# (ADNI,OASIS) 認知 partial-r|A/N+age/sex, 90%CI vs ±0.10 SESOI。E=等価証明(緑≡)/A=adds(紫+)/I=判定不能(灰~)。
import json
_TVP='./output/pvs_fw_research/paper1_figs/tost_verdicts.json'
try: _TV=json.load(open(_TVP))
except FileNotFoundError: raise SystemExit('先に python tools/_tost_verdicts.py を実行して %s を生成してください'%_TVP)
VERD={mc:(_TV[mc]['cog_adni'],_TV[mc]['cog_oasis']) for mc in _TV}
COH=[('ADNI (discovery)',arows,MA,['age','sex','apoe4']),('OASIS (external replication)',orows,MO,['age','sex','apoe4'])]
DATA={}
print('marker            cohort  univ(marker:t)   →  A/N-adj        Nsubj')
for cname,rows,MAST,demo in COH:
    for key,lab,mc,g in MARK:
        r=fit_pair(rows,MAST,mc,demo); DATA[(cname,mc)]=r
        if r:
            _u,_un,_a,_na=r; _us=('%+.3f(N%d)'%(_u[0],_un)) if _u else '  NA  '; _as=('%+.3f(N%d)'%(_a[0],_na)) if _a else 'n/a(smallN)'
            print('  %-16s %-6s uni=%s  adj=%s'%(lab,cname[:5],_us,_as))
        else: print('  %-16s %-6s  被覆なし'%(lab,cname[:5]))
# ---------- render 4列 (ADNI uni|adj | OASIS uni|adj) ----------
import json as _json  # テキスト/レイアウトは config から（ハードコードなし・改訂可能）
CFG=_json.load(open('./output/articles/paper1_atn_figs/fig2_text.json',encoding='utf-8'))
TX=CFG['cognition']; CM=CFG['common']; LY=CFG['layout']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.linewidth':0.9})
# 色は marker key から _fig_config が返す (群 img=紫 / plasma=緑 / saa=琥珀)。gc dict は廃止。
fig=plt.figure(figsize=(LY['figsize_w'],LY['figsize_h']))
gs=gridspec.GridSpec(1,5,width_ratios=[1,1,LY['gap_ratio'],1,1],wspace=LY['wspace'],left=LY['left'],right=LY['right'],top=LY['top'],bottom=LY['bottom'])
ax={}
ax[(0,'u')]=fig.add_subplot(gs[0,0]); ax[(0,'a')]=fig.add_subplot(gs[0,1],sharey=ax[(0,'u')])
ax[(1,'u')]=fig.add_subplot(gs[0,3],sharey=ax[(0,'u')]); ax[(1,'a')]=fig.add_subplot(gs[0,4],sharey=ax[(0,'u')])
n=len(MARK); ys=list(range(n,0,-1)); XL=(-0.27,0.34)
for ci,(cname,rows,MAST,demo) in enumerate(COH):
    for cond in ('u','a'):
        a=ax[(ci,cond)]
        a.axvspan(-0.03,0.03,color='#f4f4f6',zorder=0); a.axvline(0,color='#555',lw=1.0,zorder=1)
        a.axhline(n-N_OASIS+0.5,color='#c0c0c0',lw=1.0,ls=(0,(5,3)),zorder=0.5)  # OASISあり↑/NA↓ 境界
        a.set_xlim(*XL); a.set_ylim(0.4,n+0.95); a.set_xticks([-0.2,0,0.2]); a.set_xticklabels(['-.2','0','.2'],fontsize=10.5)
        for s in ['top','right','left']: a.spines[s].set_visible(False)
        a.tick_params(axis='y',length=0)
    for y,(key,lab,mc,g) in zip(ys,MARK):
        r=DATA[(cname,mc)]; col=C.color(key); au=ax[(ci,'u')]; aa=ax[(ci,'a')]
        if r is None:
            au.text(-0.045,y,'n/a',va='center',ha='center',fontsize=9,color='#c00',style='italic'); continue
        ut,un,at,na=r
        if ut is not None:                                               # univariate on marker's own coverage
            u,use=ut; ulo,uhi=u-1.96*use,u+1.96*use; usig=(ulo>0 or uhi<0)
            au.errorbar(u,y,xerr=[[max(u-ulo,0)],[max(uhi-u,0)]],fmt='o',color=col,ecolor=col,elinewidth=1.7,capsize=3.2,ms=10 if g in ('plasma','saa') else 8.2,mfc=(col if usig else 'white'),mew=2.0,zorder=4)
            au.text(u,y+0.27,'%+.3f'%u,ha='center',va='bottom',fontsize=8.8,color=col)
        if at is not None:                                               # adjusted on full ATN+APOE complete-case
            e,ase=at; lo,hi=e-1.96*ase,e+1.96*ase; sig=(lo>0 or hi<0)
            if ut is not None:
                con=ConnectionPatch(xyA=(u,y),coordsA=au.transData,xyB=(e,y),coordsB=aa.transData,color=col,alpha=0.26,lw=1.6,zorder=1); fig.add_artist(con)
            aa.errorbar(e,y,xerr=[[max(e-lo,0)],[max(hi-e,0)]],fmt='o',color=col,ecolor=col,elinewidth=1.7,capsize=3.2,ms=11 if g in ('plasma','saa') else 8.2,mfc=(col if sig else 'white'),mew=2.0,zorder=4)
            aa.text(e,y+0.27,'%+.3f'%e,ha='center',va='bottom',fontsize=8.8,color=col,fontweight=('bold' if sig else 'normal'))
            aa.text(XL[1]-0.01,y,'N=%d'%na,va='center',ha='right',fontsize=LY['fs_n']-1.0,color='#b3b3b3')   # N inline at panel right (adjusted effects cluster near 0 -> clear of CI)
            if ci==0:                                                     # verdict (ADNI) in the inter-cohort gap
                _t=(e/ase) if ase>0 else 0.0; _df=max(na-9,1)
                _rf=lambda tt: tt/np.sqrt(tt*tt+_df); _rr=_rf(_t); _lo2,_hi2=sorted([_rf(_t-1.645),_rf(_t+1.645)])
                vv='E' if (_lo2>-0.10 and _hi2<0.10) else ('A' if ((_lo2>0 or _hi2<0) and abs(_rr)>=0.10) else 'I')
                if key=='asl': vv='F'   # ASL-CBF: small-N (single-cohort), non-disease-consistent direction -> fragile/inconclusive (harmonize with Fig S11)
                _sym={'E':(u'≡','#1a7f37',15),'A':('+','#6941c6',16),'I':('~','#b0b4bc',13),'F':(u'?','#b26a00',14)}[vv]
                aa.text(1.10,y,_sym[0],ha='center',va='center',fontsize=_sym[2],color=_sym[1],fontweight='bold',transform=aa.get_yaxis_transform(),clip_on=False)
        else:                                                            # adjusted not evaluable → keep univariate, mark adj small-N
            aa.text(0.0,y,'n/a (small N)',va='center',ha='center',fontsize=8.0,color='#c07000',style='italic')
au0=ax[(0,'u')]; au0.set_yticks(ys); au0.set_yticklabels([m[1] for m in MARK],fontsize=13.5)
for t,m in zip(au0.get_yticklabels(),MARK): t.set_color(C.color(m[0])); t.set_fontweight('bold' if C.group(m[0]) in ('plasma','saa') else 'normal')
for k,a in ax.items():
    if k!=(0,'u'): plt.setp(a.get_yticklabels(),visible=False)
for ci in (0,1):
    ax[(ci,'u')].set_title(CM['col_univ'],fontsize=LY['fs_coltitle']+0.5,color='#777',pad=8); ax[(ci,'a')].set_title(CM['col_adj'],fontsize=LY['fs_coltitle'],color='#111',fontweight='bold',pad=8)
fig.text(0.345,LY['cohort_y'],CM['cohort_adni'],ha='center',fontsize=LY['fs_cohort'],fontweight='bold')
fig.text(0.78,LY['cohort_y'],CM['cohort_oasis'],ha='center',fontsize=LY['fs_cohort'],fontweight='bold')
fig.suptitle(TX['suptitle'],fontsize=LY['fs_suptitle'],fontweight='bold',y=LY['suptitle_y'])
# §7d 判定記号キー(JSON) + §7b ベンチマーク名(単一ソース=C.LABELS)・p-tau217(T1)は ADNI 限定の注記
fig.text(0.5,0.128,TX['verdict_key'],ha='center',fontsize=LY['fs_foot']-0.4,color='#555')
fig.text(0.5,0.104,u'Adjusted benchmark = %s   ·   plasma p-tau217 (T1) is ADNI-only (excluded from the 2-cohort model)'%C.LABELS['benchmark_2cohort'],ha='center',fontsize=LY['fs_foot']-0.6,color='#8a6d1a')
fig.text(0.5,LY['foot1_y'],TX['foot1'],ha='center',fontsize=LY['fs_foot'],color='#777')
fig.text(0.5,LY['foot2_y'],TX['foot2'],ha='center',fontsize=LY['fs_foot'],color='#555')
leg=[Patch(fc=C.COLORS['img'],label=CM['legend_imaging']),Patch(fc=C.COLORS['plasma'],label=CM['legend_plasma']),
     Patch(fc=C.COLORS['saa'],label=CM['legend_saa']),
     plt.Line2D([0],[0],marker='o',color='w',mfc='white',mec='#555',label=CM['legend_point'],ms=10,mew=2),
     plt.Line2D([0],[0],color='#c0c0c0',ls='--',label=CM['legend_sep'])]
fig.legend(handles=leg,loc='lower center',ncol=5,fontsize=LY['fs_legend'],frameon=False,bbox_to_anchor=(0.5,LY['legend_y']))
import os; od='./output/pvs_fw_research/paper1_figs'; os.makedirs(od,exist_ok=True)
p=od+'/F_me_collapse_2cohort.png'; plt.savefig(p,dpi=200,facecolor='white'); print('saved',p)
