# -*- coding: utf-8 -*-
# 図1 作り直し: MCI→AD 転換を「単変量→A/N補正」の崩壊レイアウトで(2コホート)。
# 転換=二値イベント→mixed-effects不可。ロジスティック回帰の標準化係数(log-odds/marker-SD)で崩壊を描く。
# 単変量: converter~marker_z / A/N補正: converter~marker_z+A/N_z+age+sex+apoe4。participant bootstrap 95%CI。
import csv, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, ConnectionPatch
import _fig_config as C  # marker のラベル/色/群/順序の単一ソース (ハードコード禁止)
LT='./output/pvs_fw_research/stats/frozen_v1.5/pvs_fw_clinical_linked_v1.5_FINAL.csv'  # v1.5: +34 real p-tau217 + a-syn SAA (Fig2 uses no p-tau217 -> expect identical)
LT13='./output/pvs_fw_research/stats/frozen_v1.3/pvs_fw_clinical_linked_v1.3_FINAL.csv'  # slow-TR csfbold col only here
ALL=list(csv.DictReader(open(LT,encoding='utf-8-sig')))
rng=np.random.RandomState(42)
def raw(x,c):
    v=(x.get(c,'') or '').strip()
    try: return float(v)
    except: return np.nan
SLOW13={}  # slow-TR は v1.3 列が空 → enriched CSV(両コホート)から join（OASIS は sub- 除去）
for _fn,_strip in [('adni_slow_enriched_per_subject.csv',False),('oasis_slow_enriched_per_subject.csv',True)]:
    for _r in csv.DictReader(open('./output/pvs_fw_research/stats/csfbold_slow/'+_fn,encoding='utf-8-sig')):
        _s=(_r.get('subject_id') or '').strip()
        if _strip: _s=_s.replace('sub-','')
        _v=raw(_r,'cpl_fz')
        if _s and _v==_v: SLOW13[_s]=_v
def f(x,c):
    if c=='csfbold_slow_coupling_fz': return SLOW13.get((x.get('subj') or '').strip(),np.nan)
    if c=='chp_qc':
        cp=raw(x,'chp_ml'); iv=raw(x,'ss_icv'); return cp/iv*1000 if (cp==cp and 0<cp<=8 and iv==iv and iv>0) else np.nan
    if c=='wmh_log':
        w=raw(x,'wmh_ml'); return np.log(w+1) if w==w else np.nan
    if c=='sex':
        u=(x.get('sex') or '').upper(); return 0.0 if u.startswith('M') else 1.0 if u.startswith('F') else np.nan
    if c=='converter':
        # CN(Normal) -> (MCI or AD). converter_flag に CN->MCI が無いため last_dx で定義。short_fu は除外。
        dx=(x.get('dx') or '').strip(); ld=(x.get('last_dx') or '').strip(); cf=(x.get('converter_flag') or '').strip()
        if dx!='CN': return np.nan
        if ld in ('MCI','AD','Dementia'): return 1.0          # CN -> impairment (converted)
        if ld=='CN' and cf!='CN_short_fu': return 0.0          # stayed CN with adequate follow-up
        return np.nan                                          # short follow-up / unknown -> exclude
    return raw(x,c)
def coh(name): return [x for x in ALL if (x.get('cohort') or '').strip()==name]
AN=['abeta_centiloid','tau_meta_suvr','ss_hippo_icvnorm','ss_cortex_icvnorm','age','sex','apoe4']  # ATN + age/sex + APOE
def _boot(sub,mc,cols,nb):  # returns (coef, lo95, hi95, n, nconv) or None
    y=np.array([f(x,'converter') for x in sub])
    if len(sub)<30 or y.sum()<6 or (len(y)-y.sum())<6: return None
    X=np.array([[f(x,c) for c in cols] for x in sub]); n=len(y)
    def fit(idx): return LogisticRegression(max_iter=1000,C=1.0).fit(StandardScaler().fit_transform(X[idx]),y[idx]).coef_[0,0]
    b0=fit(np.arange(n)); bs=[]
    for _ in range(nb):
        idx=rng.choice(n,n,True)
        if len(set(y[idx]))>=2: bs.append(fit(idx))
    return (b0,np.percentile(bs,2.5),np.percentile(bs,97.5),n,int(y.sum()))
def logit_pair(rows,mc,nb=500):
    subu=[x for x in rows if f(x,'converter')==f(x,'converter') and not np.isnan(f(x,mc))]          # univariate: marker coverage
    ut=_boot(subu,mc,[mc],nb); un=len(subu)
    sub2=[x for x in rows if f(x,'converter')==f(x,'converter') and not np.isnan(f(x,mc)) and all(not np.isnan(f(x,c)) for c in AN)]  # adjusted: full complete-case
    at=_boot(sub2,mc,[mc]+AN,nb)
    if ut is None and at is None: return None
    return (ut,at,un)
# 9 marker: 古典A/T/N軸の外の新興候補。上6=OASISあり(N降順)/下3=ADNI限定(ASL＋GFAP/NfL)。pTau217(=T)/Aβ42:40(=A)は血漿版ATNで除外。
# ラベル/色/群/順序は _fig_config が単一ソース (ここに列挙しない)。α-syn は独自色 saa=琥珀、GFAP/NfL は plasma=緑、画像は img=紫。
def _mc(k):
    """config key -> ローカル値関数 f が解する frozen 列コード。deriv 規則で wmh/chp を写像 (値計算は不変)。"""
    d=C.M[k].get('deriv')
    if d=='log':    return 'wmh_log'   # f が log(wmh_ml+1) を適用
    if d=='chp_qc': return 'chp_qc'    # f が chp_ml/ss_icv*1000 (QC) を適用
    return C.M[k]['col']
MARK=[(k, C.label(k), _mc(k), C.group(k)) for k in C.ORDER_DOWNSTREAM]  # (key,label,col,group)
N_OASIS=7  # CSF-BOLD fast/slow とも OASIS あり→線の上(fast は転換イベント小で n/a 表示だが被覆はあり)
# TOST判定は _tost_verdicts.py が単一真実源として計算→JSON。ここではハードコードせず読むだけ(ドリフト不能)。
# 転換 ΔC-index vs A/N, 90%CI vs ±0.02, ADNI。E=等価証明(緑≡)/A=adds(紫+)/I=判定不能(灰~)。OASIS転換は小N=n/a
# CN→転換の TOST(ΔC-index)判定は別途未計算 → glyph は出さず、塗り(有意)/白丸(n.s.)で増分の有無を表現。
VERD={}
COH=[('ADNI (discovery)',coh('ADNI')),('OASIS (external replication)',coh('OASIS'))]
DATA={}
print('marker            cohort  univ(logit)      →  A/N-adj          N(conv)')
for cname,rows in COH:
    for key,lab,mc,g in MARK:
        r=logit_pair(rows,mc); DATA[(cname,mc)]=r
        if r:
            _u,_a,_un=r; _us=('%+.2f(N%d)'%(_u[0],_un)) if _u else '  NA  '; _as=('%+.2f(N%d,%dc)'%(_a[0],_a[3],_a[4])) if _a else 'n/a(smallN)'
            print('  %-16s %-6s uni=%s  adj=%s'%(lab,cname[:5],_us,_as))
        else: print('  %-16s %-6s  被覆なし'%(lab,cname[:5]))
# ---------- render 4列 ----------
import json as _json  # テキスト/レイアウトは config から（ハードコードなし・改訂可能）
CFG=_json.load(open('./output/articles/paper1_atn_figs/fig2_text.json',encoding='utf-8'))
TX=CFG['cn_conv']; CM=CFG['common']; LY=CFG['layout']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.linewidth':0.9})
# 色は marker key から _fig_config が返す (群 img=紫 / plasma=緑 / saa=琥珀)。gc dict は廃止。
fig=plt.figure(figsize=(LY['figsize_w'],LY['figsize_h']))
gs=gridspec.GridSpec(1,5,width_ratios=[1,1,LY['gap_ratio'],1,1],wspace=LY['wspace'],left=LY['left'],right=LY['right'],top=LY['top'],bottom=LY['bottom'])
ax={}
ax[(0,'u')]=fig.add_subplot(gs[0,0]); ax[(0,'a')]=fig.add_subplot(gs[0,1],sharey=ax[(0,'u')])
ax[(1,'u')]=fig.add_subplot(gs[0,3],sharey=ax[(0,'u')]); ax[(1,'a')]=fig.add_subplot(gs[0,4],sharey=ax[(0,'u')])
n=len(MARK); ys=list(range(n,0,-1)); XL=(-1.05,1.60)
for ci,(cname,rows) in enumerate(COH):
    for cond in ('u','a'):
        a=ax[(ci,cond)]
        a.axvspan(-0.2,0.2,color='#f4f4f6',zorder=0); a.axvline(0,color='#555',lw=1.0,zorder=1)
        a.axhline(n-N_OASIS+0.5,color='#c0c0c0',lw=1.0,ls=(0,(5,3)),zorder=0.5)  # OASISあり↑/NA↓ 境界
        a.set_xlim(*XL); a.set_ylim(0.4,n+0.95); a.set_xticks([-1,-0.5,0,0.5,1,1.5]); a.set_xticklabels(['-1','-.5','0','.5','1','1.5'],fontsize=10)
        for s in ['top','right','left']: a.spines[s].set_visible(False)
        a.tick_params(axis='y',length=0)
    for y,(key,lab,mc,g) in zip(ys,MARK):
        r=DATA[(cname,mc)]; col=C.color(key); au=ax[(ci,'u')]; aa=ax[(ci,'a')]
        if r is None:
            au.text(0.0,y,'n/a',va='center',ha='center',fontsize=8.5,color='#c00',style='italic'); continue
        ut,at,un=r
        if ut is not None:                                              # univariate on marker's own coverage
            u,ulo,uhi,_un,_unc=ut; usig=(ulo>0 or uhi<0)
            au.errorbar(u,y,xerr=[[max(u-ulo,0)],[max(uhi-u,0)]],fmt='o',color=col,ecolor=col,elinewidth=1.7,capsize=3.2,ms=10 if g in ('plasma','saa') else 8.2,mfc=(col if usig else 'white'),mew=2.0,zorder=4)
            au.text(u,y+0.27,'%+.2f'%u,ha='center',va='bottom',fontsize=8.8,color=col)
        if at is not None:                                              # adjusted on full ATN+APOE complete-case
            e,lo,hi,nn,nc=at; sig=(lo>0 or hi<0)
            if ut is not None:
                con=ConnectionPatch(xyA=(u,y),coordsA=au.transData,xyB=(e,y),coordsB=aa.transData,color=col,alpha=0.26,lw=1.6,zorder=1); fig.add_artist(con)
            aa.errorbar(e,y,xerr=[[max(e-lo,0)],[max(hi-e,0)]],fmt='o',color=col,ecolor=col,elinewidth=1.7,capsize=3.2,ms=11 if g in ('plasma','saa') else 8.2,mfc=(col if sig else 'white'),mew=2.0,zorder=4)
            aa.text(e,y+0.27,'%+.2f'%e,ha='center',va='bottom',fontsize=8.8,color=col,fontweight=('bold' if sig else 'normal'))
            aa.text(LY['n_col_x'][ci],y,'N=%d(%d)'%(nn,nc),va='center',ha='left',fontsize=LY['fs_n']-1.0,color='#b3b3b3',transform=aa.get_yaxis_transform(),clip_on=False)   # N in dedicated column OUTSIDE the adjusted axis (never collides with far-right CI/point)
            vv=('E' if (lo>-0.2 and hi<0.2) else ('A' if ((lo>0 or hi<0) and abs(e)>=0.2) else 'I')) if ci==0 else None
            if vv and key=='asl': vv='F'   # ASL-CBF: small events, single-cohort -> fragile/inconclusive (harmonize with Fig S11)
            _sm={'E':(u'≡','#1a7f37',15),'A':('+','#6941c6',16),'I':('~','#b0b4bc',13),'F':(u'?','#b26a00',14)}
            if vv: aa.text(1.10,y,_sm[vv][0],ha='center',va='center',fontsize=_sm[vv][2],color=_sm[vv][1],fontweight='bold',transform=aa.get_yaxis_transform(),clip_on=False)
        else:                                                           # adjusted not evaluable → keep univariate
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
# §7d 判定記号キー(JSON・cn_conv は塗り/白丸で増分を表現) + §7b ベンチマーク名(単一ソース=C.LABELS)・p-tau217(T1)は ADNI 限定の注記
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
p=od+'/F_cn_conv_collapse_2cohort.png'; plt.savefig(p,dpi=200,facecolor='white'); print('saved',p)
