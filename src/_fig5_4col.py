# -*- coding: utf-8 -*-
# Figure 5 (4-column per outcome): [X-sec raw] [long raw] [long Model A (age/sex/APOE4)] [long Model B (+baseline outcome+upstream ATN)].
# X-sec = marker vs BASELINE level of the pathology (concurrent assoc; reproduces literature direction). long = marker -> future slope (upstream test).
# Single primary inference = Fisher-z partial-r 95%CI + two-sided p. BH-FDR within the two longitudinal-adjusted columns (A,B). ADNI. -> HTML.
import csv, math, datetime, io, sys, html
import numpy as np
import _fig_config as C   # single source: marker order/label/colour/group + adjustment sets. numeric path kept local (byte-identical values).
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')
BASE='./'
LT=BASE+'output/pvs_fw_research/stats/frozen_v1.5/pvs_fw_clinical_linked_v1.5_FINAL.csv'  # v1.5 = v1.2 + expanded p-tau217(1055) + a-syn SAA + Lewy (Phase-0)
UP=BASE+'output/pvs_fw_research/UPENN_PLASMA_FUJIREBIO_QUANTERIX_12Jul2026.csv'
LT13=BASE+'output/pvs_fw_research/stats/frozen_v1.3/pvs_fw_clinical_linked_v1.3_FINAL.csv'
R=[x for x in csv.DictReader(open(LT,encoding='utf-8-sig')) if (x.get('cohort') or '').strip()=='ADNI']
# CSF-BOLD slow: v1.3 が 2026-07-14 に再生成で slow 列を落としたため、生データ(csfbold_slow/)から直接 join（fast/slow は別TR=プールしない）
SLOWSRC=BASE+'output/pvs_fw_research/stats/csfbold_slow/adni_slow_enriched_per_subject.csv'
slowd={(x.get('subject_id') or '').strip():(x.get('cpl_fz') or '').strip() for x in csv.DictReader(open(SLOWSRC,encoding='utf-8-sig'))}
for r in R: r['csfbold_slow_coupling_fz']=slowd.get((r.get('subj') or '').strip(),'')
# ChP 精度向上: 新 v1.3 の chp_icvnorm_qc（ICV正規化・QC済）を chp_qc_pass==1 に限定して chp_use に
chpd={(x.get('subj') or '').strip():((x.get('chp_icvnorm_qc') or '').strip(),(x.get('chp_qc_pass') or '').strip()) for x in csv.DictReader(open(LT13,encoding='utf-8-sig'))}
for r in R:
    icv,qc=chpd.get((r.get('subj') or '').strip(),('',''))
    r['chp_use']=icv if qc=='1' else ''
def pdate(s):
    s=(s or '').strip()
    for fmt in ('%Y-%m-%d','%m/%d/%Y','%Y/%m/%d','%d/%m/%Y'):
        try: return datetime.datetime.strptime(s,fmt).date().toordinal()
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
ptsl={pid:ols(sorted(p)) for pid,p in pt.items()}
for r in R:
    sl=ptsl.get((r.get('subj') or '').strip()); r['plasma_ptau217_slope']='' if sl is None else '%.6f'%sl
def f(x,c):
    if c=='wmh_log':
        try: return math.log(float((x.get('wmh_ml') or '').strip())+1)
        except: return np.nan
    if c=='sex':
        u=(x.get('sex') or '').upper(); return 0.0 if u.startswith('M') else 1.0 if u.startswith('F') else np.nan
    if c=='chp_ml':
        try: v=float((x.get('chp_ml') or '').strip())
        except: return np.nan
        return v if 0<v<=8 else np.nan
    v=(x.get(c,'') or '').strip()
    try: return float(v)
    except: return np.nan
def resid(y,X): Xn=np.column_stack([np.ones(len(y))]+X) if X else np.ones((len(y),1)); b,_,_,_=np.linalg.lstsq(Xn,y,rcond=None); return y-Xn@b
def Phi(z): return 0.5*(1+math.erf(z/math.sqrt(2)))
def partial(a,b,ctrl):
    A=np.array([f(x,a) for x in R]);B=np.array([f(x,b) for x in R]);C=[np.array([f(x,c) for x in R]) for c in ctrl]
    m=~np.isnan(A)&~np.isnan(B)
    for c in C:m&=~np.isnan(c)
    A,B=A[m],B[m];C=[c[m] for c in C];n=len(A);k=len(ctrl)
    if n-k-3<3: return None
    e=np.corrcoef(resid(A,C),resid(B,C))[0,1]
    se=1.0/math.sqrt(n-k-3); z=math.atanh(max(min(e,0.999),-0.999))
    lo,hi=math.tanh(z-1.96*se),math.tanh(z+1.96*se); p=2*(1-Phi(abs(z)/se))
    return dict(r=e,lo=lo,hi=hi,p=p,n=n)
DEMO=C.DEMO   # single source (age/sex/apoe4)
# outcome: (id, slope col, label, baseline-level col for X-sec, config adj key). Model-B adj set = C.ADJ_UPSTREAM[key].
OUT=[('A','abeta_centiloid_slope','amyloid (A)','abeta_centiloid','amyloid'),
     ('T1','plasma_ptau217_slope','p-tau217 (T1)','plasma_ptau217','ptau217'),
     ('T2','tau_meta_suvr_slope','tau-PET (T2)','tau_meta_suvr','taupet'),
     ('N','ss_hippo_ml_slope','atrophy (N)','ss_hippo_icvnorm','hippo')]
COLS=['Xsec','Lraw','A','B']
# markers: order / label / colour / group from _fig_config (C.ORDER_UPSTREAM = single source).
# data column kept local for byte-identical numbers: wmh -> f('wmh_log'); chp -> 'chp_use' (LT13 ICV-norm QC join above); else C.col.
MCOL={k:C.col(k) for k in C.ORDER_UPSTREAM}; MCOL['wmh']='wmh_log'; MCOL['chp']='chp_use'
MARK=[(C.label(k),MCOL[k],C.group(k)) for k in C.ORDER_UPSTREAM]   # (display label, data col, group='img'/'plasma'/'saa')
LBLKEY={C.label(k):k for k in C.ORDER_UPSTREAM}                    # display label -> config key (reversal/colour lookups)
ASCIIKEY={C.label('asyn'):'a-syn SAA (S)'}                        # JSON key stays ASCII (consumer _fig_concept_replace_add.py)
ROLE_PRIMARY={'img':'A','plasma':'B','saa':'B'}                    # imaging -> adjA (baseline A = mediator); plasma/saa -> adjB (confounder)
# Orient EVERY outcome disease-progression-positive (+r = disease-consistent). A/T1/T2 = accumulation (rise with disease);
# N uses hippocampal VOLUME (baseline level for X-sec, slope for longitudinal) which FALLS with disease -> negate so
# +r = more atrophy, matching the other panels (removes the apparent "reversed sign" in the N panel).
POL={'A':1,'T1':1,'T2':1,'N':-1}
cells={}
for oid,ocol,olab,obase,akey in OUT:
    sgn=POL[oid]
    for mlab,mcol,role in MARK:
        for mod,cc in (('Xsec',partial(mcol,obase,[])),('Lraw',partial(mcol,ocol,[])),
                       ('A',partial(mcol,ocol,DEMO)),('B',partial(mcol,ocol,C.ADJ_UPSTREAM[akey]))):   # adjB = DEMO+outcome-specific antecedents (config)
            if cc and sgn<0: cc['r']=-cc['r']; cc['lo'],cc['hi']=-cc['hi'],-cc['lo']
            cells[(mlab,oid,mod)]=cc
def bh(col):
    items=[((mk,od),cells[(mk,od,col)]['p']) for mk,_,_ in MARK for od,_,_,_,_ in OUT if cells[(mk,od,col)]]
    items.sort(key=lambda t:t[1]); mt=len(items); q={}; prev=1.0
    for i in range(mt-1,-1,-1):
        key,p=items[i]; v=min(prev,p*mt/(i+1)); q[key]=v; prev=v
    return q
Q={c:bh(c) for c in ['A','B']}
def sig(c): return c is not None and (c['lo']>0 or c['hi']<0)
def fdr(mk,od,col): return col in Q and Q[col].get((mk,od),1)<0.05
# export PRIMARY-column verdict per (marker,outcome) for the GA border tier (adjA for imaging / adjB for plasma)
import json as _json
_prim={}
for _mlab,_,_role in MARK:
    _pc=ROLE_PRIMARY[_role]
    for _oid,_,_,_,_ in OUT:
        _c=cells[(_mlab,_oid,_pc)]
        if _c: _prim['%s|%s'%(ASCIIKEY.get(_mlab,_mlab),_oid)]={'r':round(_c['r'],4),'sig':bool(sig(_c)),'fdr':bool(fdr(_mlab,_oid,_pc)),'col':_pc,'n':_c['n']}   # JSON key stays ASCII
_json.dump(_prim,open(BASE+'output/pvs_fw_research/paper1_figs/fig5_4col_primary.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
# print
for oid,ocol,olab,obase,bset in OUT:
    print('\n== %s =='%olab)
    for mlab,_,role in MARK:
        cs=' '.join('%s:%s%s%s'%(c,('%+.2f'%cells[(mlab,oid,c)]['r'] if cells[(mlab,oid,c)] else 'NA'),
                    ('*' if sig(cells[(mlab,oid,c)]) else ' '),('†' if fdr(mlab,oid,c) else '')) for c in COLS)
        print('  %-15s [prim=%s] %s'%(mlab,ROLE_PRIMARY[role],cs))
# HTML
def esc(s): return html.escape(str(s))
def cellhtml(mk,od,col,role):
    c=cells[(mk,od,col)]
    if not c: return '<td class="na">—</td>'
    r=c['r']; s=sig(c); fd=fdr(mk,od,col); big=abs(r)>=0.10; smalln=c['n']<250
    style='';cls='ns'
    if s:
        inten=min(abs(r)/0.30,1.0); base=(37,99,175) if r<0 else (192,86,33)
        style='background:rgba(%d,%d,%d,%.2f);'%(base[0],base[1],base[2],0.13+0.5*inten); cls='sg'
    prim=' prim' if col==ROLE_PRIMARY[role] else ''
    star='<b>†</b>' if fd else ''
    rev=(LBLKEY.get(mk)=='csfbold_fast' and od=='A' and col in ('A','B'))   # §7d reversal cell
    rt=(('<b>%+.2f</b>' if (big and s) else '%+.2f')%r)+('‡' if rev else '')
    return '<td class="%s%s" style="%s" title="r=%+.3f [%+.3f,%+.3f] p=%.4f N=%d">%s%s<span class="nn">%d%s</span></td>'%(
        cls,prim,style,r,c['lo'],c['hi'],c['p'],c['n'],rt,star,c['n'],'°' if smalln else '')
COLLAB={'Xsec':'横断<span class="mh">baseline pathology と同時</span>','Lraw':'縦断 raw<span class="mh">→将来slope</span>','A':'縦断 adj-A<span class="mh">+age/sex/APOE4</span>','B':'縦断 adj-B<span class="mh">+baseline+ATN</span>'}
ROLE_JP={'img':'imaging（primary=縦断A）','saa':'S copathology（primary=縦断B）','plasma':'血漿 injury（primary=縦断B）'}   # §7c: neutral (no 'clearance' mechanism)
subtables=''
for oid,ocol,olab,obase,akey in OUT:
    rows=''
    lastrole=None
    for mlab,_,role in MARK:
        if role!=lastrole:
            rows+='<tr class="rh"><td colspan="5">%s</td></tr>'%ROLE_JP[role]; lastrole=role
        _amber=' style="color:%s"'%C.COLORS['saa'] if role=='saa' else ''   # §7a α-syn amber label
        rows+='<tr><td class="mk"%s>%s</td>'%(_amber,esc(mlab))+''.join(cellhtml(mlab,oid,c,role) for c in COLS)+'</tr>'
    subtables+='<h3>→ %s</h3><table><tr><th>marker</th>%s</tr>%s</table>'%(
        esc(olab), ''.join('<th>%s</th>'%COLLAB[c] for c in COLS), rows)
now=datetime.date.today().isoformat()
HTML=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Figure 5（4列）— 横断 / 縦断 raw / 縦断adjA / 縦断adjB</title>
<style>
:root{{--ink:#1a1f2b;--mut:#5b6472;--line:#e3e7ee;--bg:#f6f8fb;--card:#fff;--acc:#25324f}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",system-ui,"Yu Gothic",Meiryo,sans-serif;line-height:1.6;word-break:auto-phrase}}
.wrap{{max-width:1060px;margin:0 auto;padding:22px 18px 70px}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:15.5px;margin:22px 0 9px;padding-bottom:5px;border-bottom:2px solid var(--acc)}}
h3{{font-size:14px;margin:16px 0 5px;color:var(--acc)}}
.sub{{color:var(--mut);font-size:12px;margin-bottom:12px}}
.badge{{display:inline-block;font-size:11px;font-weight:800;padding:3px 9px;border-radius:20px;margin-right:6px;background:#efe7fb;color:#5b3fa0}}
.rule{{background:#eef4fd;border-left:4px solid #1f6feb;border-radius:8px;padding:10px 14px;font-size:12px;margin:10px 0}}
table{{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:6px}}
th,td{{border:1px solid var(--line);padding:5px 7px;text-align:center;vertical-align:middle}}
th{{background:#eef2f8;font-weight:700;font-size:11px}}
td.mk{{text-align:left;font-weight:700;color:var(--acc);white-space:nowrap;background:#fafbfd}}
td.ns{{color:#98a1af;background:#fbfcfe}} td.na{{color:#c3c9d4}}
td.prim{{outline:2px solid #5b3fa0;outline-offset:-2px}}
td .nn{{display:block;font-size:8px;color:#9aa2ae}}
.mh{{font-size:8px;color:#889;display:block;font-weight:400}}
tr.rh td{{background:#f0f3f9;text-align:left;font-weight:800;color:var(--acc);font-size:11px}}
.legend{{display:flex;gap:14px;flex-wrap:wrap;font-size:11px;color:#444;margin:8px 0}}
.sw{{width:15px;height:11px;border-radius:3px;display:inline-block;vertical-align:middle;margin-right:4px}}
.foot{{color:var(--mut);font-size:11px;margin-top:18px;border-top:1px solid var(--line);padding-top:9px}}
code{{background:#eef2f8;padding:1px 4px;border-radius:4px;font-size:10.5px}}
</style></head><body><div class="wrap">
<h1>Figure 5（4列）— 横断 / 縦断raw / 縦断adj-A / 縦断adj-B</h1>
<div class="sub">各マーカー×アウトカムを4列で：pathology level との同時相関（横断）＋将来slope 予測（縦断 raw→A→B）／ Fisher-z 偏相関 95%CI ／ ADNI ／ {now}</div>
<span class="badge">EXPLORATORY</span><span class="badge">横断+縦断3補正</span>

<div class="rule"><b>4列の意味.</b>
<b>横断</b>＝marker と <b>baseline の pathology level</b>（A=amyloid/T1=p-tau217/T2=tau-PET/N=海馬）の同時相関（＝文献の方向を再現するか）｜
<b>縦断 raw</b>＝marker→将来slope・無補正｜<b>縦断 adj-A</b>＝+age/sex/APOE4（Huang 2024 Model-1 型・upstream 検定。baseline も下流も入れない）｜<b>縦断 adj-B</b>＝+baseline outcome+上流ATN（utility）。
<b>2ブロックで primary 列を固定</b>：画像8種→縦断A（baseline amyloid は<b>媒介</b>＝入れない）／血漿2種＋α-syn SAA(S)→縦断B（baseline amyloid は<b>交絡</b>＝入れる）＝<span style="outline:2px solid #5b3fa0;padding:0 3px">紫枠</span>。
<b>塗り＝Fisher-z 95%CI が0除外</b>、<b>†＝BH-FDR（縦断A・B 内 各40セル）</b>、太字＝|r|≥0.10、°＝N&lt;250。</div>

{subtables}

<div class="legend">
  <span><span class="sw" style="background:rgba(37,99,175,.55)"></span>有意・負</span>
  <span><span class="sw" style="background:rgba(192,86,33,.55)"></span>有意・正</span>
  <span><span class="sw" style="background:#fbfcfe;border:1px solid #ddd"></span>n.s.</span>
  <span><span class="sw" style="outline:2px solid #5b3fa0;background:#fff"></span>primary</span>
  <span><b>†</b>=FDR ／ <b>太字</b>=|r|≥0.10 ／ <b>°</b>=N&lt;250 ／ <b>‡</b>=reversal — not interpreted</span>
</div>

<div class="rule" style="background:#f8fafc;border-color:#c9d2e0"><b>DTI-ALPS の読み（あなたの指摘の反映）.</b>
<b>横断（→A）は有意</b>（baseline amyloid と −0.069・両手法・p=0.008＝Zhang/Kamagata の方向を弱く再現）だが、<b>縦断 raw は境界</b>（Fisher n.s. p≈0.065／bootstrap 有意）、<b>adj-A/B で n.s.</b>。＝<b>「同時相関はあるが将来 amyloid 蓄積の予測（upstream）は支持されない」</b>。横断列でその有意性を隠さず提示。</div>

<div class="rule" style="background:#eef7f1;border-color:#cfe7d9;color:#1a5a37"><b>✔ データ更新.</b> ① <b>CSF-BOLD (slow-TR)</b> は生データ（<code>csfbold_slow/adni_slow_enriched_per_subject.csv</code>・cpl_fz・515件）から直接 join して解析に復帰（v1.3 再生成で脱落した列の暫定復旧。fast/slow は別TR＝プールせず別行）。恒久統合は handoff 参照。② <b>ChP</b> は精度向上のため <b>chp_icvnorm_qc（ICV正規化・chp_qc_pass==1 に限定）</b> を使用（旧 chp_ml＋粗QC から改善）。</div>
<div class="foot">Huang 2024 (PMID 38501315) の upstream 検証＝縦断 adj-A 型（age/sex/education/APOE のみ）で ALPS→将来amyloid β=−0.17・かつ amyloid→将来ALPS 非有意の方向非対称。本図は横断（同時）と縦断3補正を並置し、raw と adjusted の対比を示す。単一 primary=Fisher-z（Codex 指摘の dual-CI 非整合を回避）。数値は当ターン解析出力。FORK/NOT-for-paper。</div>
</div></body></html>'''
OUTP=BASE+'output/articles/paper1_atn_figs/fig5_4col.html'
open(OUTP,'w',encoding='utf-8').write(HTML)
print('\nwrote',OUTP)
# ---- PNG (2x2 panels A/T1/T2/N; each markers x 4 models heatmap) for main-text Figure ----
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'DejaVu Sans'})
CL_EN={'Xsec':'X-sec','Lraw':'long raw','A':'long adjA','B':'long adjB'}
fig,axes=plt.subplots(2,2,figsize=(13.8,11.2)); fig.subplots_adjust(left=0.14,right=0.985,top=0.845,bottom=0.05,hspace=0.33,wspace=0.30)
for pi,(oid,ocol,olab,obase,bset) in enumerate(OUT):
    ax=axes[pi//2][pi%2]; nrow=len(MARK); ncol=len(COLS)
    for i,(mlab,mcol,role) in enumerate(MARK):
        y=nrow-1-i
        for j,mod in enumerate(COLS):
            c=cells[(mlab,oid,mod)]
            if c is None:
                ax.add_patch(Rectangle((j,y),1,1,facecolor='#f0f0f0',edgecolor='white',lw=1.4)); continue
            r=c['r']; s=sig(c); fd=fdr(mlab,oid,mod); inten=min(abs(r)/0.30,1.0)
            fc=(plt.cm.Blues(0.28+0.55*inten) if r<0 else plt.cm.Oranges(0.26+0.55*inten)) if s else '#fafbfd'
            ax.add_patch(Rectangle((j,y),1,1,facecolor=fc,edgecolor='white',lw=1.4))
            dark=s and inten>0.6; tcol='white' if dark else ('#8a929e' if not s else '#1a1f2b')
            wt='bold' if (s and abs(r)>=0.10) else 'normal'
            _rev='‡' if (LBLKEY[mlab]=='csfbold_fast' and oid=='A' and mod in ('A','B')) else ''   # §7d reversal marker
            ax.text(j+0.5,y+0.60,('%+.2f'%r)+('†' if fd else '')+_rev,ha='center',va='center',fontsize=9.4,fontweight=wt,color=tcol)
            ax.text(j+0.5,y+0.26,'N%d%s'%(c['n'],'°' if c['n']<250 else ''),ha='center',va='center',fontsize=6.4,color=('#e8eefc' if dark else '#77808c'))
    # 2ブロック: imaging(group=img)→primary=adjA ／ plasma+S copathology(saa)→primary=adjB。列単位の紫枠に統一（行ごとに動かさない）
    imgy=[nrow-1-i for i,(_,_,rr) in enumerate(MARK) if rr=='img']
    ply=[nrow-1-i for i,(_,_,rr) in enumerate(MARK) if rr in ('plasma','saa')]
    jA=COLS.index('A'); jB=COLS.index('B')
    ax.add_patch(Rectangle((jA+0.02,min(imgy)+0.02),0.96,(max(imgy)+1-min(imgy))-0.04,facecolor='#8a6be0',alpha=0.08,edgecolor='#7c5cd6',lw=2.6,zorder=6))
    ax.add_patch(Rectangle((jB+0.02,min(ply)+0.02),0.96,(max(ply)+1-min(ply))-0.04,facecolor='#8a6be0',alpha=0.08,edgecolor='#7c5cd6',lw=2.6,zorder=6))
    ysep=max(ply)+1
    ax.plot([-0.02,ncol+0.02],[ysep,ysep],color='#b9a4ec',lw=1.7,zorder=7,clip_on=False)
    ax.text(ncol+0.08,(min(imgy)+max(imgy)+1)/2,'imaging → adjA',rotation=270,va='center',ha='center',fontsize=7.4,color='#6941c6',fontweight='bold',clip_on=False)
    ax.text(ncol+0.08,(min(ply)+max(ply)+1)/2,'plasma → adjB',rotation=270,va='center',ha='center',fontsize=7.4,color='#6941c6',fontweight='bold',clip_on=False)
    ax.set_xlim(0,ncol); ax.set_ylim(0,nrow)
    ax.set_xticks([j+0.5 for j in range(ncol)]); ax.set_xticklabels([CL_EN[m] for m in COLS],fontsize=8.8)
    ax.xaxis.tick_top(); ax.set_yticks([nrow-1-i+0.5 for i in range(nrow)]); ax.set_yticklabels([m[0] for m in MARK],fontsize=8.9)
    for tl,(_,_,rr) in zip(ax.get_yticklabels(),MARK): tl.set_color(C.COLORS['saa'] if rr=='saa' else '#6941c6' if rr=='plasma' else '#25324f')   # §7a α-syn amber
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title('→ %s'%olab,fontsize=12,fontweight='bold',pad=22,loc='left',color='#25324f')
fig.suptitle('Prospective association (ADNI, exploratory): baseline markers vs subsequent change in A / T1 / T2 / N',x=0.14,y=0.965,ha='left',fontsize=12.8,fontweight='bold')
fig.text(0.14,0.930,'All outcomes oriented +r = disease-consistent (A/T1/T2 = more accumulation;  N = more atrophy = negated hippocampal volume/slope).   Cols: X-sec | long raw → adjA → adjB.',fontsize=7.6,color='#b1420a')
fig.text(0.14,0.913,'imaging (top 8) → adjA  [baseline amyloid = MEDIATOR, do NOT adjust];   plasma + S copathology (bottom 3) → adjB  [baseline amyloid = CONFOUNDER, adjust].   fill = 95%CI excl 0; † BH-FDR; ° N<250.',fontsize=7.6,color='#555')
fig.text(0.14,0.02,'‡ reversal — not interpreted (CSF-BOLD fast → future amyloid A).   α-syn SAA (S, amber) = CSF-derived S copathology, shown apart from plasma GFAP/NfL.',fontsize=7.4,color='#6b4f00')   # §7d/§7a
pA=BASE+'output/articles/paper1_atn_figs/F_upstream_4col_adni.png'; plt.savefig(pA,dpi=200,facecolor='white'); print('saved PNG',pA)
