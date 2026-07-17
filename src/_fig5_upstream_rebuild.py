# -*- coding: utf-8 -*-
# Figure 5 REBUILD: upstream screen with (1) OUTCOME-SPECIFIC adjustment, (2) crosses-0 = significant (user rule),
# (3) magnitude shown, (4) BH-FDR across the whole screen, (5) EXPLORATORY label, (6) DTI-ALPS raw-vs-adjusted honesty.
# p = deterministic Fisher-z two-sided; CI = Fisher-z 95%. Emits JSON + HTML. ADNI.
import csv, math, datetime, io, sys, json, html
import numpy as np
import _fig_config as C   # single source: marker order/label/colour/group + FDR note. numeric path kept local (byte-identical values).
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')
BASE='./'
LT=BASE+'output/pvs_fw_research/stats/frozen_v1.5/pvs_fw_clinical_linked_v1.5_FINAL.csv'  # v1.5 = v1.2 + expanded UPENN plasma(1055) + a-syn SAA + autopsy Lewy (Phase-0 re-analysis)
UP=BASE+'output/pvs_fw_research/UPENN_PLASMA_FUJIREBIO_QUANTERIX_12Jul2026.csv'
R=[x for x in csv.DictReader(open(LT,encoding='utf-8-sig')) if (x.get('cohort') or '').strip()=='ADNI']
# CSF-BOLD slow: frozen v1.2/v1.3 have NO slow column -> join from enriched per-subject file (same source Figure 3 uses).
def _load_cpl(fn):
    d={}
    for rr in csv.DictReader(open(BASE+'output/pvs_fw_research/stats/'+fn,encoding='utf-8-sig')):
        s=(rr.get('subject_id') or '').strip().replace('sub-',''); v=(rr.get('cpl_fz') or '').strip()
        if v not in ('','nan','NA'): d[s]=v
    return d
_slow=_load_cpl('csfbold_slow/adni_slow_enriched_per_subject.csv')
for r in R: r['csfbold_slow_coupling_fz']=_slow.get((r.get('subj') or '').strip(),'')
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
rng=np.random.RandomState(101)
def partial(a,b,ctrl,nb=3000):
    A=np.array([f(x,a) for x in R]);B=np.array([f(x,b) for x in R]);C=[np.array([f(x,c) for x in R]) for c in ctrl]
    m=~np.isnan(A)&~np.isnan(B)
    for c in C:m&=~np.isnan(c)
    A,B=A[m],B[m];C=[c[m] for c in C];n=len(A);k=len(ctrl)
    if n-k-3<3: return None
    e=np.corrcoef(resid(A,C),resid(B,C))[0,1]
    se=1.0/math.sqrt(n-k-3); z=math.atanh(max(min(e,0.999),-0.999))
    flo,fhi=math.tanh(z-1.96*se),math.tanh(z+1.96*se)          # deterministic Fisher-z 95%CI
    pf=2*(1-Phi(abs(z)/se))
    def pc(i): return np.corrcoef(resid(A[i],[c[i] for c in C]),resid(B[i],[c[i] for c in C]))[0,1]
    bs=np.array([pc(rng.choice(n,n,True)) for _ in range(nb)]); bs=bs[~np.isnan(bs)]
    blo,bhi=np.percentile(bs,2.5),np.percentile(bs,97.5)       # participant bootstrap 95%CI (paper-standard)
    pb=2*min((np.sum(bs>=0)+1)/(len(bs)+1),(np.sum(bs<=0)+1)/(len(bs)+1))
    fex=(flo>0 or fhi<0); bex=(blo>0 or bhi<0)
    status='sig' if (fex and bex) else ('border' if (fex or bex) else 'ns')   # BOTH exclude 0 -> significant
    return dict(r=e,flo=flo,fhi=fhi,pf=pf,blo=blo,bhi=bhi,pb=pb,p=max(pf,pb),status=status,n=n,k=k,
                lo=blo,hi=bhi)   # lo/hi = bootstrap (paper-standard CI)
DEMO=['age','sex','apoe4']
OUT=[('A','abeta_centiloid_slope','amyloid (A)',       DEMO+['abeta_centiloid']),
     ('T1','plasma_ptau217_slope','p-tau217 (T1)',      DEMO+['abeta_centiloid','plasma_ptau217']),
     ('T2','tau_meta_suvr_slope','tau-PET (T2)',        DEMO+['abeta_centiloid','plasma_ptau217','tau_meta_suvr']),
     ('N','ss_hippo_ml_slope','atrophy (N)',            DEMO+['abeta_centiloid','plasma_ptau217','tau_meta_suvr','ss_hippo_icvnorm','ss_cortex_icvnorm'])]
# markers: order / display label / colour / group come from _fig_config (C.ORDER_UPSTREAM = single source).
# data column stays local so the numbers are byte-identical: wmh -> f('wmh_log')=log(wmh_ml+1); all else = C.col(key).
MCOL={k:C.col(k) for k in C.ORDER_UPSTREAM}; MCOL['wmh']='wmh_log'
MARK=[(C.label(k),MCOL[k]) for k in C.ORDER_UPSTREAM]     # (display label, data col)  -- display label = C.label (α-syn = Greek, §7b)
LBLKEY={C.label(k):k for k in C.ORDER_UPSTREAM}           # display label -> config key (colour/group/reversal lookups)
ASCIIKEY={C.label('asyn'):'a-syn SAA (S)'}               # JSON key stays ASCII (consumer _fig_concept_replace_add.py expects it)
# Orient EVERY outcome as disease-progression (higher = worse). A/T1/T2 = accumulation slopes (rise with disease).
# N = ss_hippo_ml_slope = hippocampal VOLUME slope (FALLS with disease) -> negate so positive r = disease-consistent
# across all four columns (removes the apparent "reversed sign" in the N column).
POL={'A':1,'T1':1,'T2':1,'N':-1}
cells={}
for oid,ocol,olab,adj in OUT:
    for mlab,mcol in MARK:
        c=partial(mcol,ocol,adj)
        if c and POL[oid]<0:
            c['r']=-c['r']; c['flo'],c['fhi']=-c['fhi'],-c['flo']
            c['blo'],c['bhi']=-c['bhi'],-c['blo']; c['lo'],c['hi']=-c['hi'],-c['lo']
        cells[(mlab,oid)]=c
# BH-FDR across all cells with a p
flat=[(key,c['p']) for key,c in cells.items() if c]
flat.sort(key=lambda t:t[1]); mtot=len(flat); q={}
prev=1.0
for i in range(mtot-1,-1,-1):
    key,p=flat[i]; val=min(prev, p*mtot/(i+1)); q[key]=val; prev=val
for key in cells:
    if cells[key]: cells[key]['q']=q.get(key,1.0)
# DTI-ALPS raw (unadjusted) special, cross-sectional and longitudinal
alps_raw_cs=partial('alps_mean','abeta_centiloid',[])
alps_raw_lg=partial('alps_mean','abeta_centiloid_slope',[])
# ---- print table ----
print('%-16s'%'marker', *['%-16s'%o[0] for o in OUT])
for mlab,_ in MARK:
    row=['%-16s'%mlab]
    for oid,_,_,_ in OUT:
        c=cells[(mlab,oid)]
        if not c: row.append('%-16s'%'NA'); continue
        sig={'sig':'*','border':'~','ns':' '}[c['status']]; fdr='+' if c.get('q',1)<0.05 else ' '
        row.append('%-16s'%('%+.3f%s%s N%d'%(c['r'],sig,fdr,c['n'])))
    print(*row)
# ---- build HTML ----
def esc(s): return html.escape(str(s))
def cellhtml(c,rev=False):
    if not c: return '<td class="na">—</td>'
    r=c['r']; st=c['status']; fdr=c.get('q',1)<0.05; big=abs(r)>=0.10; small_n=c['n']<250
    inten=min(abs(r)/0.30,1.0)
    style='';cls='ns'
    if st=='sig':
        cls='neg' if r<0 else 'pos'; base=(37,99,175) if r<0 else (192,86,33)
        style='background:rgba(%d,%d,%d,%.2f);'%(base[0],base[1],base[2],0.14+0.5*inten)
    elif st=='border':
        cls='bd'; base=(37,99,175) if r<0 else (192,86,33)
        style='background:repeating-linear-gradient(45deg,rgba(%d,%d,%d,.10),rgba(%d,%d,%d,.10) 4px,#fff 4px,#fff 8px);'%(base*2)
    star='<b>†</b>' if fdr else ''
    rtxt=(('<b>%+.2f</b>' if big else '%+.2f')%r)+('‡' if rev else '')   # §7d reversal marker
    nmark='°' if small_n else ''
    return '<td class="%s" style="%s" title="r=%+.3f Fisher[%+.3f,%+.3f] boot[%+.3f,%+.3f] p=%.4f q=%.3f N=%d [%s]">%s%s<span class="nn">N%d%s</span></td>'%(
        cls,style,r,c['flo'],c['fhi'],c['blo'],c['bhi'],c['p'],c.get('q',1),c['n'],st,rtxt,star,c['n'],nmark)
head='<tr><th>marker</th>'+''.join('<th>→ future %s</th>'%esc(o[2]) for o in OUT)+'</tr>'   # §7c neutral outcome names
body=''
for mlab,_ in MARK:
    _amber=' style="color:%s"'%C.COLORS['saa'] if C.group(LBLKEY[mlab])=='saa' else ''   # §7a α-syn amber label
    body+='<tr><td class="mk"%s>%s</td>'%(_amber,esc(mlab))+''.join(
        cellhtml(cells[(mlab,o[0])], LBLKEY[mlab]=='csfbold_fast' and o[0]=='A') for o in OUT)+'</tr>'
# significant / borderline cells (p<0.05)
sur=[]
for (mlab,oid),c in cells.items():
    if c and c['status'] in ('sig','border'):
        sur.append((oid,mlab,c))
order={'A':0,'T1':1,'T2':2,'N':3}
sur.sort(key=lambda t:({'sig':0,'border':1}[t[2]['status']],order[t[0]],-abs(t[2]['r'])))
survrows=''
# §7c: neutral association notes only (no causal/mechanistic arrows on a correlation). CSF-BOLD fast|A = reversal (§7d).
note={'CSF-BOLD fast|A':'‡ reversal — not interpreted','plasma GFAP|A':'GFAP ↔ future amyloid（分野整合・非因果）',
      'plasma NfL|A':'NfL ↔ future amyloid（探索・非因果）','Choroid plexus|N':'ChP ↔ future atrophy（探索・非因果）',
      'plasma NfL|T1':'NfL ↔ early tau（探索・非因果）','CSF-BOLD slow|T1':'slow-TR（小N・探索）'}
for oid,mlab,c in sur:
    stt='<b style="color:#1a7f4b">有意(両CI)</b>' if c['status']=='sig' else '<b style="color:#b7791f">境界(手法不一致)</b>'
    big='中〜大' if abs(c['r'])>=0.10 else '有意だが小(|r|&lt;0.10)'
    fdr='<b style="color:#1a7f4b">✔</b>' if c.get('q',1)<0.05 else '—'
    _ml=('<b style="color:%s">%s</b>'%(C.COLORS['saa'],esc(mlab))) if C.group(LBLKEY[mlab])=='saa' else '<b>%s</b>'%esc(mlab)   # §7a α-syn amber
    survrows+='<tr><td>%s</td><td>%s</td><td>%s</td><td>%+.3f</td><td>F[%+.3f,%+.3f]</td><td>b[%+.3f,%+.3f]</td><td>%s</td><td>%d</td><td>%s</td><td style="font-size:10.5px">%s</td></tr>'%(
        oid,_ml,stt,c['r'],c['flo'],c['fhi'],c['blo'],c['bhi'],fdr,c['n'],big,note.get('%s|%s'%(mlab,oid),''))
now=datetime.date.today().isoformat()
HTML=f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Figure 5（改訂）— 上流スクリーン（outcome-specific・0跨ぎ=有意・FDR・探索的）</title>
<style>
:root{{--ink:#1a1f2b;--mut:#5b6472;--line:#e3e7ee;--bg:#f6f8fb;--card:#fff;--acc:#25324f}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",system-ui,"Yu Gothic",Meiryo,sans-serif;line-height:1.7;word-break:auto-phrase}}
.wrap{{max-width:1080px;margin:0 auto;padding:24px 20px 70px}}
h1{{font-size:21px;margin:0 0 4px}} h2{{font-size:16.5px;margin:26px 0 10px;padding-bottom:5px;border-bottom:2px solid var(--acc)}}
.sub{{color:var(--mut);font-size:12.5px;margin-bottom:12px}}
.badge{{display:inline-block;font-size:11px;font-weight:800;padding:3px 9px;border-radius:20px;background:#efe7fb;color:#5b3fa0;margin-right:6px}}
.rule{{background:#eef4fd;border-left:4px solid #1f6feb;border-radius:8px;padding:11px 15px;font-size:12.5px;margin:12px 0}}
table{{border-collapse:collapse;width:100%;font-size:12px}}
th,td{{border:1px solid var(--line);padding:6px 8px;text-align:center;vertical-align:middle}}
th{{background:#eef2f8;font-weight:700}}
td.mk{{text-align:left;font-weight:700;color:var(--acc);white-space:nowrap;background:#fafbfd}}
td.ns{{color:#8a93a3;background:#fbfcfe}} td.na{{color:#c3c9d4}}
td .nn{{display:block;font-size:9px;color:#8a93a3;font-weight:400}}
.matrix td{{font-size:13px}}
.legend{{display:flex;gap:14px;flex-wrap:wrap;font-size:11.5px;color:#444;margin:8px 0}}
.legend span{{display:inline-flex;align-items:center;gap:5px}}
.sw{{width:16px;height:12px;border-radius:3px;display:inline-block}}
.callout{{background:#fff8ec;border:1px solid #f0d9a8;border-radius:9px;padding:12px 15px;margin:14px 0;font-size:12.5px}}
.callout b{{color:#8a5a00}}
.foot{{color:var(--mut);font-size:11.5px;margin-top:22px;border-top:1px solid var(--line);padding-top:10px}}
code{{background:#eef2f8;padding:1px 5px;border-radius:4px;font-size:11px}}
</style></head><body><div class="wrap">
<h1>Figure 5（改訂）— 上流スクリーン：各マーカーは A / T1 / T2 / N の上流か</h1>
<div class="sub">outcome-specific 補正（各アウトカムの<b>上流因子のみ</b>補正）／ 偏相関 r・Fisher-z 95%CI・two-sided p・BH-FDR ／ ADNI ／ {now}</div>
<span class="badge">EXPLORATORY（探索的スクリーン）</span><span class="badge">crosses-0 = significant</span><span class="badge">FDR annotated</span>
<div class="sub" style="color:#6b4f00;font-weight:700">{C.LABELS['fdr_note']}　｜　‡ = reversal — not interpreted (CSF-BOLD fast → future A)</div>

<div class="rule"><b>判定規則（合意）.</b> ①<b>95%CI が 0 を跨がない＝有意</b>（塗り）。頑健性のため <b>Fisher-z と bootstrap の両CI</b>で判定：<b>両方0除外=有意</b>／<b>片方のみ=境界（斜線・小Nで分布が歪む）</b>。②<b>magnitude を併記</b>（|r|≥0.10＝太字＝中〜大 ／ |r|&lt;0.10＝有意だが小）。③<b>多重比較</b>：40セルに BH-FDR、q&lt;0.05 は <b>†</b>。④これは<b>探索的スクリーン</b>（見出しの「ATNを超えて足さない」は別途 equivalence/TOST=Fig 2）。⑤<b>°</b>＝N&lt;250（低精度）。補正：A=age/sex/APOE4+baseline A｜T1=+A,T1｜T2=+A,T1,T2｜N=+完全ATN,baseline N。⑥<b>全アウトカムを「疾患進行＝正」に統一</b>：A/T1/T2 は蓄積スロープ（疾患で増加）、<b>N は海馬<b>体積</b>スロープ（疾患で<b>減少</b>）のため符号反転＝atrophy rate 化</b>。これで N 列の見かけの符号反転を解消し、+r=disease-consistent が全列共通（例：GFAP→A +0.14 も ChP→N +0.14 も同じ「疾患を予測」＝橙）。</div>

<h2>上流スクリーン行列（marker × アウトカム）</h2>
<div class="matrix"><table>{head}{body}</table></div>
<div class="legend">
  <span><span class="sw" style="background:rgba(37,99,175,.5)"></span>有意・負</span>
  <span><span class="sw" style="background:rgba(192,86,33,.5)"></span>有意・正</span>
  <span><span class="sw" style="background:repeating-linear-gradient(45deg,rgba(37,99,175,.15),rgba(37,99,175,.15) 3px,#fff 3px,#fff 6px);border:1px solid #cdd"></span>境界（手法不一致）</span>
  <span><span class="sw" style="background:#fbfcfe;border:1px solid #ddd"></span>n.s.（0を跨ぐ）</span>
  <span><b>太字</b>=|r|≥0.10 ／ <b>†</b>=FDR ／ <b>°</b>=N&lt;250</span>
</div>

<div class="callout">
<b>DTI-ALPS → A の正直な扱い（境界例）.</b>
無補正では：<b>横断 raw</b> r={alps_raw_cs['r']:+.3f} Fisher[{alps_raw_cs['flo']:+.3f},{alps_raw_cs['fhi']:+.3f}] boot[{alps_raw_cs['blo']:+.3f},{alps_raw_cs['bhi']:+.3f}]（<b>{('両CIとも0除外＝有意' if alps_raw_cs['status']=='sig' else '境界')}</b>）／<b>縦断 raw</b> r={alps_raw_lg['r']:+.3f} Fisher[{alps_raw_lg['flo']:+.3f},{alps_raw_lg['fhi']:+.3f}] boot[{alps_raw_lg['blo']:+.3f},{alps_raw_lg['bhi']:+.3f}]（<b>{('境界＝手法不一致' if alps_raw_lg['status']=='border' else alps_raw_lg['status'])}</b>）。
<b>ただし |r|≈0.07（小）</b>で、<b>上流因子として必須の baseline amyloid 補正を入れると 0 を跨ぐ→ n.s.</b>（行列の A 列＝補正後）。＝SESOI で隠したのではなく、<b>正しい上流検定で消える弱信号</b>。Zhang の横断 −0.31 の約1/5。
</div>

<h2>有意（0を跨がない）／境界セルの詳細</h2>
<table>
<tr><th>out</th><th>marker</th><th>判定</th><th>r</th><th>Fisher-z CI</th><th>bootstrap CI</th><th>FDR†</th><th>N</th><th>magnitude</th><th>メモ（探索・非因果）</th></tr>
{survrows}
</table>
<div class="sub" style="margin-top:6px"><b>有意(両CI)</b>＝Fisher-z と bootstrap の両方が 0 を除外／<b>境界</b>＝片方のみ除外（小Nで分布が歪む＝要注意）。</div>
<div class="sub" style="margin-top:8px">※ これは相関スクリーンであり因果・上流性を主張しない（§7c）。T1・T2（tau系）と有意に相関するマーカーは（NfL→T2 の小効果を除き）無し。将来A（amyloid）と相関＝GFAP・NfL（正）／CSF-BOLD fast（負・‡reversal＝非解釈, §7d）、将来N（atrophy）と相関＝ChP。glymphatic-flow 画像（ALPS・PVS）は将来Aと相関しない（探索的・非因果）。</div>

<div class="foot">
<b>探索的スクリーンの読み方.</b> 有意＝「0を跨がない」を採用（標準 NHST）。ただし①40セルの探索なので FDR(†)未達の有意は偽陽性の可能性 ②|r|&lt;0.10 の有意は magnitude が小 ③N&lt;250 セル(°)は低精度。見出しの null（ATNを超えて足さない）の証明は Fig 2 の equivalence(TOST)で別途担保。数値は当ターンの解析出力（記憶からでない）。FORK/NOT-for-paper。
</div>
</div></body></html>'''
OUTP=BASE+'output/articles/paper1_atn_figs/fig5_upstream_rebuilt.html'
open(OUTP,'w',encoding='utf-8').write(HTML)
# ---- matplotlib heatmap PNG for figure_layout.html (English labels; replaces old L3 gradient) ----
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'DejaVu Sans'})
nrows=len(MARK); ncols=len(OUT)
fig,ax=plt.subplots(figsize=(8.4,7.6)); fig.subplots_adjust(left=0.20,right=0.98,top=0.83,bottom=0.13)
for i,(mlab,_) in enumerate(MARK):
    y=nrows-1-i
    for j,(oid,_,olab,_) in enumerate(OUT):
        c=cells[(mlab,oid)]
        if c is None:
            ax.add_patch(Rectangle((j,y),1,1,facecolor='#f0f0f0',edgecolor='white',lw=1.6)); continue
        r=c['r']; st=c['status']; fdr=c.get('q',1)<0.05; inten=min(abs(r)/0.30,1.0)
        if st=='sig':
            fc=plt.cm.Blues(0.30+0.55*inten) if r<0 else plt.cm.Oranges(0.28+0.55*inten)
        elif st=='border':
            fc=(0.15,0.39,0.69,0.16) if r<0 else (0.75,0.34,0.13,0.16)
        else:
            fc='#fafbfd'
        ax.add_patch(Rectangle((j,y),1,1,facecolor=fc,edgecolor='white',lw=1.6,hatch=('////' if st=='border' else None)))
        dark = st=='sig' and inten>0.6
        tcol='white' if dark else ('#7a828e' if st=='ns' else '#1a1f2b')
        wt='bold' if (st=='sig' and abs(r)>=0.10) else 'normal'
        _rev='‡' if (LBLKEY[mlab]=='csfbold_fast' and oid=='A') else ''   # §7d reversal marker
        ax.text(j+0.5,y+0.60,('%+.2f'%r)+('†' if fdr else '')+_rev,ha='center',va='center',fontsize=11.5,fontweight=wt,color=tcol)
        ax.text(j+0.5,y+0.27,'N%d%s'%(c['n'],'°' if c['n']<250 else ''),ha='center',va='center',fontsize=7.2,color=('#e8eefc' if dark else '#6b7280'))
ax.set_xlim(0,ncols); ax.set_ylim(0,nrows)
ax.set_xticks([j+0.5 for j in range(ncols)]); ax.set_xticklabels(['→ future\n'+o[2] for o in OUT],fontsize=9.6,fontweight='bold')   # §7c neutral outcome names (2-line to avoid overlap)
ax.xaxis.tick_top(); ax.xaxis.set_label_position('top')
ax.set_yticks([nrows-1-i+0.5 for i in range(nrows)]); ax.set_yticklabels([m[0] for m in MARK],fontsize=10.5)
for tl,(mlab,_) in zip(ax.get_yticklabels(),MARK):
    if C.group(LBLKEY[mlab])=='saa': tl.set_color(C.COLORS['saa'])   # §7a α-syn amber label
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
fig.suptitle('Prospective screen: baseline marker vs future change in A / T1 / T2 / N',
             x=0.02,y=0.965,ha='left',fontsize=12.5,fontweight='bold')
fig.text(0.02,0.920,'All four outcomes oriented so +r = disease-consistent (A/T1/T2 = more accumulation;  N = more atrophy = negated hippocampal-volume slope).',fontsize=7.6,color='#b1420a')
fig.text(0.02,0.895,'Outcome-specific adjustment (antecedents only);  partial r;  fill = 95%CI excludes 0 (both Fisher-z & bootstrap);  hatched = borderline;  † = FDR q<0.05;  ° = N<250.',fontsize=7.6,color='#555')
leg=[Line2D([0],[0],marker='s',color='w',mfc=plt.cm.Blues(0.7),ms=12,label='significant −'),
     Line2D([0],[0],marker='s',color='w',mfc=plt.cm.Oranges(0.7),ms=12,label='significant +'),
     Line2D([0],[0],marker='s',color='w',mfc=(0.15,0.39,0.69,0.16),ms=12,label='borderline'),
     Line2D([0],[0],marker='s',color='w',mfc='#fafbfd',mec='#ddd',ms=12,label='n.s. (crosses 0)')]
ax.legend(handles=leg,loc='upper center',bbox_to_anchor=(0.5,-0.04),ncol=4,fontsize=8.4,frameon=False)
fig.text(0.5,0.012,'‡ reversal — not interpreted (CSF-BOLD fast → future A).   '+C.LABELS['fdr_note'],ha='center',fontsize=7.4,color='#6b4f00')   # §7d/§7e
PNG=BASE+'output/articles/paper1_atn_figs/F_atn4_upstream.png'
plt.savefig(PNG,dpi=200,facecolor='white'); print('saved PNG',PNG)
json.dump({str((ASCIIKEY.get(k[0],k[0]),k[1])):v for k,v in cells.items()},open(BASE+'output/pvs_fw_research/paper1_figs/fig5_rebuilt_values.json','w',encoding='utf-8'),ensure_ascii=False,indent=1,default=str)   # JSON key stays ASCII (α-syn -> a-syn) for consumers
print('\nwrote',OUTP)
nsig=sum(1 for _,_,c in sur if c['status']=='sig'); nbd=sum(1 for _,_,c in sur if c['status']=='border')
print('significant (both CI):',nsig,' borderline:',nbd,' FDR q<0.05:',sum(1 for _,_,c in sur if c.get('q',1)<0.05))
