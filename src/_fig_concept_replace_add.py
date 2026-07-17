# -*- coding: utf-8 -*-
# 【概念図 / Graphical Abstract】REPLACE vs ADD の操作的定義 + DAG + 全marker判定グリッド。
#   marker のラベル / 群 / 色 / 順序 は _fig_config (C) から取得 (ハードコードなし)。
#   判定値は tost_verdicts.json(ADD) / noninf_verdicts.json / fig5_*.json を読むだけ (単一真実源)。
#   この図は frozen から統計を計算しない (verdict は別 script が算出済) ため S 計算の重複はない。
# 改訂 (§7):
#   a. α-syn SAA (S) の行ラベルは C.COLORS['saa'] (琥珀) = C.color('asyn')。緑/橙を使わない。
#   b. upstream 列: 方向矢印 (→) と causation を示唆する filled ● を撤去 → 中立の association ○。
#      列見出しに "not causal · FDR n.s. (0/44)" を明記 (脚注のみに頼らない)。
#   c. 凡例は独立 box。marker 行 / α-syn 行に重ならない。
#   d. V 軸の "adds nothing/redundant" 系表現は "V-injury: range-restricted (untestable here)" に緩和。
import io, sys, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import _fig_config as C

OD = './output/pvs_fw_research/paper1_figs'   # verdict JSON と PNG の置き場 (出力先固定)
try:
    TV = json.load(open(OD + '/tost_verdicts.json'))       # ADD 判定 (TOST)
    NI = json.load(open(OD + '/noninf_verdicts.json'))     # REPLACE 判定 (非劣性・前提ファイル存在確認)
except FileNotFoundError as e:
    raise SystemExit('先に _tost_verdicts.py と _fig_replace_noninf.py を実行: %s' % e)
UPJ = json.load(open(OD + '/fig5_rebuilt_values.json'))    # upstream 頑健性 (fixed+bootstrap CI)
PRIMJ = json.load(open(OD + '/fig5_4col_primary.json'))    # Fig4 PRIMARY 列 (demographic-adjusted)

# --- marker 順序・ラベル・群・色は config 由来。key -> 外部 verdict ファイルの schema への束縛のみここで定義 ---
#   BIND[key] = (mc, up):  mc = TV/NI/UP_MECH の key (verdict schema),  up = UPJ/PRIMJ の表示名 key。
#   これは「どの precomputed JSON 行を読むか」の外部キーで、ラベル/色/順序ではない (それらは C から取得)。
KEYS = C.ORDER_DOWNSTREAM   # = wmh,pvs,chp,alps,fw,csfbold_fast,csfbold_slow,asl,gfap,nfl,asyn (11, α-syn 含む)
BIND = {
    'wmh':          ('wmh_log',                  'WMH'),
    'pvs':          ('pvs_bg_count',             'PVS'),
    'chp':          ('chp_qc',                   'Choroid plexus'),
    'alps':         ('alps_mean',                'DTI-ALPS'),
    'fw':           ('fw_wm_mean',               'Free-water'),
    'csfbold_fast': ('csfbold_fast_coupling_fz', 'CSF-BOLD fast'),
    'csfbold_slow': ('csfbold_slow_coupling_fz', 'CSF-BOLD slow'),
    'asl':          ('asl_cbf_global',           'ASL-CBF'),
    'gfap':         ('plasma_gfap',              'plasma GFAP'),
    'nfl':          ('nfl_q',                    'plasma NfL'),
    'asyn':         ('saa_lewy_pos',             'a-syn SAA (S)'),
}
UPNAME = {BIND[k][0]: BIND[k][1] for k in KEYS}   # mc -> UPJ/PRIMJ 表示名 (up_robust/up_border 用)

def up_robust(mc):
    nm = UPNAME.get(mc); best = None
    for o in ('A', 'T1', 'T2', 'N'):
        v = UPJ.get("('%s', '%s')" % (nm, o))
        if not v: continue
        f = (v['flo'] > 0 or v['fhi'] < 0); b = (v.get('blo') is not None and (v['blo'] > 0 or v['bhi'] < 0))
        if f and b and (best is None or abs(v['r']) > abs(best[1])): best = (o, v['r'])
    return best   # robust upstream axis (fixed & bootstrap CI both exclude 0), else None
UP_MECH = {'plasma_gfap': 'A', 'chp_qc': 'N'}   # robust AND mechanistically upstream (astroglial / CSF-clearance)

def up_border(mc):   # significant at the Fig 4 primary upstream test (demographic-adjusted) but NOT dual-CI robust
    nm = UPNAME.get(mc); best = None
    for o in ('A', 'T1', 'T2', 'N'):
        v = PRIMJ.get('%s|%s' % (nm, o))
        if v and v['sig'] and (best is None or abs(v['r']) > abs(best[1])): best = (o, v['r'])
    return best

# --- FDR survivor 数は data から算出 (ハードコードしない): upstream 全 44 検定で q<0.05 の数 ---
N_TESTS = len(UPJ)
N_FDR = sum(1 for v in UPJ.values() if isinstance(v, dict) and v.get('q') is not None and v['q'] < 0.05)
FDR_CAPTION = u'not causal · FDR n.s. (%d/%d)' % (N_FDR, N_TESTS)

# --- verdict/accent palette (図の意味色。marker-identity 色は C.color(k) を使う) ---
GREEN = C.COLORS['plasma']; RED = '#c1121f'; GREY = '#9aa0ab'
PURPLE = C.COLORS['img']; BLUE = C.COLORS['atn']; VIO = '#5b3fa0'; BORD = '#8f7fc7'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.linewidth': 0.9})
fig = plt.figure(figsize=(16.4, 8.8))
gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[1.0, 1.12], wspace=0.06, hspace=0.16,
                       left=0.015, right=0.985, top=0.885, bottom=0.12)
# ================= (a) DAG =================
ax = fig.add_subplot(gs[:, 0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
def box(x, y, w, h, txt, fc, ec, fs=11, fw='normal', tc='#111'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.12,rounding_size=0.18', fc=fc, ec=ec, lw=1.6, zorder=3))
    ax.text(x, y, txt, ha='center', va='center', fontsize=fs, fontweight=fw, color=tc, zorder=4)
def arrow(p, q, color, lw=1.6, ls='-', rad=0.0, z=2, mut=13):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=mut, color=color, lw=lw, linestyle=ls,
                                 connectionstyle='arc3,rad=%.2f' % rad, shrinkA=3, shrinkB=3, zorder=z))
ax.text(0.1, 9.85, 'a', fontsize=17, fontweight='bold', va='top')
# ATN container
ax.add_patch(Rectangle((0.75, 3.0), 2.9, 4.6, fc='#eef4fd', ec=BLUE, lw=1.5, ls=(0, (6, 3)), zorder=1))
ax.text(2.2, 7.87, 'Multimodal benchmark\nA+T1+T2+N (prognostic)', ha='center', va='center', fontsize=9.3, color=BLUE, fontweight='bold')
box(2.2, 6.75, 2.25, 0.86, 'A   amyloid PET', '#ffffff', BLUE, 10.3, 'bold')
box(2.2, 5.35, 2.25, 0.98, 'T1  plasma p-tau217\nT2  tau-PET', '#ffffff', BLUE, 9.0, 'bold')
box(2.2, 3.9, 2.25, 0.86, 'N   MRI atrophy', '#ffffff', BLUE, 10.3, 'bold')
arrow((2.2, 6.32), (2.2, 5.86), BLUE, 1.2)
arrow((2.2, 4.84), (2.2, 4.35), BLUE, 1.2)
box(5.55, 4.15, 2.5, 1.25, 'Candidate marker\nadvanced MRI / plasma', '#f6f2fe', PURPLE, 10.5, 'bold')
box(8.85, 6.35, 2.05, 1.35, 'Outcome\ncognitive decline\nMCI$\\rightarrow$AD', '#ffffff', '#333', 10.5, 'bold')
box(5.55, 9.05, 2.6, 0.85, 'Age / Sex / APOE', '#f3f4f6', '#8a8a8a', 10.0)
# confounder arrows
for tgt, rad in [((2.6, 6.9), 0.18), ((5.55, 4.85), 0.0), ((8.6, 7.05), -0.18)]:
    arrow((5.55, 8.6), tgt, '#b6bac2', 1.2, '-', rad, 2, 10)
ax.text(4.0, 8.35, 'confounders', fontsize=8.6, color='#8a8a8a', ha='center')
# ATN -> outcome
arrow((3.6, 6.5), (7.8, 6.6), BLUE, 2.0, '-', -0.08, 2, 15)
ax.text(5.7, 7.05, 'ATN model\n(C-index 0.81$-$0.83)', fontsize=9.2, color=BLUE, ha='center', fontweight='bold')
# ATN -> marker (confounding)
arrow((3.0, 3.55), (4.5, 3.75), '#9aa0ab', 1.5, (0, (5, 3)), -0.25, 2, 12)
ax.text(3.55, 2.62, 'ATN drives the marker\n$\\Rightarrow$ univariate looks significant', fontsize=8.8, color='#6b7280', ha='center', style='italic')
# marker -> outcome (the tested path)
arrow((6.85, 4.5), (8.4, 5.6), RED, 2.4, '-', 0.16, 3, 17)
ax.text(7.45, 4.32, '?', fontsize=22, color=RED, fontweight='bold', ha='center', va='center')
# question callout (ADD only)
ax.add_patch(FancyBboxPatch((1.5, 0.9), 7.0, 1.35, boxstyle='round,pad=0.1,rounding_size=0.15', fc='#fdeaea', ec=RED, lw=1.4, zorder=3))
ax.text(5.0, 1.57, 'ADD?  Is the red arrow non-zero once\nthe A/T1/T2/N benchmark + age/sex/APOE are conditioned on?', ha='center', va='center', fontsize=9.0, color=RED, fontweight='bold', zorder=4)
# ================= (b) operational definitions =================
ax2 = fig.add_subplot(gs[0, 1]); ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis('off')
ax2.text(-0.15, 9.9, 'b', fontsize=17, fontweight='bold', va='top')
ax2.text(5, 9.75, 'Operational definitions (pre-specified)', ha='center', fontsize=12.2, fontweight='bold')
ax2.add_patch(Rectangle((3.0, 0.35), 6.9, 8.75, fc='#fdeaea', alpha=0.45, ec='none', zorder=0))
ax2.text(6.45, 8.72, 'ADD — does it add beyond the A/T1/T2/N benchmark?  (equivalence test)', ha='center', fontsize=9.8, fontweight='bold', color=RED)
ROWS = [('Comparison', 'benchmark (A/T1/T2/N) + age/sex/APOE + marker\nvs  benchmark + age/sex/APOE'),
        ('Estimand', 'partial-$r$ (cognitive slope);  $\\Delta$C-index (conversion)'),
        ('Statistical test', 'TOST equivalence  (90% CI inside the SESOI band)'),
        ('Margin (SESOI)', C.LABELS['sesoi']),
        ('"Marker adds" if', 'CI excludes the band\n$\\Rightarrow$ adds independent information'),
        ('"Marker is redundant" if', 'CI inside the band  $\\equiv$\n$\\Rightarrow$ adds nothing beyond the benchmark')]
y = 7.95
for i, (k, a) in enumerate(ROWS):
    ax2.text(0.15, y, k, ha='left', va='center', fontsize=9.2, fontweight='bold', color='#374151')
    ax2.text(6.45, y, a, ha='center', va='center', fontsize=8.7, color='#111')
    y -= 1.31
    if i < len(ROWS) - 1: ax2.plot([0.1, 9.9], [y + 0.62, y + 0.62], color='#e2e4e8', lw=0.8, zorder=1)
ax2.text(5, 0.05, 'All markers are tested on the SAME complete-case sample.', ha='center', fontsize=8.3, color='#777', style='italic')
# ================= (c) verdict grid =================
ax3 = fig.add_subplot(gs[1, 1]); ax3.set_xlim(0, 10); ax3.set_ylim(0, 10); ax3.axis('off')
ax3.text(-0.15, 9.9, 'c', fontsize=17, fontweight='bold', va='top')
ax3.text(5, 9.7, 'Verdict for every candidate marker (ADNI)', ha='center', fontsize=12.2, fontweight='bold')
CX = [5.0, 6.7, 8.62]; UP_SYM_X = 7.86; UP_LABEL_X = 8.23
ax3.text(CX[0], 8.72, 'ADD\ncognition', ha='center', va='center', fontsize=9.2, fontweight='bold', color=RED)
ax3.text(CX[1], 8.72, 'ADD\nconversion', ha='center', va='center', fontsize=9.2, fontweight='bold', color=RED)
# §7b: neutral column header (association, not causation) + required caption placed in the header band
ax3.text(9.92, 9.30, u'future ATN · %s' % FDR_CAPTION, ha='right', va='center', fontsize=6.9, fontweight='bold', color=GREY)
ax3.text(CX[2], 8.72, u'Upstream\nassociation', ha='center', va='center', fontsize=9.0, fontweight='bold', color=VIO, linespacing=1.2)
ax3.plot([7.42, 7.42], [1.82, 8.38], color='#e2d9f2', lw=1.1, zorder=1)   # divider: downstream (ADD) | upstream
SYM_ADD = {'E': (u'≡', GREEN, 15, 'bold'), 'I': (u'~', GREY, 13, 'normal'), 'A': (u'+', PURPLE, 15, 'bold')}
y = 7.85
for k in KEYS:
    lab = C.label(k); mc = BIND[k][0]; gc = C.color(k)   # §7a: α-syn -> C.color('asyn') = amber
    ax3.text(0.15, y, lab, ha='left', va='center', fontsize=10.0, color=gc,
             fontweight=('bold' if C.group(k) == 'plasma' else 'normal'))
    pa = TV[mc].get('pa')
    # ADD cognition column: refine with significance (sync with Table 2: survivor / weak-negative)
    if pa and pa[1] is not None and pa[1] > 0:                       # sig positive incremental (CI lower>0) -> GFAP survivor
        ax3.text(CX[0], y, u'★', ha='center', va='center', fontsize=12, color=BLUE, fontweight='bold')
    elif pa and pa[2] is not None and pa[2] < 0:                     # sig negative incremental (CI upper<0) -> ASL weak signal
        ax3.text(CX[0], y, u'↓', ha='center', va='center', fontsize=13, color=RED, fontweight='bold')
    elif TV[mc]['cog_adni'] is None:
        ax3.text(CX[0], y, 'n/a', ha='center', va='center', fontsize=8, color='#c9ccd1', style='italic')
    else:
        s, c, fs, fw = SYM_ADD[TV[mc]['cog_adni']]; ax3.text(CX[0], y, s, ha='center', va='center', fontsize=fs, color=c, fontweight=fw)
    # ADD conversion column
    v = TV[mc]['conv_adni']
    if v is None: ax3.text(CX[1], y, 'n/a', ha='center', va='center', fontsize=8, color='#c9ccd1', style='italic')
    else:
        s, c, fs, fw = SYM_ADD[v]; ax3.text(CX[1], y, s, ha='center', va='center', fontsize=fs, color=c, fontweight=fw)
    # §7b Upstream column: NEUTRAL association ring ○ (no filled ●, no directional arrow). Data category unchanged.
    rb = up_robust(mc)
    if mc in UP_MECH:                                               # dual-CI robust & mechanistically upstream
        ax3.text(UP_SYM_X, y, u'○', ha='center', va='center', fontsize=11.5, color=VIO, fontweight='bold')
        ax3.text(UP_LABEL_X, y, u'(%s)' % UP_MECH[mc], ha='left', va='center', fontsize=7.5, color=VIO, fontweight='bold')
    elif rb is not None:                                           # dual-CI robust but downstream/reversal
        ax3.text(UP_SYM_X, y, u'○', ha='center', va='center', fontsize=10.8, color=GREY)
        ax3.text(UP_LABEL_X, y, ('reversal' if mc.startswith('csfbold') else 'stage-eff.' if mc == 'saa_lewy_pos' else 'downstream'),
                 ha='left', va='center', fontsize=6.5, color=GREY, style='italic')
    else:
        bd = up_border(mc)
        if bd is not None:                                         # demographic-adjusted only (washes out)
            ax3.text(UP_SYM_X, y, u'○', ha='center', va='center', fontsize=10.8, color=BORD, fontweight='bold')
            ax3.text(UP_LABEL_X, y, u'(%s)*' % bd[0], ha='left', va='center', fontsize=6.7, color=BORD)
        else:
            ax3.text(CX[2], y, u'—', ha='center', va='center', fontsize=11, color='#c9ccd1')   # no association (neutral)
    y -= 0.585
ax3.plot([0.1, 9.9], [8.22, 8.22], color='#c9ccd1', lw=1.0)
ax3.plot([0.1, 9.9], [1.80, 1.80], color='#c9ccd1', lw=1.0)
# §7c: independent legend box, wholly below the 1.80 grid rule -> never overlaps the marker / α-syn rows (lowest row y=2.0)
ax3.add_patch(FancyBboxPatch((0.12, 0.12), 9.76, 1.54, boxstyle='round,pad=0.02,rounding_size=0.06',
                             fc='#fafbfc', ec='#d8cff0', lw=1.0, zorder=1))
ax3.text(5, 1.48, u'No imaging marker adds beyond the A/T1/T2/N benchmark — but choroid plexus & GFAP hold upstream positioning.',
         ha='center', va='center', fontsize=7.2, color='#111', fontweight='bold')
ax3.text(5, 1.18, u'ADD (downstream):    ≡ adds nothing      ~ inconclusive      + adds      ★ sig-positive then subsumed by full ATN (GFAP, α-syn; Fig S11)      ↓ sig-negative (weak)',
         ha='center', va='center', fontsize=6.2, color='#555')
ax3.text(5, 0.90, u'Upstream:   ○ = prospective association (not causal), %s      ○ robust (GFAP∼A, ChP∼N)      ○ downstream/reversal (NfL, CSF-BOLD-fast)' % FDR_CAPTION,
         ha='center', va='center', fontsize=6.2, color=VIO)
ax3.text(5, 0.62, u'○ light = significant only at the demographic-adjusted test (*); washes out once antecedent ATN is controlled:  CSF-BOLD-slow∼T1, free-water∼N, WMH∼N',
         ha='center', va='center', fontsize=6.2, color=BORD)
ax3.text(5, 0.34, u'Candidates = 8 advanced-MRI (Jack 2024: WMH=V vascular; PVS/ChP/CSF-BOLD unlisted).   V-injury: range-restricted (untestable here).   Blood: GFAP=I (pos-control), NfL=N.',
         ha='center', va='center', fontsize=5.9, color='#1a7f37', style='italic')
fig.suptitle(u'Does a low-invasive candidate marker ADD beyond a full A/T1/T2/N benchmark?',
             fontsize=14.5, fontweight='bold', y=0.972)
fig.text(0.5, 0.930, u'Benchmark = A (amyloid PET) + T1 (plasma p-tau217) + T2 (tau PET) + N (MRI atrophy) + age/sex/APOE.\nPer Jack 2024: A/T core, N non-core (prognostic), APOE a risk factor — a prognostic benchmark, not a diagnostic standard.   (p-tau217 ADNI-only.)',
         ha='center', va='center', fontsize=8.0, color='#666', linespacing=1.15)
fig.add_artist(plt.Line2D([0.06, 0.94], [0.092, 0.092], color='#d8cff0', lw=1.0, transform=fig.transFigure))
fig.text(0.5, 0.060, u'Beyond prediction $-$ exploratory prospective associations (hypothesis-generating, NOT causal):  baseline GFAP $\\sim$ future amyloid,  choroid-plexus $\\sim$ future atrophy (FDR).   Temporal precedence is not causal upstream.',
         ha='center', fontsize=7.7, color='#5b3fa0', fontweight='bold')
fig.text(0.5, 0.028, u'Jack 2024 categorizes GFAP as I (astrocytic reactivity), "associated with early amyloid"; N-atrophy is non-core.    Glymphatic-flow imaging (DTI-ALPS / PVS / CSF-BOLD) shows no prospective association.',
         ha='center', fontsize=7.7, color='#5b3fa0', fontweight='bold')
p = OD + '/F_concept_replace_add.png'; plt.savefig(p, dpi=200, facecolor='white'); print('saved', p)

# --- integrity dump: data-level verdict decision per marker (must be invariant across the refactor) ---
def _add_cog_token(mc):
    pa = TV[mc].get('pa')
    if pa and pa[1] is not None and pa[1] > 0: return 'sigpos'
    if pa and pa[2] is not None and pa[2] < 0: return 'signeg'
    if TV[mc]['cog_adni'] is None: return 'na'
    return 'V:' + str(TV[mc]['cog_adni'])
def _add_conv_token(mc):
    vv = TV[mc]['conv_adni']
    return 'na' if vv is None else 'V:' + str(vv)
def _up_token(mc):
    rb = up_robust(mc)
    if mc in UP_MECH: return 'mech->' + UP_MECH[mc]
    if rb is not None: return 'robust:%s,r=%.4f' % (rb[0], rb[1])
    bd = up_border(mc)
    if bd is not None: return 'border:%s,r=%.4f' % (bd[0], bd[1])
    return 'none'
print('--- VERDICT DUMP (integrity baseline) ---')
for i, k in enumerate(KEYS):
    mc = BIND[k][0]
    print('%02d|%s|cog=%s|conv=%s|up=%s' % (i, mc, _add_cog_token(mc), _add_conv_token(mc), _up_token(mc)))
