# -*- coding: utf-8 -*-
"""
Two-panel figure: our age-r (left) and AD-CN Cohen's d (right), each with 95% CI, vs the
LARGEST ADNI study per marker.  Our raw values (computed, tight CIs at large N) are the anchor;
published reference (diamond) shown where a comparable numeric is reported.  NOTE: the largest
ADNI substudies (Huang n=419 / Wang n=1429 / Xia n=1351) report covariate-adjusted betas /
mediation, NOT raw age-r or AD-d -> for those, the reference diamond is the meta pooled value
(labeled 'meta') or the largest ADNI study that does report the raw metric.

Provenance (fail-closed):
  our age-r [CI] and AD-d [CI]  <- ours_agerd_ci.json (computed this turn from frozen v1.2)
  references (efetch verbatim this session / RESULTS_MASTER):
    PVS  age-r Gibson2026 HBM +0.36 (ADNI N350) ; AD-d Wang2022 AlzResTher n=1429 BG-PVS ~0 (no AD diff)
    CSF-BOLD age-r Han2021 PLoSBio +0.24 (ADNI)
    ALPS AD-d Khalafi2026 AJNR meta SMD -1.07 (19 studies)      ChP AD-d Mahmoudi2026 JAD meta SMD 1.05 (16 studies)
    GFAP AD-d Holper2024 Neurology meta g 1.15 (36 studies)     ASL AD-d Zhang2021 AgeingResRev meta SMD -0.32..-1.87
    FW  AD-d Kamagata2022 Neurology 0.73 (n=111)                WMH AD-d Kamagata2022 Neurology 0.78 (n=111)
"""
import json
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = './'
O = json.load(open(BASE + 'output/pvs_fw_research/paper1_figs/ours_agerd_ci.json', encoding='utf-8'))
OUT = BASE + 'output/articles/paper1_atn_figs/F_agerd_2panel.png'
TEAL = '#00695c'; RED = '#b71c1c'

# display name, json key, age-r ref (val,label) or None, AD-d ref (val,label) or (range lo,hi,label)
# order matches the main figures (WMH, PVS, ChP, ALPS, FW, CSF-BOLD, ASL). plasma GFAP removed (blood = no scanner harmonization).
# References = largest ADNI-specific study per marker (PubMed-verified this session); metas replaced by ADNI cohorts where available.
M = [
 dict(nm='WMH',            k='wmh',            aref=None,               dref=(0.78, 'Kamagata ADNI n=111 (means)')),
 dict(nm='PVS',            k='pvs_bg_count',   aref=(0.36, 'Gibson ADNI350'), dref=(0.0, 'Wang ADNI1429: BG n.s.')),
 dict(nm='Choroid plexus', k='chp',            aref=None,               dref=None),  # no clean AD-vs-CN Cohen d in ADNI (Yin mixes median/mean); annotated instead
 dict(nm='DTI-ALPS',       k='alps_mean',      aref=(-0.253, 'Huang ADNI419 rho'), dref=(-0.63, 'Kamagata ADNI n=111')),
 dict(nm='Free-water',     k='fw_wm_mean',     aref=None,               dref=(0.73, 'Kamagata ADNI n=111')),
 dict(nm='CSF-BOLD (fast TR)', k='csfbold_fast', aref=None,                          dref=None),
 dict(nm='CSF-BOLD (slow TR)', k='csfbold_slow', aref=(0.24, "Han '21 TR3s (matched)"), dref=None),
 dict(nm='ASL-CBF',        k='asl_cbf_global', aref=None,               dref=(-1.09, 'Wang ADNI n=129 (regional)')),
]
N = len(M); ys = [N - i for i in range(N)]

fig, (axL, axR) = plt.subplots(1, 2, figsize=(17.4, 12.6), gridspec_kw={'wspace': 0.48})
for ax in (axL, axR):
    ax.set_ylim(0.30, N + 0.75)
    ax.axvline(0, color='#9e9e9e', lw=1.0, zorder=1)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)

SMALL = {'fw_wm_mean', 'asl_cbf_global', 'csfbold_fast'}  # small AD-n -> wide CI (grey). csfbold_slow (n=515, AD39) = well-powered (teal)
HOM = '#00897b'; SIE = '#1f6feb'
DY_P, DY_H, DY_S, DY_R = 0.28, 0.00, -0.28, -0.47  # wider tiers: original / ComBat / single-vendor / reference
REF_GUTTER_X = 1.03  # axes fraction: reference prose lives just outside the right edge
# estimator identity is encoded by a stable label DIRECTION as well as colour (so the 3 values fan out, never stack)
LABEL_LAYOUT = {'original': ((0, 8), 'center', 'bottom'), 'combat': ((-9, 0), 'right', 'center'), 'siemens': ((9, 0), 'left', 'center')}
LABEL_BBOX = dict(boxstyle='square,pad=0.08', facecolor='white', edgecolor='none', alpha=0.92)

def draw_pt(ax, x, y, lo, hi, col, filled, ms, lab, lab_pos):
    if x is None: return
    if lo is not None and hi is not None:
        ax.plot([lo, hi], [y, y], '-', color=col, lw=2.4, zorder=4, solid_capstyle='round', alpha=(1.0 if filled else 0.9))
    ax.plot(x, y, 'o', ms=ms, mfc=(col if filled else 'white'), mec=col, mew=(1.3 if filled else 2.3), zorder=6)
    if lab is not None:
        xytext, ha, va = LABEL_LAYOUT[lab_pos]
        ax.annotate(lab, (x, y), textcoords='offset points', xytext=xytext, ha=ha, va=va,
                    fontsize=7.5, color=col, fontweight='bold', bbox=LABEL_BBOX, zorder=8)

def _annotate_ref(ax, xy, lab, shrink_b):
    """Reference prose in the panel's right gutter, with a leader line (out of the data area)."""
    ann = ax.annotate(textwrap.fill(lab, width=28), xy=xy, xycoords='data',
                      xytext=(REF_GUTTER_X, xy[1]), textcoords=ax.get_yaxis_transform(),
                      ha='left', va='center', fontsize=6.8, linespacing=1.05, color=RED,
                      arrowprops=dict(arrowstyle='-', color=RED, lw=0.9, alpha=0.75, shrinkA=3, shrinkB=shrink_b),
                      annotation_clip=False, zorder=8)
    ann.set_clip_on(False)
    if ann.arrow_patch is not None:
        ann.arrow_patch.set_clip_on(False)

def draw_ref(ax, y, ref, refrange):
    if refrange is not None:
        lo2, hi2, lab = refrange
        ax.plot([lo2, hi2], [y, y], '-', color=RED, lw=2.0, alpha=0.5, zorder=3)
        for xx in (lo2, hi2):
            ax.plot([xx, xx], [y - 0.05, y + 0.05], '-', color=RED, lw=1.5, alpha=0.6, zorder=3)
        _annotate_ref(ax, ((lo2 + hi2) / 2, y), lab, shrink_b=3)
    elif ref is not None:
        v, lab = ref
        ax.plot(v, y, 'D', ms=10, color=RED, zorder=5, markeredgecolor='white', markeredgewidth=1.0)
        _annotate_ref(ax, (v, y), lab, shrink_b=7)

def draw_na(ax, y, lab, col, fontsize=6.2):
    """Availability notes stay INSIDE the data panel (right edge), away from ref prose."""
    ax.text(0.98, y, lab, transform=ax.get_yaxis_transform(), ha='right', va='center',
            fontsize=fontsize, color=col, fontstyle='italic', bbox=LABEL_BBOX, zorder=8)

def draw_row(ax, y, est, lo, hi, homv, siev, ref, refrange, small):
    colP = '#90a4ae' if small else TEAL
    draw_pt(ax, est, y + DY_P, lo, hi, colP, not small, 10, ('%+.2f' % est) if est is not None else None, 'original')
    if homv and homv[0] is not None:
        if est is not None:
            ax.plot([est, homv[0]], [y + DY_P, y + DY_H], '-', color=HOM, lw=0.8, alpha=0.5, zorder=3)  # original -> ComBat
        draw_pt(ax, homv[0], y + DY_H, homv[1], homv[2], HOM, False, 10, '%+.2f' % homv[0], 'combat')
    if siev and siev[0] is not None:
        draw_pt(ax, siev[0], y + DY_S, siev[1], siev[2], SIE, False, 10, '%+.2f' % siev[0], 'siemens')
    draw_ref(ax, y + DY_R, ref, refrange)

for i, m in enumerate(M):
    y = ys[i]; small = m['k'] in SMALL
    a = O[m['k']]['age_r']; d = O[m['k']]['ad_d']
    ah = O[m['k']].get('age_r_hom'); dh = O[m['k']].get('ad_d_hom')
    asi = O[m['k']].get('age_r_siemens'); dsi = O[m['k']].get('ad_d_siemens')
    draw_row(axL, y, a[0], a[1], a[2], ah, asi, m.get('aref'), None, small)
    draw_row(axR, y, d[0], d[1], d[2], dh, dsi, m.get('dref'), m.get('drange'), small)
    if d[0] is None:
        draw_na(axR, y + DY_P, 'AD n=%d: not estimable' % d[3], '#999', fontsize=7.0)
    else:
        if not (dh and dh[0] is not None):
            draw_na(axR, y + DY_H, 'ComBat n/a' + (' (few batches)' if m['k'] == 'fw_wm_mean' else ''), HOM)
        if not (dsi and dsi[0] is not None):
            draw_na(axR, y + DY_S, 'single-vendor n/a' + (' (Siemens-3T AD n=0)' if m['k'] == 'asl_cbf_global' else ''), SIE)
    if m['k'] == 'chp':  # no clean AD-vs-CN Cohen d in ADNI (Yin mixes median/mean) -> ref prose in right gutter
        axR.text(REF_GUTTER_X, y + DY_R, textwrap.fill('ref: Yin ADNI n=968: +22% in AD (no reported d)', width=28),
                 transform=axR.get_yaxis_transform(), fontsize=6.8, linespacing=1.05, color=RED, fontstyle='italic',
                 ha='left', va='center', clip_on=False)

axL.set_xlim(-0.32, 0.72); axR.set_xlim(-2.15, 2.25)
axL.set_yticks(ys); axL.set_yticklabels([m['nm'] for m in M], fontsize=11, fontweight='bold', color=TEAL)
axR.set_yticks(ys); axR.set_yticklabels([])
axL.set_xlabel('correlation with age  ($r$)', fontsize=11)
axR.set_xlabel("AD vs CN effect size  (Cohen's $d$)", fontsize=11)
axL.set_title('① age correlation', fontsize=12, fontweight='bold', color=TEAL, loc='left')
axR.set_title('② AD-CN separation', fontsize=12, fontweight='bold', color=TEAL, loc='left')

leg = [
    Line2D([0], [0], marker='o', color='w', mfc=TEAL, ms=11, label='original (multi-site pooled) +/- 95% CI'),
    Line2D([0], [0], marker='o', color='w', mfc='#90a4ae', ms=11, label='original, small AD-n (wide CI)'),
    Line2D([0], [0], marker='o', color='w', mfc='white', mec=HOM, mew=2.2, ms=11, label='ComBat (all scanners) +/- 95% CI'),
    Line2D([0], [0], marker='o', color='w', mfc='white', mec=SIE, mew=2.2, ms=11, label='single-vendor Siemens-3T +/- 95% CI'),
    Line2D([0], [0], marker='D', color='w', mfc=RED, ms=10, label='largest ADNI study / published meta (reference)'),
]
fig.legend(handles=leg, loc='lower center', ncol=5, fontsize=8.0, frameon=False, bbox_to_anchor=(0.5, 0.005))

def _dd(k):  # pooled, homogenized AD-d, pulled from JSON (no hardcode)
    return O[k]['ad_d'][0], (O[k].get('ad_d_hom') or [None])[0]
al_p, al_h = _dd('alps_mean'); cp_p, cp_h = _dd('chp')
fig.suptitle('Our age-r and AD-CN d vs the largest ADNI study — original vs ComBat vs single-vendor Siemens-3T (both panels, 95% CI)',
             x=0.5, y=0.975, fontsize=12.0, fontweight='bold')
fig.text(0.5, 0.930,
         'Per row (top->bottom): original (multi-site pooled) -> ComBat (green, all scanners) & single-vendor Siemens-3T (blue); diamond = reference.  '
         'ALPS %+.2f->%+.2f (ComBat) moves toward the published ref (= multi-site dilution, not measurement error).'
         % (al_p, al_h),
         ha='center', fontsize=7.7, color='#555')
fig.text(0.5, 0.909,
         'ASL & ALPS recover after ComBat; WMH/ChP barely shift; FW not ComBat-harmonizable.  '
         'Red diamond = largest ADNI-specific study (PubMed-verified).  ChP: no clean AD-vs-CN d in ADNI (Yin n=968 = +22%, annotated).  ASL ref = regional CBF.',
         ha='center', fontsize=7.5, color='#555')

fig.subplots_adjust(top=0.875, bottom=0.11, left=0.115, right=0.89)
fig.savefig(OUT, dpi=150, facecolor='white')
print('saved', OUT)
for m in M:
    print('  %-16s age-r=%s AD-d=%s' % (m['nm'], O[m['k']]['age_r'][:3], O[m['k']]['ad_d'][:3]))
