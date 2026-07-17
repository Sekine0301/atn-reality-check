# -*- coding: utf-8 -*-
"""ATN reality-check 図の単一ソース (single source of truth)。

改訂はここ 1 箇所で完結する:
  - marker のラベル / 群 / 色 / 列 / 順序   -> M, COLORS, ORDER_*
  - benchmark 名称・SESOI・脚注などの共有文字列 -> LABELS
図側には統計値をハードコードしない (frozen から _fig_stats が計算する)。
このモジュールは「定義」だけを持つ。

方針 (2026-07-16, user 指示 'ハードコードNG・改訂しやすく'):
  * alpha-syn (S copathology) は全図で独自色 (saa=琥珀)。緑/紫との混在を解消。
  * ラベル表記ゆれ ('Free water'/'Free-water', 'CSF-BOLD (fast-TR)'/'CSF-BOLD fast') を統一。
  * benchmark は "complete ATN" -> "available ATN (A+T2+N)" (2コホート図) に統一 (O-B)。
"""

FROZEN = './output/pvs_fw_research/stats/frozen_v1.5/pvs_fw_clinical_linked_v1.5_FINAL.csv'
OUTDIR = './output/articles/paper1_atn_figs'
STATS_BASE = './output/pvs_fw_research/stats/'

# --- 群 -> 色 (1 箇所)。alpha-syn は独自色 saa。 ---
COLORS = {
    'atn':    '#1f6feb',   # ATN benchmark (青)
    'img':    '#6941c6',   # 新興画像 (紫)
    'plasma': '#1a7f37',   # 確立血漿 injury: GFAP, NfL (緑)
    'saa':    '#b45309',   # alpha-syn SAA = S copathology (琥珀) -- 全図固定
    'grey':   '#9aa2ae',
    'red':    '#c0392b',
    'ink':    '#25324f',
}

# --- marker 登録簿: key -> 定義 ---
# label=統一表示名 / group->色 / col=frozen 横断列 / slope=縦断傾き列 / cohort / deriv=派生規則
#   deriv: None(そのまま float) | 'log'(log(x+1)) | 'chp_qc'(chp_ml/ss_icv*1000, 0<chp<=8)
M = {
    'amyloid':  dict(label='Amyloid PET (A)',       group='atn',    col='abeta_centiloid',   slope='abeta_centiloid_slope', cohort='both', deriv=None),
    'ptau217':  dict(label='plasma p-tau217 (T1)',  group='atn',    col='plasma_ptau217',    slope='plasma_ptau217_slope',  cohort='ADNI', deriv=None),
    'taupet':   dict(label='Tau PET (T2)',          group='atn',    col='tau_meta_suvr',     slope='tau_meta_suvr_slope',   cohort='both', deriv=None),
    'hippo':    dict(label='Hippocampus (N)',       group='atn',    col='ss_hippo_icvnorm',  slope='ss_hippo_ml_slope',     cohort='both', deriv=None),
    'cortex':   dict(label='Cortex (N)',            group='atn',    col='ss_cortex_icvnorm', slope='ss_cortex_ml_slope',    cohort='both', deriv=None),
    'alps':     dict(label='DTI-ALPS',              group='img',    col='alps_mean',         slope='alps_mean_slope',       cohort='both', deriv=None),
    'pvs':      dict(label='PVS',                   group='img',    col='pvs_bg_count',      slope='pvs_bg_count_slope',    cohort='both', deriv=None),
    'chp':      dict(label='Choroid plexus',        group='img',    col='chp_ml',            slope='chp_ml_slope',          cohort='both', deriv='chp_qc'),
    'fw':       dict(label='Free-water',            group='img',    col='fw_wm_mean',        slope='fw_wm_mean_slope',      cohort='both', deriv=None),
    'wmh':      dict(label='WMH',                   group='img',    col='wmh_ml',            slope='wmh_ml_slope',          cohort='both', deriv='log'),
    'csfbold_fast': dict(label='CSF-BOLD fast',     group='img',    col='csfbold_fast_coupling_fz', slope=None,            cohort='ADNI', deriv=None, enr='csfbold_fast/adni_fast_enriched_per_subject.csv'),
    'csfbold_slow': dict(label='CSF-BOLD slow',     group='img',    col='csfbold_slow_coupling_fz', slope=None,            cohort='ADNI', deriv=None, enr='csfbold_slow/adni_slow_enriched_per_subject.csv'),
    'asl':      dict(label='ASL-CBF',               group='img',    col='asl_cbf_global',    slope='asl_cbf_global_slope',  cohort='both', deriv=None),
    'gfap':     dict(label='plasma GFAP',           group='plasma', col='plasma_gfap',       slope=None,                    cohort='ADNI', deriv=None),
    'nfl':      dict(label='plasma NfL',            group='plasma', col='nfl_q',             slope=None,                    cohort='ADNI', deriv=None),
    'asyn':     dict(label='α-syn SAA (S)',    group='saa',    col='saa_lewy_pos',      slope=None,                    cohort='ADNI', deriv=None),
    # --- V 軸 (Table S13 用・range-restrict) ---
    'infarct':  dict(label='Infarct (V)',           group='img',    col='infarct_present',   slope=None,                    cohort='ADNI', deriv=None),
    'hachinski':dict(label='Hachinski (V)',         group='img',    col='hachinski',         slope=None,                    cohort='ADNI', deriv=None),
    'htn':      dict(label='Hypertension (V-risk)', group='img',    col='htn',               slope=None,                    cohort='both', deriv=None),
}

def label(k): return M[k]['label']
def group(k): return M[k]['group']
def color(k): return COLORS[M[k]['group']]
def col(k):   return M[k]['col']
def slope(k): return M[k].get('slope')

# --- 図ごとの marker 順序 / 集合 (追加・並べ替えはここだけ) ---
BENCH_EFFECT = ['taupet', 'ptau217', 'hippo', 'amyloid', 'cortex']       # Fig3 上段 ATN
IMG_MARKERS  = ['wmh', 'chp', 'alps', 'pvs', 'csfbold_slow', 'fw', 'asl', 'csfbold_fast']
PLASMA_S     = ['gfap', 'nfl', 'asyn']
ORDER_EFFECT      = BENCH_EFFECT + IMG_MARKERS + PLASMA_S                 # Fig3
ORDER_DOWNSTREAM  = ['wmh', 'pvs', 'chp', 'alps', 'fw', 'csfbold_fast', 'csfbold_slow', 'asl'] + PLASMA_S  # Fig2 / GA
ORDER_UPSTREAM    = ['alps', 'pvs', 'chp', 'csfbold_fast', 'csfbold_slow', 'fw', 'wmh', 'asl', 'asyn', 'gfap', 'nfl']  # Fig4 / S10

# --- benchmark 調整セット (縦断 outcome-specific・上流図用) ---
DEMO = ['age', 'sex', 'apoe4']
ADJ_UPSTREAM = {  # outcome key -> 調整列 (antecedents only)
    'amyloid': DEMO + ['abeta_centiloid'],
    'ptau217': DEMO + ['abeta_centiloid', 'plasma_ptau217'],
    'taupet':  DEMO + ['abeta_centiloid', 'plasma_ptau217', 'tau_meta_suvr'],
    'hippo':   DEMO + ['abeta_centiloid', 'plasma_ptau217', 'tau_meta_suvr', 'ss_hippo_icvnorm', 'ss_cortex_icvnorm'],
}

# --- 共有文字列 (名称変更はここ 1 箇所) ---
LABELS = {
    'benchmark_2cohort': 'available ATN (A+T2+N)',
    'benchmark_full':    'complete ATN (A/T1/T2/N)',
    'sesoi':             r'$|r|<0.10$   /   $|\Delta$C-index$|<0.02$',
    'fdr_note':          'exploratory screen (0/44 survived FDR; q reported; hypothesis-generating, not causal)',
    'asyn_scope':        'α-syn SAA = CSF-derived (S copathology), ADNI only',
    'grp_atn':           'CLASSICAL ATN',
    'grp_img':           'EMERGING imaging',
    'grp_plasma':        'established plasma / fluid',
    'grp_saa':           'S copathology',
}
