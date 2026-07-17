# -*- coding: utf-8 -*-
"""ATN reality-check 図の共有計算 (single source)。
frozen から値を読み、marker 派生規則 (_fig_config.M[key]['deriv']) を適用し、
effect-size / partial-r を計算する。図側は統計値をハードコードしない。
式は既存 generator と一致させてある (refactor で結果不変)。
"""
import csv, numpy as np
import _fig_config as C

# ---------- ロード ----------
def load(cohort='ADNI'):
    rows = list(csv.DictReader(open(C.FROZEN, encoding='utf-8-sig')))
    if cohort in ('ADNI', 'OASIS'):
        rows = [x for x in rows if (x.get('cohort') or '') == cohort]
    return rows

_ENR = {}
def _enriched(key):
    """csfbold_* の enriched per-subject cpl_fz を {subj: value} で返す (キャッシュ)。"""
    m = C.M[key]; rel = m.get('enr')
    if not rel:
        return {}
    if key not in _ENR:
        d = {}
        for r in csv.DictReader(open(C.STATS_BASE + rel, encoding='utf-8-sig')):
            s = (r.get('subject_id') or '').strip().replace('sub-', '')
            try:
                d[s] = float((r.get('cpl_fz') or '').strip())
            except Exception:
                pass
        _ENR[key] = d
    return _ENR[key]

def _f(row, c):
    v = (row.get(c, '') or '').strip()
    try:
        return float(v)
    except Exception:
        return np.nan

def mval(row, key):
    """marker key の row 値 (派生規則適用)。NA は np.nan。"""
    m = C.M[key]
    if m.get('enr'):
        return _enriched(key).get((row.get('subj') or '').strip(), np.nan)
    x = _f(row, m['col'])
    d = m.get('deriv')
    if not (x == x):  # nan
        return np.nan
    if d == 'log':
        return np.log(x + 1.0)
    if d == 'chp_qc':
        iv = _f(row, 'ss_icv')
        return x / iv * 1000.0 if (0 < x <= 8 and iv == iv and iv > 0) else np.nan
    return x

def arr(rows, key):
    return np.array([mval(x, key) for x in rows])

def col_arr(rows, c):
    return np.array([_f(x, c) for x in rows])

# ---------- 統計 (既存図と同一式) ----------
def cohen_d(rows, key, dxcol='dx', thr=10):
    """|Cohen d| AD vs CN + n_AD + 1.96*SE(d)。"""
    v = arr(rows, key); DX = np.array([(x.get(dxcol) or '').strip() for x in rows])
    A = v[(DX == 'AD')]; B = v[(DX == 'CN')]
    A = A[~np.isnan(A)]; B = B[~np.isnan(B)]
    if len(A) < thr or len(B) < thr:
        return None, len(A), 0.0
    nA, nB = len(A), len(B)
    sp = np.sqrt(((nA - 1) * A.var(ddof=1) + (nB - 1) * B.var(ddof=1)) / (nA + nB - 2))
    if sp == 0:
        return None, nA, 0.0
    d = abs((A.mean() - B.mean()) / sp)
    half = 1.96 * np.sqrt((nA + nB) / (nA * nB) + d * d / (2.0 * (nA + nB)))
    return d, nA, half

def _rank(v, m):
    r = np.full(len(v), np.nan)
    idx = np.where(m)[0]
    r[idx] = np.argsort(np.argsort(v[idx])).astype(float)
    return r

def rank_r(rows, key, ycol, nmin=15):
    """|Spearman r| (marker vs ycol) + n + 1.96*SE(r)。"""
    v = arr(rows, key); y = col_arr(rows, ycol)
    m = ~np.isnan(v) & ~np.isnan(y); n = int(m.sum())
    if n < nmin:
        return None, n, 0.0
    r = abs(np.corrcoef(np.argsort(np.argsort(v[m])), np.argsort(np.argsort(y[m])))[0, 1])
    half = 1.96 * (1.0 - r * r) / np.sqrt(max(n - 1, 1))
    return r, n, half

def _resid(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ b

def partial_r(rows, key, ycol, ctrl_cols, nmin=25, rank=True):
    """partial r (marker vs ycol | ctrl_cols)。rank=True で Spearman 様。"""
    a = arr(rows, key); b = col_arr(rows, ycol)
    covs = [col_arr(rows, c) for c in ctrl_cols]
    m = ~np.isnan(a) & ~np.isnan(b)
    for c in covs:
        m &= ~np.isnan(c)
    n = int(m.sum())
    if n < nmin:
        return None, n
    if rank:
        aa = _rank(a, m)[m]; bb = _rank(b, m)[m]
    else:
        aa = a[m]; bb = b[m]
    X = np.column_stack([np.ones(n)] + [c[m] for c in covs])
    ra = _resid(aa, X); rb = _resid(bb, X)
    if ra.std() == 0 or rb.std() == 0:
        return None, n
    return float(np.corrcoef(ra, rb)[0, 1]), n
