"""학습 구간 자료로 비교용 H를 학습해 평가 기간 발전소별 이용률을 analysis/runs/pm_h_<이름>.npz에 저장한다.
make_final.py는 `python analysis/pm_h_eval.py base`로 만든 기본 예측과
`H_PROV_W=full:0.1,A:0,B:0.2,AB2:0.7 python analysis/pm_h_eval.py ab2w`로 만든 예측을 읽는다."""
import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAME = sys.argv[1]
os.environ.setdefault('OMP_NUM_THREADS', '4')        # sklearn을 불러오기 전에 스레드 수 설정
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.ensemble._hist_gradient_boosting import binning  # noqa: E402
from sklearn.utils.parallel import Parallel  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

PRE = importlib.import_module('modules.preprocessing.competition_features')
from analysis import gfs_feat as GF, cams_feat as CF, um_feat as UF  # noqa: E402

WEIGHTS = {'full': .3, 'A': .3, 'B': .1, 'AB2': .3}
TREES = {'full': 150, 'A': 150, 'B': 150, 'AB2': 400}
THREADS = 4


class SerialBinning(Parallel):
    """윈도우의 작업 프로세스 통신 문제를 피하면서 각 입력 열의 구간 경계를 동일하게 계산한다."""

    def __init__(self, *args, **kwargs):
        kwargs['n_jobs'] = 1
        super().__init__(*args, **kwargs)


binning.Parallel = SerialBinning


def _is_a(c):
    return 'wa_' in c or c.endswith('_cA') or c.startswith(('ctx_a_', 'rk_a_')) or c == 'dcloud_A'


def _is_b(c):
    return 'wb_' in c or c.endswith('_cB') or c.startswith(('ctx_b_', 'rk_b_')) or c == 'dpd_b'


def _is_b_cloudtime(c):
    return (c.startswith('r10_wb_') or c in ('r17_wb_cloud', 'r17_wb_uv_idx')
            or (c.startswith('ctx_b_') and ('cloud' in c or 'uv' in c)) or c.endswith('_cB'))


def _keep(member, c):
    if member == 'full':
        return True
    if c.endswith('_cAB') or c == 'dcloud_AB':
        return False
    if member == 'A':
        return not _is_b(c)
    if member == 'B':
        return not _is_a(c)
    return not (_is_b(c) and _is_b_cloudtime(c))     # AB2


def member_columns(contract, member):
    """제공사 구성원의 입력 열: 전처리 열 목록 (기본 수치 열 + 문맥 열) 에서 그 구성원이 보지 않는 제공사 열을 뺀다."""
    return [c for c in list(contract['base_numeric_columns']) + list(contract['context_columns']) if _keep(member, c)]


def stamp(value):
    t = pd.Timestamp(value)
    return t.tz_localize('Asia/Seoul') if t.tzinfo is None else t.tz_convert('Asia/Seoul')


def external(x, rows):
    """외부 예보 열: GFS 상자 5열, GEFS 평균 3열, CAMS 6×6 칸, UM 직달 6×6 칸."""
    x = GF.attach(x, rows)
    e = GF.attach2(pd.DataFrame(index=range(len(rows))), rows)
    x = x.assign(**{c: e[c].to_numpy() for c in ('gefs_sw6', 'gefs_tcc6', 'gefs_kday')})
    x = CF.attach_tile(x, rows, 6)
    return UF.attach_tile(x, rows, 6)


def fit_predict(rows_fit, rows_pred, columns, trees):
    rows = rows_fit.sort_values(['ts', 'site_id'], kind='stable', ignore_index=True)
    x = external(rows[columns].copy(), rows)
    n = rows['cs_cf'].to_numpy(dtype=float).clip(min=0.02)
    y = rows.cf.to_numpy(dtype=float) / n
    w = n / n.mean()
    model = HistGradientBoostingRegressor(loss='squared_error', learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=20, early_stopping=False, max_iter=trees, random_state=0)
    with threadpool_limits(limits=THREADS, user_api='openmp'), threadpool_limits(limits=1, user_api='blas'):
        model.fit(x, y, sample_weight=w)
        xp = external(rows_pred[columns].copy(), rows_pred)
        return np.maximum(np.asarray(model.predict(xp), dtype=float) * rows_pred['cs_cf'].to_numpy(dtype=float).clip(min=0.02), 0)


t0 = time.time()
m = PRE.build('2025-06-01')
tr, te = m[m.split == 'train'], m[m.split == 'test']
contract = tr.attrs['strict_context']
origin = stamp(contract['outer_origin'])
print(f'[he] {NAME}: 학습 행 {int((tr.ts <= origin).sum()):,} · 평가 해 행 {len(te):,} · 기준 시각 {origin} · 준비 {time.time() - t0:.0f}초', flush=True)
pred = 0.
_pw = os.environ.get('H_PROV_W')
_weights = dict(WEIGHTS) if not _pw else {k: float(v) for k, v in (x.split(':') for x in _pw.split(','))}
print(f'[he] {NAME}: 구성원 가중 {_weights}', flush=True)
for member, wt in _weights.items():
    if wt == 0:
        continue
    pred = pred + wt * fit_predict(tr.loc[tr.ts <= origin], te, member_columns(contract, member), TREES[member])
    print(f'[he] {NAME} {member} 완료 · {time.time() - t0:.0f}초', flush=True)
out = pd.DataFrame({'site_id': te.site_id.astype(str).to_numpy(), 'ts': pd.DatetimeIndex(te.ts).tz_convert('Asia/Seoul').tz_localize(None), 'cf': np.asarray(pred, float)})
W = out.pivot(index='ts', columns='site_id', values='cf')
np.savez_compressed(ROOT / 'analysis/runs' / f'pm_h_{NAME}.npz', tk=W.index.values, site_ids=np.asarray(W.columns, str), cf=W.to_numpy(np.float32))
print(f'[he] {NAME} 저장 · 시각 {W.shape[0]} × 발전소 {W.shape[1]} · {time.time() - t0:.0f}초', flush=True)
