"""forecast_um의 저장 모델에 평가 기간 UM 입력을 영국 기상청 예보로 바꿔 영국 판 예측을 만든다.
forecast_um을 먼저 실행해야 한다. 마감 뒤 공개된 학습 자료로 사상을 맞추지 않고 영국 값을 그대로 넣는다.
영국 파일이 없으면 UM 값을 유지하며, 총 일사의 시각 규약은 대상일과 과거 파일로 판별한다."""
from pathlib import Path

import numpy as np
import pandas as pd

_DOC = __doc__
_BASE = Path(__file__).with_name('forecast_um.py')
exec(compile(_BASE.read_text(encoding='utf-8'), str(_BASE), 'exec'))
__doc__ = _DOC

_UM_CACHE = CACHE
CACHE = ROOT/'modules/individual_prediction/cache/forecast_uk'
HGB_SHARED = (_UM_CACHE,) + HGB_SHARED
NEURAL_SHARED = (_UM_CACHE,) + NEURAL_SHARED
REUSE = _UM_CACHE          # 앞 단계에서 학습한 UM 판의 HGB·신경망·G·G2를 재사용한다


def _ext_table(pack):
    """pack 날 × 발전소 × 33 (float32). 날 표는 캐시 폴더에 저장해 재사용."""
    days = np.asarray(pack['days']).astype('datetime64[D]')
    key = (len(days), str(days[0]), str(days[-1]))
    if key not in _EXT_MEMO:
        f = CACHE / f'ext_{key[1]}_{key[2]}_{key[0]}.npy'
        if f.exists():
            day_v = np.load(f)
        else:
            day_v = np.stack([_ext_day(str(d)) for d in days]).astype(np.float32)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(f, day_v)
        day_v = _ext_eval_swap(day_v, days)
        n = len(np.asarray(pack['site_ids']))
        _EXT_MEMO[key] = np.ascontiguousarray(np.broadcast_to(day_v[:, None, :], (len(days), n, len(EXT_COLUMNS)))).astype(np.float32)
    return _EXT_MEMO[key]


EXT_SWAP_FROM = np.datetime64('2025-06-01')   # 이 날부터 외부 요약의 UM 5열 (28~32) 을 영국 직달로 (학습 구간은 UM)


def _ext_eval_swap(day_v, days):
    from analysis import um_feat as UF
    out = np.array(day_v, dtype=np.float32, copy=True); n = 0
    for i in np.where(np.asarray(days) >= EXT_SWAP_FROM)[0]:
        r = UF.uk_day_table(str(days[i]), 6)   # 마감 뒤 공개된 학습 자료로 사상을 맞추지 않고 그대로 사용
        if r is not None:
            out[i, 28] = r[1]; out[i, 29:33] = [r[0][3], r[0][6], r[0][9], r[0][12]]; n += 1
    if n:
        print(f'[ext] 신경망 외부 요약 UM 5열 → 영국 직달: {n} 날 (2025-06-01 이후)', flush=True)
    return out



def _uk_swap_frame(ev, cols_d, cols_t, cols_s):
    """평가 행의 UM 직달·총 일사 열을 영국 예보로 교체하고 모델 간 퍼짐을 다시 계산한다.
    모든 발전소에 같은 값을 쓰며, 영국 값이 결측이면 원래 UM 값을 유지한다."""
    from analysis.solar_geom import HOURS, _index
    from analysis import um_feat as UF
    uniq, inv, jj, ok = _index(ev)
    nd = len(uniq); nh = len(HOURS)
    TT = np.full((nd, 36, nh), np.nan); K = np.full((nd, nh), np.nan); KD = np.full(nd, np.nan)
    TTt = np.full((nd, 36, nh), np.nan); Kt = np.full((nd, nh), np.nan); KDt = np.full(nd, np.nan); fd = ft = ninst = 0
    for i, u in enumerate(uniq):
        ds = str(pd.Timestamp(u).date())
        r = UF.uk_day_table(ds, 6)   # 마감 뒤 공개된 학습 자료로 사상을 맞추지 않고 그대로 사용
        if r is not None:
            K[i], KD[i], TT[i] = r; fd += 1
        if cols_t:
            q = UF.uk_total_day_table(ds, 6)       # 대상일과 과거 파일로 총 일사 시각 규약 판별
            if q is not None:
                Kt[i], KDt[i], TTt[i] = q; ft += 1; ninst += UF.uk_total_convention(ds) == 'inst'
    out = ev.copy(); out.attrs = ev.attrs

    def put(c, v):
        arr = out[c].to_numpy(dtype=np.float32, copy=True); f = np.isfinite(v)
        arr[f] = v[f].astype(np.float32); out[c] = arr

    known_d = {f'umT6_{k}_k3' for k in range(36)} | {'um_k3', 'um_kday'}
    assert set(cols_d) == known_d, sorted(set(cols_d) ^ known_d)[:6]
    for c in cols_d:
        put(c, KD[inv] if c == 'um_kday' else np.where(ok, K[inv, jj], np.nan) if c == 'um_k3' else np.where(ok, TT[inv, int(c.split('_')[1]), jj], np.nan))
    if cols_t:
        known_t = {f'umtT6_{k}_k3' for k in range(36)} | {'umt_k3', 'umt_kday'}
        assert set(cols_t) == known_t, sorted(set(cols_t) ^ known_t)[:6]
        for c in cols_t:
            put(c, KDt[inv] if c == 'umt_kday' else np.where(ok, Kt[inv, jj], np.nan) if c == 'umt_k3' else np.where(ok, TTt[inv, int(c.split('_')[1]), jj], np.nan))
    if cols_s:
        src = ('um_kday', 'gfs_kday', 'cams_kday', 'gefs_kday')
        assert set(cols_s) == {'nwp_kday_sd', 'nwp_kday_rng', 'nwp_um_minus_cams'} and all(c in out.columns for c in src), (cols_s, [c for c in src if c not in out.columns])
        v = out[list(src)].to_numpy(dtype=np.float64)
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter('ignore', RuntimeWarning)
            out['nwp_kday_sd'] = np.nanstd(v, axis=1).astype(np.float32)
            out['nwp_kday_rng'] = (np.nanmax(v, axis=1) - np.nanmin(v, axis=1)).astype(np.float32)
        out['nwp_um_minus_cams'] = (v[:, 0] - v[:, 2]).astype(np.float32)
    print(f'[uk_swap] 행 {len(ev):,} · 날 {nd} 중 영국 직달 {fd} · 총 일사 {ft} (그 시각 값 규약 {ninst}) · 퍼짐 다시 계산 {bool(cols_s)} · 하루 맑음 평균 직달 {np.nanmean(KD):.3f} 총 {np.nanmean(KDt) if ft else float("nan"):.3f}', flush=True)
    return out


_run_base = run


def run(tr, ev, vcut, score):
    """평가 입력을 영국 예보로 바꿔 forecast_um의 저장 모델로 추론한다."""
    vc = tr.attrs['strict_context'].get('gfs_variant_columns') or {}
    return _run_base(tr, _uk_swap_frame(ev, list(vc['umtile6']), list(vc.get('umtot6', [])), list(vc.get('umspread', []))), vcut, score)
