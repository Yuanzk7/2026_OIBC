"""대회 예보의 공통 HGB 입력·발전소 응답·신경망 배열을 만들고 비교용 H 입력을 반환한다.
ts는 KST 1시간 구간의 끝이며, 대상일은 (ts − 1시간)의 날짜다.
입력 열과 내부 적합용 대체 열은 frame.attrs['strict_context']에 기록한다."""
from __future__ import annotations


from collections import deque as _hgb_deque
from concurrent.futures import ThreadPoolExecutor as _hgb_ThreadPoolExecutor
from itertools import islice as _hgb_islice
from pathlib import Path as _hgb_Path
import gc as _hgb_gc
import hashlib as _hgb_hashlib
import json as _hgb_json
import time as _hgb_time
import warnings as _hgb_warnings
from joblib import delayed as _hgb_delayed
import numpy as _hgb_np
import pandas as _hgb_pd
from scipy.optimize import curve_fit as _hgb_curve_fit
_hgb_ROOT = _hgb_Path(__file__).resolve().parents[2]
_hgb_DATA = _hgb_ROOT / 'OIBC_2026_DATA' / 'handover 2' / '01_participant_dataset'
_hgb_CACHE = _hgb_Path(__file__).resolve().parent / 'cache' / 'strict_context_v2'
_SOURCE_SHA256 = 'dab1d7f87e9941978cd96269a02aedb6a684d7cfd45ff0e9d9ca616b5da31283'   # 전처리 캐시 호환을 위한 고정 서명
_hgb_TS = 'datetime64[ms, Asia/Seoul]'
_hgb_N_JOBS = 4
_hgb_TS_YEAR = _hgb_pd.date_range('2023-01-01 01:00', '2024-01-01 00:00', freq='h', tz='Asia/Seoul')
_hgb_TILTS = _hgb_np.arange(0, 62, 2)
_hgb_AZIMUTHS = _hgb_np.arange(-90, 95, 5)
_hgb_CLOUDS = ['cA', 'cB', 'cAB']
_hgb_PHYSICAL_COLUMNS = ['az', 'g0h', 'poa_cs', 'cs_cf', 'tilt', 'paz', 'kk']
_hgb_PHYSICAL_COLUMNS += [f'{p}_{t}' for t in _hgb_CLOUDS for p in ('ghi', 'poa', 'tc', 'phys')]
_hgb_STATIC_COLUMNS = ['meta_site', 'meta_wa_station', 'meta_wb_station', 'meta_station_pair', 'meta_capacity_kw', 'meta_wa_dist', 'meta_wb_dist']
_hgb_HISTORY_COLUMNS = ['meta_history_hours', 'meta_history_days', 'meta_span_days', 'meta_history_months', 'meta_month_hour_cells15', 'meta_orientation_eligible', 'meta_orientation_r2', 'meta_orientation_cells', 'meta_history_cv_month_hours']
_hgb_METADATA_COLUMNS = _hgb_STATIC_COLUMNS + _hgb_HISTORY_COLUMNS
_hgb_CATEGORICAL_COLUMNS = _hgb_STATIC_COLUMNS[:4]
_hgb_BASE_FIXED = ['lat', 'lon', 'zen', 'az', 'g0h', 'ghi_cs', 'poa_cs', 'cs_cf'] + [f'{x}_{t}' for t in _hgb_CLOUDS for x in ('ghi', 'poa', 'tc', 'phys')] + ['tilt', 'paz', 'kk', 'dpd_b', 'dcloud_A', 'dcloud_AB']
_hgb_DAY_SLOTS = slice(7, 18)
_hgb_PEAK_SLOTS = slice(10, 15)
_hgb_K_NEIGHBOR = 8
_hgb_DISTANCE_FLOOR_KM = 5.0
_hgb_OFFSETS = (-3, -1, 1, 3)
_hgb_FEATURES = []
for provider in ('a', 'b'):
    _hgb_FEATURES += [f'ctx_{provider}_cloud_{('lag' if offset < 0 else 'lead')}{abs(offset)}' for offset in _hgb_OFFSETS]
    _hgb_FEATURES += [f'ctx_{provider}_cloud_day_{stat}' for stat in ('mean', 'std', 'min', 'max')]
    _hgb_FEATURES += [f'ctx_{provider}_cloud_peak_mean', f'ctx_{provider}_cloud_revision_day_mean']
    _hgb_FEATURES += [f'ctx_{provider}_neighbor_cloud_{stat}' for stat in ('mean', 'std')]
    _hgb_FEATURES += [f'ctx_{provider}_global_cloud_{stat}' for stat in ('mean', 'std')]
    _hgb_FEATURES += [f'ctx_{provider}_cloud_diff_std', f'ctx_{provider}_cloud_missing_fraction']
_hgb_FEATURES += ['ctx_b_uv_lag1', 'ctx_b_uv_lead1', 'ctx_b_uv_day_max', 'ctx_b_uv_day_mean']
_hgb_FEATURES += ['ctx_a_humidity_day_mean', 'ctx_a_humidity_day_std', 'ctx_b_precip_day_mean', 'ctx_b_precip_day_std']
_hgb_CONTEXT_COLUMNS = _hgb_FEATURES
_hgb_TRAIN_END = '2025-06-01'
_hgb_OUTAGE_DAYS, _hgb_OUTAGE_CF = (7, 0.005)
_hgb_D24_VARS = [('wa', 'wa_temp'), ('wa', 'wa_humidity'), ('wa', 'wa_wind_speed'), ('wb', 'wb_temp'), ('wb', 'wb_dew_point'), ('wb', 'wb_rel_hum'), ('wb', 'wb_wind_speed')]
_hgb_D3_VARS = [('wa', 'wa_ground_press'), ('wa', 'wa_temp'), ('wa', 'wa_humidity'), ('wb', 'wb_dew_point')]
_hgb_PRESS_SPREAD_HPA = 6.0

def _hgb_log(message):
    print(f'[strict_context {_hgb_time.strftime('%H:%M:%S')}] {message}', flush=True)

def _hgb_stamp(value):
    t = _hgb_pd.Timestamp(value)
    return t.tz_localize('Asia/Seoul') if t.tzinfo is None else t.tz_convert('Asia/Seoul')

def _hgb_cut_name(value):
    t = _hgb_stamp(value)
    return t.strftime('%Y-%m-%d')

def _hgb_origin_for(cutoff):
    return _hgb_stamp(_hgb_cut_name(cutoff)) - _hgb_pd.Timedelta(hours=7)

def _hgb_write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(_hgb_json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)

def _hgb_write_frame(path, frame):
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_parquet(temp, index=False)
    temp.replace(path)

def _hgb_source_signature(source_sha=_SOURCE_SHA256):
    paths = [_hgb_DATA / 'sites.csv', _hgb_DATA / 'smp.csv', _hgb_DATA / 'train' / 'generation.parquet', _hgb_DATA / 'train' / 'observed_wa.parquet']
    paths += [_hgb_DATA / split / f'forecast_{provider}.parquet' for split in ('train', 'test') for provider in ('wa', 'wb')]
    return {'code_sha256': source_sha, 'sources': {str(p.relative_to(_hgb_DATA)): {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in paths}}

def _hgb_solpos(times_utc_ns, lat, lon):
    t = _hgb_pd.DatetimeIndex(times_utc_ns)
    doy = t.dayofyear.values
    hrs_utc = t.hour.values + t.minute.values / 60 + t.second.values / 3600
    g = 2 * _hgb_np.pi * (doy - 1) / 365
    decl = 0.006918 - 0.399912 * _hgb_np.cos(g) + 0.070257 * _hgb_np.sin(g) - 0.006758 * _hgb_np.cos(2 * g) + 0.000907 * _hgb_np.sin(2 * g) - 0.002697 * _hgb_np.cos(3 * g) + 0.00148 * _hgb_np.sin(3 * g)
    eot = 229.18 * (7.5e-05 + 0.001868 * _hgb_np.cos(g) - 0.032077 * _hgb_np.sin(g) - 0.014615 * _hgb_np.cos(2 * g) - 0.040849 * _hgb_np.sin(2 * g))
    ha = (15 * (hrs_utc - 12) + lon + eot / 4 + 180) % 360 - 180
    latr, har = (_hgb_np.radians(lat), _hgb_np.radians(ha))
    cosz = _hgb_np.clip(_hgb_np.sin(latr) * _hgb_np.sin(decl) + _hgb_np.cos(latr) * _hgb_np.cos(decl) * _hgb_np.cos(har), -1, 1)
    zen = _hgb_np.degrees(_hgb_np.arccos(cosz))
    sinz = _hgb_np.sin(_hgb_np.radians(zen))
    with _hgb_np.errstate(invalid='ignore', divide='ignore'):
        cosaz = (cosz * _hgb_np.sin(latr) - _hgb_np.sin(decl)) / (sinz * _hgb_np.cos(latr))
    az_s = _hgb_np.degrees(_hgb_np.arccos(_hgb_np.clip(cosaz, -1, 1))) * _hgb_np.sign(ha)
    g0n = 1361 * (1 + 0.033 * _hgb_np.cos(2 * _hgb_np.pi * doy / 365))
    return (zen, az_s, g0n)

def _hgb_ineichen_ghi(zen, g0n, tl=3.0, alt=100.0):
    cosz = _hgb_np.cos(_hgb_np.radians(zen))
    z = _hgb_np.minimum(zen, 90)
    am = 1.0 / (_hgb_np.cos(_hgb_np.radians(z)) + 0.50572 * (6.07995 + (90 - z)) ** (-1.6364)) * _hgb_np.exp(-alt / 8434.5)
    fh1, fh2 = (_hgb_np.exp(-alt / 8000), _hgb_np.exp(-alt / 1250))
    cg1, cg2 = (5.09e-05 * alt + 0.868, 3.92e-05 * alt + 0.0387)
    ghi = cg1 * g0n * cosz * _hgb_np.exp(-cg2 * am * (fh1 + fh2 * (tl - 1))) * _hgb_np.exp(0.01 * am ** 1.8)
    return _hgb_np.where(cosz > 0, _hgb_np.maximum(ghi, 0), 0.0)

def _hgb_erbs(ghi, zen, g0n):
    cosz = _hgb_np.maximum(_hgb_np.cos(_hgb_np.radians(zen)), 0.065)
    kt = _hgb_np.clip(ghi / (g0n * cosz), 0, 1)
    kd = _hgb_np.where(kt <= 0.22, 1 - 0.09 * kt, _hgb_np.where(kt <= 0.8, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4, 0.165))
    dhi = kd * ghi
    dni = _hgb_np.where(zen < 87, (ghi - dhi) / _hgb_np.cos(_hgb_np.radians(zen)), 0.0)
    return (_hgb_np.maximum(dni, 0), dhi)

def _hgb_poa(ghi, dni, dhi, zen, az_s, tilt, az_p, albedo=0.2, iam_b=0.05):
    """등방성 하늘 모델과 ASHRAE 입사각 보정. 패널 방위 az_p는 남쪽 0, 서쪽 양수다."""
    zr, tr = (_hgb_np.radians(zen), _hgb_np.radians(tilt))
    cosaoi = _hgb_np.maximum(_hgb_np.cos(zr) * _hgb_np.cos(tr) + _hgb_np.sin(zr) * _hgb_np.sin(tr) * _hgb_np.cos(_hgb_np.radians(az_s - az_p)), 0)
    with _hgb_np.errstate(divide='ignore', invalid='ignore'):
        iam = _hgb_np.where(cosaoi > 0.05, _hgb_np.clip(1 - iam_b * (1 / cosaoi - 1), 0, 1), 0.0)
    return dni * cosaoi * iam + dhi * (1 + _hgb_np.cos(tr)) / 2 + ghi * albedo * (1 - _hgb_np.cos(tr)) / 2

def _hgb_substeps(ts, n=6):
    """우측닫힘 1시간 구간을 n개로 나눈 하위 구간의 중간 시각을 UTC로 반환한다."""
    ts = _hgb_pd.DatetimeIndex(ts).tz_convert('UTC')
    offs = _hgb_pd.to_timedelta((_hgb_np.arange(n) + 0.5) * 60 / n - 60, unit='min')
    return (ts.values[:, None] + offs.values[None, :]).ravel()

def _hgb_geometry(lat, lon, ts):
    return _hgb_solpos(_hgb_substeps(ts, 6), lat, lon)

def _hgb_sites():
    return _hgb_pd.read_csv(_hgb_DATA / 'sites.csv').set_index('site_id')

def _hgb_generation():
    g = _hgb_pd.read_parquet(_hgb_DATA / 'train' / 'generation.parquet')
    g['ts'] = g.ts.astype(_hgb_TS)
    return g

def _hgb_forecast(provider, rnd):
    """학습·평가 기간의 지정 회차 예보를 읽고 변수명에 r{회차}_ 접두어를 붙인다."""
    st = f'{provider}_station'
    f = _hgb_pd.concat([_hgb_pd.read_parquet(_hgb_DATA / sp / f'forecast_{provider}.parquet') for sp in ('train', 'test')])
    f = f[f['round'] == rnd].drop(columns='round')
    f['ts'] = f.ts.astype(_hgb_TS)
    f = f.drop_duplicates([st, 'ts'])
    return f.rename(columns={c: f'r{rnd}_{c}' for c in f.columns if c not in (st, 'ts')})

def _hgb_test_times():
    return _hgb_pd.to_datetime(_hgb_pd.read_csv(_hgb_DATA / 'smp.csv', usecols=['ts']).ts).dt.tz_convert('Asia/Seoul').astype(_hgb_TS)

def _hgb_clear_sky(lat, lon, ts):
    zen, _, g0n = _hgb_geometry(lat, lon, ts)
    return (_hgb_ineichen_ghi(zen, g0n, 3.0).reshape(-1, 6).mean(1).astype('float32'), zen.reshape(-1, 6)[:, 2:4].mean(1).astype('float32'))

def _hgb_physics(o, lat, lon, d, curves):
    zen, azs, g0n = _hgb_geometry(lat, lon, d.ts)
    gcs = _hgb_ineichen_ghi(zen, g0n, 3.0)
    out = {'az': azs.reshape(-1, 6)[:, 2:4].mean(1), 'g0h': (g0n * _hgb_np.clip(_hgb_np.cos(_hgb_np.radians(zen)), 0, None)).reshape(-1, 6).mean(1)}

    def chain(kc):
        ghi = gcs * _hgb_np.repeat(kc, 6)
        dni, dhi = _hgb_erbs(ghi, zen, g0n)
        return (ghi.reshape(-1, 6).mean(1), _hgb_poa(ghi, dni, dhi, zen, azs, o['tilt'], o['az']).reshape(-1, 6).mean(1))
    _, pcs = chain(_hgb_np.ones(len(d)))
    out['poa_cs'] = pcs
    out['cs_cf'] = o['k'] * pcs / 1000 * (1 - 0.004 * (d.ta.values + 0.03 * pcs - 25))
    for tag, (a, b) in curves.items():
        kc = 1 - a * _hgb_np.clip(d[tag].values, 0, 1) ** b
        ghi, pp = chain(_hgb_np.nan_to_num(kc, nan=1.0))
        tcx = d.ta.values + pp / (25 + 6.84 * _hgb_np.nan_to_num(d.ws.values, nan=2.0))
        out[f'ghi_{tag}'], out[f'poa_{tag}'], out[f'tc_{tag}'] = (ghi, pp, tcx)
        out[f'phys_{tag}'] = _hgb_np.where(_hgb_np.isnan(kc), _hgb_np.nan, o['k'] * pp / 1000 * (1 - 0.004 * (tcx - 25)))
    out['tilt'], out['paz'], out['kk'] = (o['tilt'], o['az'], o['k'])
    return _hgb_pd.DataFrame(out, index=d.index)

def _hgb_per_site(m, ori, s, curves):
    med = ori[['tilt', 'az', 'k']].median()
    return _hgb_pd.concat(_hgb_Parallel(n_jobs=_hgb_N_JOBS)((_hgb_delayed(_hgb_physics)(ori.loc[sid] if sid in ori.index else med, s.lat[sid], s.lon[sid], d, curves) for sid, d in m.groupby('site_id', sort=False))))

def _hgb_fit_curves(pre, ori, s):
    """청천 물리 출력 대비 운량의 감쇠 곡선 1 - a·N^b를 적합한다."""
    pre = pre.join(_hgb_per_site(pre, ori, s, {})[['cs_cf']])
    pre['y'] = pre.cf / pre.cs_cf
    curves = {}
    for tag in _hgb_CLOUDS:
        d = pre[pre[tag].notna() & pre.y.between(0, 1.5)]
        (a, b), _ = _hgb_curve_fit(lambda N, a, b: 1 - a * N ** b, d[tag].values, d.y.values, p0=[0.6, 1.0], maxfev=20000)
        curves[tag] = (a, b)
    return curves

class _hgb_ThreadParallel:
    """작업 순서를 유지하고 대기 작업 수를 제한하는 스레드 실행기."""

    def __init__(self, n_jobs=1):
        self.n_jobs = max(1, n_jobs)

    def __call__(self, tasks):
        if self.n_jobs == 1:
            return [func(*args, **kwargs) for func, args, kwargs in tasks]
        tasks = iter(tasks)
        result = []
        with _hgb_ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
            pending = _hgb_deque((pool.submit(func, *args, **kwargs) for func, args, kwargs in _hgb_islice(tasks, self.n_jobs * 2)))
            while pending:
                result.append(pending.popleft().result())
                task = next(tasks, None)
                if task is not None:
                    func, args, kwargs = task
                    pending.append(pool.submit(func, *args, **kwargs))
        return result

def _hgb_candidate_means(lat, lon, st, tclim, tl=3.0):
    """물리식으로 1,147개 방향 후보의 월별·시간별 청천 출력을 계산한다."""
    zen, az, g0n = _hgb_geometry(lat, lon, _hgb_TS_YEAR)
    ghi = _hgb_ineichen_ghi(zen, g0n, tl)
    dni, dhi = _hgb_erbs(ghi, zen, g0n)
    key = (_hgb_TS_YEAR.month.to_numpy() - 1) * 24 + _hgb_TS_YEAR.hour.to_numpy()
    order = _hgb_np.argsort(key, kind='stable')
    counts = _hgb_np.bincount(key, minlength=288)
    starts = _hgb_np.r_[0, _hgb_np.cumsum(counts)[:-1]]
    mk = _hgb_pd.MultiIndex.from_product([[st], range(1, 13), range(24)])
    ta = tclim.reindex(mk).to_numpy()
    cosz = _hgb_np.cos(_hgb_np.radians(zen))[None, :]
    sinz = _hgb_np.sin(_hgb_np.radians(zen))[None, :]
    cosa = _hgb_np.cos(_hgb_np.radians(az[None, :] - _hgb_AZIMUTHS[:, None]))
    result = []
    for tilt in _hgb_TILTS:
        tr = _hgb_np.radians(tilt)
        cosaoi = _hgb_np.maximum(cosz * _hgb_np.cos(tr) + sinz * _hgb_np.sin(tr) * cosa, 0)
        with _hgb_np.errstate(divide='ignore', invalid='ignore'):
            iam = _hgb_np.where(cosaoi > 0.05, _hgb_np.clip(1 - 0.05 * (1 / cosaoi - 1), 0, 1), 0)
        pp = dni * cosaoi * iam + dhi * (1 + _hgb_np.cos(tr)) / 2 + ghi * 0.2 * (1 - _hgb_np.cos(tr)) / 2
        p = pp.reshape(len(_hgb_AZIMUTHS), -1, 6).mean(axis=2)
        pmean = _hgb_np.add.reduceat(p[:, order], starts, axis=1) / counts
        p2mean = _hgb_np.add.reduceat(_hgb_np.square(p[:, order]), starts, axis=1) / counts
        mm = pmean / 1000 * (1 - 0.004 * (ta - 25)) - 1.2e-07 * p2mean
        result.append(mm)
    return _hgb_np.concatenate(result, axis=0)

def _hgb_fit_site_fast(sid, d, lat, lon, st, tclim, q, tl):
    env = d.groupby([d.ts.dt.month, d.ts.dt.hour]).cf.agg(lambda x: x.quantile(q) if len(x) >= 15 else _hgb_np.nan)
    cells = ((env.index.get_level_values(0) - 1) * 24 + env.index.get_level_values(1)).to_numpy()
    mm = _hgb_candidate_means(lat, lon, st, tclim, tl)[:, cells]
    y = env.to_numpy()[None, :]
    valid = _hgb_np.isfinite(y) & _hgb_np.isfinite(mm) & (mm > 0.02)
    xx = _hgb_np.where(valid, mm, 0.0)
    yy = _hgb_np.where(valid, y, 0.0)
    with _hgb_np.errstate(divide='ignore', invalid='ignore'):
        k = _hgb_np.sum(xx * yy, axis=1) / _hgb_np.sum(xx * xx, axis=1)
    errors = _hgb_np.where(valid, yy - k[:, None] * xx, 0)
    sse = _hgb_np.sum(errors * errors, axis=1)
    pick = int(_hgb_np.nanargmin(sse))
    actual = y[0, valid[pick]]
    r2 = 1 - sse[pick] / _hgb_np.sum(_hgb_np.square(actual - actual.mean()))
    return _hgb_pd.Series(dict(tilt=_hgb_TILTS[pick // len(_hgb_AZIMUTHS)], az=_hgb_AZIMUTHS[pick % len(_hgb_AZIMUTHS)], k=k[pick], r2=r2, n=valid[pick].sum()), name=sid)

def _hgb_nan_stat(array, stat, axis=1):
    with _hgb_warnings.catch_warnings():
        _hgb_warnings.simplefilter('ignore', category=RuntimeWarning)
        result = {'mean': _hgb_np.nanmean, 'std': _hgb_np.nanstd, 'min': _hgb_np.nanmin, 'max': _hgb_np.nanmax}[stat](array, axis=axis)
    return _hgb_np.asarray(result, dtype=_hgb_np.float32)

def _hgb_interpolate_within_profile(profile):
    """같은 회차의 알려진 24시간 예보만으로 일부 결측을 보간한다."""
    missing_fraction = _hgb_np.mean(~_hgb_np.isfinite(profile), axis=1, dtype=_hgb_np.float32)
    partial = _hgb_np.flatnonzero((missing_fraction > 0) & (missing_fraction < 1))
    hours = _hgb_np.arange(24)
    for row in partial:
        valid = _hgb_np.isfinite(profile[row])
        profile[row] = _hgb_np.interp(hours, hours[valid], profile[row, valid])
    return (profile, missing_fraction)

def _hgb_shift_profile(profile, offset):
    """같은 24시간 블록 안에서만 h 위치에 h+offset의 예보를 배정한다."""
    shifted = _hgb_np.full_like(profile, _hgb_np.nan)
    if offset > 0:
        shifted[:, :-offset] = profile[:, offset:]
    elif offset < 0:
        shifted[:, -offset:] = profile[:, :offset]
    else:
        shifted[:] = profile
    return shifted

def _hgb_site_distances(sites):
    lat = _hgb_np.deg2rad(sites.lat.to_numpy(dtype=float))
    lon = _hgb_np.deg2rad(sites.lon.to_numpy(dtype=float))
    a = _hgb_np.sin((lat[:, None] - lat) / 2) ** 2 + _hgb_np.cos(lat[:, None]) * _hgb_np.cos(lat) * _hgb_np.sin((lon[:, None] - lon) / 2) ** 2
    return 2 * 6371 * _hgb_np.arcsin(_hgb_np.sqrt(_hgb_np.clip(a, 0, 1)))

def _hgb_neighbor_graph(sites, provider, stations, distances):
    """제공 좌표로 서로 다른 인근 관측지점 8곳을 고른다. 지점 거리는 배정 발전소까지의 최단 거리다.
    관측지점의 실제 위치나 익명화 전 좌표는 복원하지 않는다."""
    code = stations.get_indexer(sites[f'w{provider}_station'])
    graph = []
    for site in range(len(sites)):
        station_dist = _hgb_np.full(len(stations), _hgb_np.inf)
        for station in range(len(stations)):
            station_dist[station] = distances[site, code == station].min()
        station_dist[code[site]] = _hgb_np.inf
        neighbors = _hgb_np.argsort(station_dist, kind='stable')[:min(_hgb_K_NEIGHBOR, len(stations) - 1)]
        weight = 1 / _hgb_np.maximum(station_dist[neighbors], _hgb_DISTANCE_FLOOR_KM) ** 2
        weight = (weight / weight.sum()).astype(_hgb_np.float32)
        graph.append((neighbors, weight, station_dist[neighbors]))
    return (graph, code)

def _hgb_weighted_field(values, weight):
    """결측 예보를 제외하고 설비용량·공간 가중치로 예보장의 통계량을 계산한다."""
    valid = _hgb_np.isfinite(values)
    w = _hgb_np.asarray(weight, dtype=_hgb_np.float32)[:, None, None]
    denominator = _hgb_np.sum(w * valid, axis=0)
    safe = _hgb_np.where(valid, values, 0)
    mean = _hgb_np.divide(_hgb_np.sum(w * safe, axis=0), denominator, out=_hgb_np.full(denominator.shape, _hgb_np.nan, dtype=_hgb_np.float32), where=denominator > 0)
    ex2 = _hgb_np.divide(_hgb_np.sum(w * safe * safe, axis=0), denominator, out=_hgb_np.full(denominator.shape, _hgb_np.nan, dtype=_hgb_np.float32), where=denominator > 0)
    return (mean, _hgb_np.sqrt(_hgb_np.maximum(ex2 - mean * mean, 0)).astype(_hgb_np.float32))

def _hgb_profiles(provider, forecast_splits, stations, days):
    station_name = f'w{provider}_station'
    variables = [f'w{provider}_cloud']
    variables += ['wa_humidity'] if provider == 'a' else ['wb_uv_idx', 'wb_precip_prob']
    columns = [station_name, 'round', 'ts'] + variables
    parts = [_hgb_pd.read_parquet(_hgb_DATA / split / f'forecast_w{provider}.parquet', columns=columns) for split in forecast_splits]
    f = parts[0] if len(parts) == 1 else _hgb_pd.concat(parts, ignore_index=True)
    del parts
    exact_hour = (f.ts.dt.minute == 0) & (f.ts.dt.second == 0) & (f.ts.dt.microsecond == 0)
    off_grid = int((~exact_hour).sum())
    f = f[exact_hour]
    target_day = (f.ts - _hgb_pd.Timedelta(hours=1)).dt.normalize()
    day_code = days.get_indexer(target_day)
    station_code = stations.get_indexer(f[station_name])
    in_range = day_code >= 0
    f = f[in_range]
    day_code = day_code[in_range]
    station_code = station_code[in_range]
    hour_code = (f.ts - _hgb_pd.Timedelta(hours=1)).dt.hour.to_numpy(dtype=_hgb_np.int8)
    round_values = f['round'].to_numpy()
    row_code = station_code * len(days) + day_code
    profiles = {}
    missing = {}
    for variable in variables:
        values = f[variable].to_numpy(dtype=_hgb_np.float32)
        for rnd in (10, 17):
            if rnd == 10 and variable != f'w{provider}_cloud':
                continue
            selected = round_values == rnd
            profile = _hgb_np.full((len(stations) * len(days), 24), _hgb_np.nan, dtype=_hgb_np.float32)
            profile[row_code[selected], hour_code[selected]] = values[selected]
            profiles[variable, rnd], missing[variable, rnd] = _hgb_interpolate_within_profile(profile)
    report = {'forecast_sources': [str((_hgb_DATA / split / f'forecast_w{provider}.parquet').relative_to(_hgb_ROOT)) for split in forecast_splits], 'stations': len(stations), 'target_days': len(days), 'source_exact_hour_rows': len(f), 'source_non_hour_rows_excluded_without_rounding': off_grid, 'round17_cloud_profiles_entirely_missing': int((missing[f'w{provider}_cloud', 17] == 1).sum()), 'round17_cloud_missing_fraction_mean': float(missing[f'w{provider}_cloud', 17].mean())}
    del f, values, day_code, station_code, row_code, hour_code
    _hgb_gc.collect()
    return (profiles, missing, report)

def _hgb_known_context(keys, forecast_splits=('train', 'test')):
    """발전 실적·기상 실측·적합값을 읽지 않고 알려진 예보 문맥만 계산한다."""
    sites = _hgb_pd.read_csv(_hgb_DATA / 'sites.csv', usecols=['site_id', 'lat', 'lon', 'wa_station', 'wb_station', 'capacity_kw'])
    sites = sites.set_index('site_id').sort_index()
    site_code = sites.index.get_indexer(keys.site_id)
    target_day = (keys.ts - _hgb_pd.Timedelta(hours=1)).dt.normalize()
    days = _hgb_pd.date_range(target_day.min(), target_day.max(), freq='D', tz='Asia/Seoul')
    day_code = days.get_indexer(target_day)
    hour_code = (keys.ts - _hgb_pd.Timedelta(hours=1)).dt.hour.to_numpy(dtype=_hgb_np.int8)
    distance = _hgb_site_distances(sites)
    site_row_indices = [_hgb_np.flatnonzero(site_code == site) for site in range(len(sites))]
    matrix = _hgb_np.full((len(keys), len(_hgb_FEATURES)), _hgb_np.nan, dtype=_hgb_np.float32)
    feature_index = {name: i for i, name in enumerate(_hgb_FEATURES)}
    reports = {}
    for provider in ('a', 'b'):
        _hgb_log(f'Build provider {provider.upper()} known profiles')
        stations = _hgb_pd.Index(sorted(sites[f'w{provider}_station'].unique()))
        graph, metadata_station_code = _hgb_neighbor_graph(sites, provider, stations, distance)
        station_code = metadata_station_code[site_code]
        own_profile_row = station_code * len(days) + day_code
        profiles, missing, report = _hgb_profiles(provider, forecast_splits, stations, days)
        cloud = profiles[f'w{provider}_cloud', 17]
        cloud10 = profiles[f'w{provider}_cloud', 10]

        def put(name, values):
            x = _hgb_np.asarray(values, dtype=_hgb_np.float32)
            matrix[:, feature_index[name]] = x
        for offset in _hgb_OFFSETS:
            shifted = _hgb_shift_profile(cloud, offset)
            name = f'ctx_{provider}_cloud_{('lag' if offset < 0 else 'lead')}{abs(offset)}'
            put(name, shifted[own_profile_row, hour_code])
            del shifted
        for stat in ('mean', 'std', 'min', 'max'):
            put(f'ctx_{provider}_cloud_day_{stat}', _hgb_nan_stat(cloud[:, _hgb_DAY_SLOTS], stat)[own_profile_row])
        put(f'ctx_{provider}_cloud_peak_mean', _hgb_nan_stat(cloud[:, _hgb_PEAK_SLOTS], 'mean')[own_profile_row])
        put(f'ctx_{provider}_cloud_revision_day_mean', _hgb_nan_stat((cloud - cloud10)[:, _hgb_DAY_SLOTS], 'mean')[own_profile_row])
        put(f'ctx_{provider}_cloud_diff_std', _hgb_nan_stat(_hgb_np.diff(cloud, axis=1), 'std')[own_profile_row])
        put(f'ctx_{provider}_cloud_missing_fraction', missing[f'w{provider}_cloud', 17][own_profile_row])
        if provider == 'a':
            humidity = profiles['wa_humidity', 17]
            for stat in ('mean', 'std'):
                put(f'ctx_a_humidity_day_{stat}', _hgb_nan_stat(humidity, stat)[own_profile_row])
        else:
            uv = profiles['wb_uv_idx', 17]
            for offset in (-1, 1):
                shifted = _hgb_shift_profile(uv, offset)
                put(f'ctx_b_uv_{('lag' if offset < 0 else 'lead')}1', shifted[own_profile_row, hour_code])
                del shifted
            for stat in ('max', 'mean'):
                put(f'ctx_b_uv_day_{stat}', _hgb_nan_stat(uv[:, _hgb_DAY_SLOTS], stat)[own_profile_row])
            precip = profiles['wb_precip_prob', 17]
            for stat in ('mean', 'std'):
                put(f'ctx_b_precip_day_{stat}', _hgb_nan_stat(precip, stat)[own_profile_row])
        field = cloud.reshape(len(stations), len(days), 24)
        station_cap = sites.capacity_kw.groupby(sites[f'w{provider}_station']).sum().reindex(stations).to_numpy(dtype=_hgb_np.float32)
        global_mean, global_std = _hgb_weighted_field(field, station_cap)
        put(f'ctx_{provider}_global_cloud_mean', global_mean[day_code, hour_code])
        put(f'ctx_{provider}_global_cloud_std', global_std[day_code, hour_code])
        neighbor_mean = _hgb_np.full(len(keys), _hgb_np.nan, dtype=_hgb_np.float32)
        neighbor_std = _hgb_np.full(len(keys), _hgb_np.nan, dtype=_hgb_np.float32)
        for site, (neighbors, weights, _) in enumerate(graph):
            indices = site_row_indices[site]
            if not len(indices):
                continue
            mean, std = _hgb_weighted_field(field[neighbors], weights)
            neighbor_mean[indices] = mean[day_code[indices], hour_code[indices]]
            neighbor_std[indices] = std[day_code[indices], hour_code[indices]]
        put(f'ctx_{provider}_neighbor_cloud_mean', neighbor_mean)
        put(f'ctx_{provider}_neighbor_cloud_std', neighbor_std)
        report['neighbor_distance_km_range'] = [float(min((g[2].min() for g in graph))), float(max((g[2].max() for g in graph)))]
        reports[provider] = report
        del profiles, missing, cloud, cloud10, field, graph, neighbor_mean, neighbor_std
        if provider == 'a':
            del humidity
        else:
            del uv, precip
        _hgb_gc.collect()
        _hgb_log(f'Provider {provider.upper()} complete')
    feature_frame = _hgb_pd.DataFrame(matrix, columns=_hgb_FEATURES, copy=False)
    result = _hgb_pd.concat([keys.reset_index(drop=True), feature_frame], axis=1)
    return result
_hgb_Parallel = _hgb_ThreadParallel

def _hgb_outage_days(g, cap):
    """주어진 실적 안에서 정지일 (site_id, 날짜). 10~15시 행이 4개 이상인 날만 판정, 행이 없는 날은 연속을 끊는다."""
    d = g[g.ts.dt.hour.between(10, 15)]
    d = d.assign(day=d.ts.dt.normalize()).groupby(['site_id', 'day']).energy.agg(['sum', 'size']).reset_index()
    d = d[d['size'] >= 4]
    d['zero'] = d['sum'] / (d['size'] * d.site_id.map(cap)) < _hgb_OUTAGE_CF
    out = []
    for sid, x in d.groupby('site_id'):
        z = x.set_index('day').zero.asfreq('D').fillna(False).astype(bool)
        size = z.groupby((z != z.shift()).cumsum()).transform('size')
        out += [(sid, day) for day in z.index[z & (size >= _hgb_OUTAGE_DAYS)]]
    return _hgb_pd.MultiIndex.from_tuples(out, names=['site_id', 'day']) if out else _hgb_pd.MultiIndex.from_arrays([[], []], names=['site_id', 'day'])

def _hgb_in_outage(frame, od):
    return _hgb_pd.MultiIndex.from_arrays([frame.site_id, frame.ts.dt.normalize()]).isin(od)

def _hgb_generation_before(origin):
    """origin까지의 실적에서 정지일(그 실적만으로 판정)을 뺀다"""
    g = _hgb_generation()
    g = g.loc[g.ts <= origin].copy()
    od = _hgb_outage_days(g, _hgb_sites().capacity_kw)
    g = g.loc[~_hgb_in_outage(g, od)].copy()
    g.attrs['outage_days'] = od
    return g

def _hgb_direction(az):
    return _hgb_pd.cut(az, [-91, -12.5, 12.5, 91], labels=['E', 'S', 'W'])

def _hgb_direction_full(s):
    """학습 기간 전체(TRAIN_END 전일 17시까지)의 실적으로 방향 분류용 방위를 적합한다."""
    path = _hgb_CACHE / 'direction_full.csv'
    if path.exists():
        return _hgb_pd.read_csv(path, index_col=0)
    g = _hgb_generation_before(_hgb_origin_for(_hgb_TRAIN_END))
    g['cf'] = g.energy / g.site_id.map(s.capacity_kw)
    ow = _hgb_pd.read_parquet(_hgb_DATA / 'train' / 'observed_wa.parquet', columns=['wa_station', 'ts', 'wa_temp'])
    ow = ow[ow.wa_temp.between(-40, 50)]
    tclim = ow.groupby(['wa_station', ow.ts.dt.month, ow.ts.dt.hour]).wa_temp.mean()
    full = _hgb_pd.DataFrame(_hgb_Parallel(n_jobs=_hgb_N_JOBS)((_hgb_delayed(_hgb_fit_site_fast)(sid, d[['ts', 'cf']], s.lat[sid], s.lon[sid], s.wa_station[sid], tclim, 0.95, 3.0) for sid, d in g.groupby('site_id') if len(d) >= 24 * 60)))
    full.to_csv(path)
    return full

def _hgb_metadata(cutoff, ori, s, g):
    """제공 메타데이터와 기준 시각까지의 이력으로 발전소당 고정된 한 행을 만든다."""
    s = s.sort_index()
    m = _hgb_pd.DataFrame(index=s.index)
    m['meta_site'] = _hgb_np.arange(len(s), dtype=_hgb_np.int16)
    for provider in ('wa', 'wb'):
        names = sorted(s[f'{provider}_station'].unique())
        m[f'meta_{provider}_station'] = _hgb_pd.Categorical(s[f'{provider}_station'], categories=names).codes.astype(_hgb_np.int16)
    pairs = s.wa_station.astype(str) + '|' + s.wb_station.astype(str)
    m['meta_station_pair'] = _hgb_pd.Categorical(pairs, categories=sorted(pairs.unique())).codes.astype(_hgb_np.int16)
    m['meta_capacity_kw'] = s.capacity_kw.astype('float32')
    m['meta_wa_dist'], m['meta_wb_dist'] = (s.wa_dist.astype('float32'), s.wb_dist.astype('float32'))
    hist = g.groupby('site_id').ts
    count = hist.size().reindex(s.index, fill_value=0)
    first, last = (hist.min().reindex(s.index), hist.max().reindex(s.index))
    m['meta_history_hours'] = count.astype('float32')
    target_day = (g.ts - _hgb_pd.Timedelta(hours=1)).dt.normalize()
    m['meta_history_days'] = g.assign(target_day=target_day).groupby('site_id').target_day.nunique().reindex(s.index, fill_value=0).astype('float32')
    m['meta_span_days'] = ((last - first).dt.total_seconds() / 86400).fillna(0).astype('float32')
    m['meta_history_months'] = g.groupby('site_id').ts.agg(lambda x: x.dt.month.nunique()).reindex(s.index, fill_value=0).astype('float32')
    cell = g.groupby(['site_id', g.ts.dt.month, g.ts.dt.hour]).size()
    m['meta_month_hour_cells15'] = cell.ge(15).groupby(level=0).sum().reindex(s.index, fill_value=0).astype('float32')
    m['meta_orientation_eligible'] = s.index.isin(ori.index).astype('float32')
    m['meta_orientation_r2'] = ori.r2.reindex(s.index).astype('float32')
    m['meta_orientation_cells'] = ori.n.reindex(s.index, fill_value=0).astype('float32')
    month = g.groupby(['site_id', g.ts.dt.month]).size().unstack(fill_value=0).reindex(index=s.index, columns=range(1, 13), fill_value=0).fillna(0)
    m['meta_history_cv_month_hours'] = (month.std(axis=1, ddof=0) / month.mean(axis=1).replace(0, _hgb_np.nan)).astype('float32')
    m = m[_hgb_METADATA_COLUMNS]
    return m

def _hgb_calibration(cutoff, raw, s, signature):
    """cutoff보다 7시간 전까지의 자료로 물리 파라미터·메타데이터를 적합한다.
    운량 곡선은 해당 기준 시각의 방향 파라미터와 최대 400,000행을 쓴다."""
    folder = _hgb_CACHE / 'calibration' / cutoff
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / 'manifest.json'
    origin = _hgb_origin_for(cutoff)
    if manifest_path.exists():
        info = _hgb_json.loads(manifest_path.read_text(encoding='utf-8'))
        ori = _hgb_pd.read_csv(folder / 'orientation.csv', index_col=0)
        md = _hgb_pd.read_parquet(folder / 'metadata.parquet').set_index('site_id')
        return (ori, {key: tuple(value) for key, value in info['curves'].items()}, md, info)
    g = _hgb_generation_before(origin)
    g['cf'] = g.energy / g.site_id.map(s.capacity_kw)
    ow = _hgb_pd.read_parquet(_hgb_DATA / 'train' / 'observed_wa.parquet', columns=['wa_station', 'ts', 'wa_temp'])
    ow['ts'] = ow.ts.astype(_hgb_TS)
    ow = ow.loc[(ow.ts <= origin) & ow.wa_temp.between(-40, 50)].copy()
    tclim = ow.groupby(['wa_station', ow.ts.dt.month, ow.ts.dt.hour]).wa_temp.mean()
    eligible = [(sid, d) for sid, d in g.groupby('site_id') if len(d) >= 24 * 60]
    started = _hgb_time.perf_counter()
    _hgb_log(f'fit {cutoff} orientation on {len(eligible)} sites; origin={origin}')
    ori = _hgb_pd.DataFrame(_hgb_Parallel(n_jobs=_hgb_N_JOBS)((_hgb_delayed(_hgb_fit_site_fast)(sid, d[['ts', 'cf']], s.lat[sid], s.lon[sid], s.wa_station[sid], tclim, 0.95, 3.0) for sid, d in eligible)))
    md = _hgb_metadata(cutoff, ori, s, g)
    miss = s.index.difference(ori.index)
    if len(miss):
        full = _hgb_direction_full(s).reindex(miss).dropna(subset=['az'])
        mean = ori[['tilt', 'az']].groupby(_hgb_direction(ori.az), observed=True).mean()
        fill = mean.reindex(_hgb_direction(full.az)).set_index(full.index).assign(k=ori.k.median(), r2=_hgb_np.nan, n=0)
        ori = _hgb_pd.concat([ori, fill])
        _hgb_log(f'{cutoff}: {len(fill)} sites filled by direction class')
    pre = raw.loc[(raw.split == 'train') & (raw.ts <= origin) & (raw.zen < 70)].copy()
    pre = pre.loc[~_hgb_in_outage(pre, g.attrs['outage_days'])]
    eligible_rows, eligible_max = (len(pre), pre.ts.max())
    pre = pre.sample(min(400000, eligible_rows), random_state=0)
    sample_max = pre.ts.max()
    curves = _hgb_fit_curves(pre, ori, s)
    info = {'cutoff': cutoff, 'origin_inclusive': origin.isoformat(), 'generation_label_max_ts': g.ts.max().isoformat(), 'observed_temperature_label_max_ts': ow.ts.max().isoformat(), 'curve_eligible_label_max_ts': eligible_max.isoformat(), 'curve_sample_label_max_ts': sample_max.isoformat(), 'curve_eligible_rows': eligible_rows, 'curve_sample_rows': len(pre), 'orientation_sites': int(ori.r2.notna().sum()), 'direction_filled_sites': int(ori.r2.isna().sum()), 'outage_days': len(g.attrs['outage_days']), 'curves': {key: list(value) for key, value in curves.items()}, 'source_signature': signature, 'fit_seconds': _hgb_time.perf_counter() - started}
    ori.to_csv(folder / 'orientation.csv')
    _hgb_write_frame(folder / 'metadata.parquet', md.rename_axis('site_id').reset_index())
    _hgb_write_json(manifest_path, info)
    del g, ow, pre, tclim, eligible
    _hgb_gc.collect()
    return (ori, curves, md, info)

def _hgb_target_day(ts):
    return (ts - _hgb_pd.Timedelta(hours=1)).dt.normalize()

def _hgb_surface_press_days(f, col):
    """대상일별로 A 예보 기압이 지면기압인가: 같은 시각 지점 간 표준편차의 일 중앙값 > PRESS_SPREAD_HPA"""
    spread = f.groupby('ts')[col].std()
    daily = spread.groupby(_hgb_target_day(spread.index.to_series())).median()
    return daily > _hgb_PRESS_SPREAD_HPA

def _hgb_delta(f, st, col, hours, regime=None):
    """같은 지점 예보의 hours시간 변화량 v(t) − v(t−hours). t−hours는 더 이른 발행분이거나 같은 발행분.
    regime(대상일 → 정의)이 있으면 두 시각의 정의가 다를 때 결측"""
    prev = f[[st, 'ts', col]].assign(ts=f.ts + _hgb_pd.Timedelta(hours=hours)).rename(columns={col: '_prev'})
    x = f[[st, 'ts', col]].merge(prev, on=[st, 'ts'], how='left')
    x['_d'] = x[col] - x.pop('_prev')
    if regime is not None:
        now = regime.reindex(_hgb_target_day(x.ts)).to_numpy()
        before = regime.reindex(_hgb_target_day(x.ts - _hgb_pd.Timedelta(hours=hours))).to_numpy()
        x.loc[now != before, '_d'] = _hgb_np.nan
    return x[[st, 'ts', '_d']]

def _hgb_forecast_dynamics(m):
    """기압 → 24시간 변화량(정의 변경 경계는 결측), 기상 24·3시간 변화량 추가. 모두 예보만 사용"""
    for rnd in (17, 10):
        f = _hgb_forecast('wa', rnd)
        col = f'r{rnd}_wa_ground_press'
        regime = _hgb_surface_press_days(f, col)
        if regime.any():
            _hgb_log(f'r{rnd} A pressure: surface-pressure target days from {regime[regime].index.min().date()} ({int(regime.sum())} days)')
        for hours, name in ((24, col), (3, f'{col}_d3')):
            if hours == 3 and rnd == 10:
                continue
            d = _hgb_delta(f, 'wa_station', col, hours, regime).rename(columns={'_d': '_new'})
            m = m.merge(d, on=['wa_station', 'ts'], how='left', sort=False)
            m[name] = m.pop('_new')
    for provider in ('wa', 'wb'):
        f = _hgb_forecast(provider, 17)
        for p, var, hours in [(p, v, 24) for p, v in _hgb_D24_VARS] + [(p, v, 3) for p, v in _hgb_D3_VARS if v != 'wa_ground_press']:
            if p != provider:
                continue
            col = f'r17_{var}'
            d = _hgb_delta(f, f'{provider}_station', col, hours).rename(columns={'_d': f'{col}_d{hours}'})
            m = m.merge(d, on=[f'{provider}_station', 'ts'], how='left', sort=False)
    return m

def _hgb_raw_master(signature):
    """과거는 실적이 있는 행, 평가는 전체 키의 낮 행을 유지하며 같은 대상일의 제공 예보·문맥을 붙인다.
    평가 정답은 결측으로 두고, 물리 피처는 기준 시각별로 따로 적합한다."""
    path = _hgb_CACHE / 'known_daylight.parquet'
    manifest_path = path.with_suffix('.json')
    if path.exists() and manifest_path.exists():
        info = _hgb_json.loads(manifest_path.read_text(encoding='utf-8'))
        return (_hgb_pd.read_parquet(path), info)
    s, g = (_hgb_sites(), _hgb_generation())
    train = g.assign(cf=g.energy / g.site_id.map(s.capacity_kw), split='train')[['site_id', 'ts', 'cf', 'split']]
    times = _hgb_pd.DatetimeIndex(_hgb_test_times())
    test = _hgb_pd.MultiIndex.from_product([s.index, times], names=['site_id', 'ts']).to_frame(index=False).assign(cf=_hgb_np.nan, split='test')
    m = _hgb_pd.concat([train, test], ignore_index=True)
    m['ts'] = m.ts.astype(_hgb_TS)
    parts = list(m.groupby('site_id', sort=False))
    cs = _hgb_Parallel(n_jobs=_hgb_N_JOBS)((_hgb_delayed(_hgb_clear_sky)(s.lat[sid], s.lon[sid], d.ts) for sid, d in parts))
    idx = _hgb_np.concatenate([d.index.to_numpy() for _, d in parts])
    m.loc[idx, 'ghi_cs'] = _hgb_np.concatenate([part[0] for part in cs])
    m.loc[idx, 'zen'] = _hgb_np.concatenate([part[1] for part in cs])
    m = m.loc[m.ghi_cs > 0].reset_index(drop=True)
    del train, test, g, parts, cs, idx
    _hgb_gc.collect()
    m['wa_station'], m['wb_station'] = (m.site_id.map(s.wa_station), m.site_id.map(s.wb_station))
    for provider, rnd in [('wa', 17), ('wa', 10), ('wb', 17), ('wb', 10)]:
        m = m.merge(_hgb_forecast(provider, rnd), on=[f'{provider}_station', 'ts'], how='left', sort=False)
    m['cA'], m['cB'] = (m.r17_wa_cloud / 100, m.r17_wb_cloud / 100)
    m['cAB'] = m[['cA', 'cB']].mean(axis=1)
    m['ta'], m['ws'] = (m.r17_wa_temp, m.r17_wa_wind_speed)
    n_rows = len(m)
    m = _hgb_forecast_dynamics(m)
    assert len(m) == n_rows, '예보 변화량 결합 후 행 수가 바뀌었다'
    h, dy = (m.ts.dt.hour + 0.5, m.ts.dt.dayofyear)
    m = m.assign(h_sin=_hgb_np.sin(2 * _hgb_np.pi * h / 24), h_cos=_hgb_np.cos(2 * _hgb_np.pi * h / 24), d_sin=_hgb_np.sin(2 * _hgb_np.pi * dy / 365), d_cos=_hgb_np.cos(2 * _hgb_np.pi * dy / 365), lat=m.site_id.map(s.lat), lon=m.site_id.map(s.lon), cap=m.site_id.map(s.capacity_kw), dpd_b=m.r17_wb_temp - m.r17_wb_dew_point, dcloud_A=m.r17_wa_cloud - m.r10_wa_cloud, dcloud_AB=m.r17_wa_cloud - m.r17_wb_cloud)
    known = _hgb_known_context(m[['site_id', 'ts']])
    m = _hgb_pd.concat([m, known[_hgb_CONTEXT_COLUMNS]], axis=1)
    test_keys = m.loc[m.split.eq('test'), ['site_id', 'ts']]
    test_key_sha256 = _hgb_hashlib.sha256(_hgb_pd.util.hash_pandas_object(test_keys, index=False).to_numpy().tobytes()).hexdigest()
    info = {'source_signature': signature, 'rows': len(m), 'test_daylight_rows': int(m.split.eq('test').sum()), 'test_daylight_key_sha256': test_key_sha256, 'final_full_site_hours': 253 * 8760, 'missing_generation_imputed': False, 'forecast_missing_rows_dropped': False, 'nighttime_policy': 'ghi_cs<=0 excluded; downstream restores provided hourly axis as zero', 'target_day': '(ts-1h).normalize()', 'context_cross_day_leads': False, 'key_sha256': _hgb_hashlib.sha256(_hgb_pd.util.hash_pandas_object(m[['site_id', 'ts']], index=False).to_numpy().tobytes()).hexdigest()}
    _hgb_write_frame(path, m)
    _hgb_write_json(manifest_path, info)
    return (m, info)

def _hgb_build(cutoff, inner_cutoff=None, jobs=4, source_sha=_SOURCE_SHA256):
    """예보·물리·문맥 피처를 구성하고 내부 적합에는 inner_ 물리·메타 열을 대신 쓴다.
    평가 행 순서를 유지하며, origin 이후 대상일 자정까지의 학습 공백을 제거한다."""
    global _hgb_N_JOBS
    _hgb_N_JOBS = max(1, int(jobs))
    cutoff = _hgb_cut_name(cutoff)
    defaults = {'2024-06-01': '2023-06-01', '2025-06-01': '2024-06-01', '2025-03-01': '2023-06-01'}
    inner_cutoff = _hgb_cut_name(inner_cutoff or defaults.get(cutoff, _hgb_stamp(cutoff) - _hgb_pd.DateOffset(years=1)))
    _hgb_CACHE.mkdir(parents=True, exist_ok=True)
    signature = _hgb_source_signature(source_sha)
    path = _hgb_CACHE / f'features_{cutoff}_inner_{inner_cutoff}.parquet'
    manifest_path = path.with_suffix('.json')
    if path.exists() and manifest_path.exists():
        info = _hgb_json.loads(manifest_path.read_text(encoding='utf-8'))
        m = _hgb_pd.read_parquet(path)
        m.attrs['strict_context'] = info['contract']
        return m
    raw, raw_info = _hgb_raw_master(signature)
    s = _hgb_sites()
    frames = [raw]
    calibrations = {}
    for prefix, cut in (('', cutoff), ('inner_', inner_cutoff)):
        ori, curves, md, calibration_info = _hgb_calibration(cut, raw, s, signature)
        physical = _hgb_per_site(raw, ori, s, curves).reindex(raw.index)
        physical['cs_cf'] = physical.cs_cf.fillna(physical.kk * physical.poa_cs / 1000)
        physical = physical[_hgb_PHYSICAL_COLUMNS].rename(columns=lambda c: prefix + c)
        metadata = md.reindex(raw.site_id).reset_index(drop=True).rename(columns=lambda c: prefix + c)
        frames.extend([physical, metadata])
        calibrations['inner' if prefix else 'outer'] = calibration_info
        del ori, curves, md
        _hgb_gc.collect()
    m = _hgb_pd.concat(frames, axis=1)
    base = _hgb_BASE_FIXED + [c for c in m if c.startswith('r17_')] + [c for c in m if c.startswith('r10_')]
    outer_origin = _hgb_origin_for(cutoff)
    gap = m.split.eq('train') & m.ts.gt(outer_origin) & m.ts.le(_hgb_stamp(cutoff))
    removed = int(gap.sum())
    m = m.loc[~gap].reset_index(drop=True)
    g_outer = _hgb_generation()
    od = _hgb_outage_days(g_outer.loc[g_outer.ts <= outer_origin], s.capacity_kw)
    drop = m.split.eq('train') & m.ts.le(outer_origin) & _hgb_in_outage(m, od)
    removed_outage = int(drop.sum())
    m = m.loc[~drop].reset_index(drop=True)
    _hgb_log(f'removed {removed_outage:,} training rows on {len(od)} outage site-days')
    times = _hgb_pd.DatetimeIndex(_hgb_test_times())
    contract = {'outer_cutoff': _hgb_stamp(cutoff).isoformat(), 'outer_origin': outer_origin.isoformat(), 'inner_cutoff': _hgb_stamp(inner_cutoff).isoformat(), 'inner_origin': _hgb_origin_for(inner_cutoff).isoformat(), 'training_filter': 'ts<=origin; observed labels only', 'validation_filter': 'inner_cutoff<ts<=outer_origin', 'evaluation_filter': 'cutoff<ts<=end; observed rows only', 'base_numeric_columns': base, 'context_columns': _hgb_CONTEXT_COLUMNS, 'metadata_columns': _hgb_METADATA_COLUMNS, 'categorical_columns': _hgb_CATEGORICAL_COLUMNS, 'physical_columns': _hgb_PHYSICAL_COLUMNS, 'inner_replacement_prefix': 'inner_', 'outer_input_count': len(base) + len(_hgb_CONTEXT_COLUMNS) + len(_hgb_METADATA_COLUMNS), 'inner_replacement_count': 35, 'removed_outer_training_gap_rows': removed, 'removed_outage_training_rows': removed_outage, 'final_sites': s.index.tolist(), 'final_ts': times.map(lambda t: t.isoformat()).tolist(), 'final_site_count': 253, 'final_hour_count': 8760, 'test_daylight_rows': raw_info['test_daylight_rows'], 'test_daylight_key_sha256': raw_info['test_daylight_key_sha256'], 'final_nighttime_prediction': 0.0, 'missing_generation_imputed': False, 'forecast_missing_rows_dropped': False, 'context_cross_day_leads': False, 'label_maxima': {label: {key: value for key, value in report.items() if key.endswith('label_max_ts')} for label, report in calibrations.items()}}
    m.attrs['strict_context'] = contract
    info = {'source_signature': signature, 'contract': contract, 'raw_master': raw_info, 'calibrations': calibrations, 'rows': len(m), 'test_daylight_rows': int(m.split.eq('test').sum())}
    _hgb_write_frame(path, m)
    _hgb_write_json(manifest_path, info)
    _hgb_log(f'saved {path.name}: {len(m):,} rows; {len(base) + len(_hgb_CONTEXT_COLUMNS)} HGB inputs + inner35 replacements')
    return m


from pathlib import Path as _response_Path
import hashlib as _response_hashlib
import json as _response_json
import time as _response_time
import numpy as _response_np
import pandas as _response_pd
import pyarrow.parquet as _response_pq
_response_ROOT = _response_Path(__file__).resolve().parents[2]
_response_DATA = _response_ROOT / 'OIBC_2026_DATA' / 'handover 2' / '01_participant_dataset'
_response_CACHE = _response_Path(__file__).resolve().parent / 'cache' / 'hybrid_context_raw_v1'
_response_HOUR_NS = 3600000000000
_response_ROUNDS = (10, 17)
_response_SCHEMA_VERSION = 1
_response_RESPONSE_CACHE = _response_Path(__file__).resolve().parent / 'cache' / 'hybrid_context_response_v1'
_response_RESPONSE_FEATURES = ('normal_south', 'normal_west', 'normal_up', 'gain', 'season_sin', 'season_cos', 'log1p_observed_hours', 'log1p_clear_hours', 'season_coverage', 'shrink_confidence')
_response_A_CHANNELS = ('wa_cloud', 'wa_temp', 'wa_humidity', 'wa_ground_press', 'wa_wind_speed', 'wa_wind_dir_sin', 'wa_wind_dir_cos', 'wa_rain', 'wa_snow')
_response_B_CHANNELS = ('wb_temp', 'wb_feel_temp', 'wb_wet_bulb_temp', 'wb_dew_point', 'wb_wind_speed', 'wb_wind_dir_sin', 'wb_wind_dir_cos', 'wb_wind_gust_spd', 'wb_rel_hum', 'wb_vis', 'wb_ceiling', 'wb_uv_idx', 'wb_precip_prob', 'wb_rain_prob', 'wb_snow_prob', 'wb_ice_prob', 'wb_total_liq', 'wb_rain', 'wb_snow', 'wb_ice', 'wb_cloud')
_response_STATIC_CHANNELS = ('lat', 'lon', 'capacity_kw', 'wa_dist_km', 'wb_dist_km')
_response_GEOMETRY_CHANNELS = ('cos_zenith', 'sin_azimuth', 'cos_azimuth', 'ghi_clear_kwm2', 'g0h_scaled', 'daylight_fraction')

def _response_stamp(value):
    t = _response_pd.Timestamp(value)
    return t.tz_localize('Asia/Seoul') if t.tzinfo is None else t.tz_convert('Asia/Seoul')

def _response_sha(path):
    digest = _response_hashlib.sha256()
    with _response_Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def _response_source_files(include_test):
    names = ['sites.csv', 'train/smp.csv', 'train/generation.parquet', 'train/forecast_wa.parquet', 'train/forecast_wb.parquet']
    if include_test:
        names += ['smp.csv', 'test/forecast_wa.parquet', 'test/forecast_wb.parquet']
    return [_response_DATA / name for name in names]

def _response_paths(include_test, source_sha=_SOURCE_SHA256):
    sources = {str(p.relative_to(_response_DATA)): {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in _response_source_files(include_test)}
    signature = {'schema_version': _response_SCHEMA_VERSION, 'include_test': include_test, 'source_sha256': source_sha, 'sources': sources}
    key = _response_hashlib.sha256(_response_json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    stem = _response_CACHE / f"raw_{('all' if include_test else 'train')}_{key}"
    return (stem.with_suffix('.npz'), stem.with_suffix('.json'), signature)

def _response_time_axis(include_test):
    """날·시각 축과 학습 기간 정산 가중 (SMP × k). 평가 기간 smp.csv 는 시각 열만 읽고, 평가 기간 날의 가중은 빈 값 (NaN) 으로 둔다."""
    historical = _response_pd.read_csv(_response_DATA / 'train' / 'smp.csv')
    stamps = [historical.ts]
    if include_test:
        stamps.append(_response_pd.read_csv(_response_DATA / 'smp.csv', usecols=['ts']).ts)
    ts = _response_pd.DatetimeIndex(_response_pd.to_datetime(_response_pd.concat(stamps, ignore_index=True), utc=True)).tz_convert('Asia/Seoul')
    times_ns = ts.as_unit('ns').asi8.reshape(-1, 24)
    days = (ts[::24] - _response_pd.Timedelta(hours=1)).tz_localize(None).to_numpy(dtype='datetime64[D]')
    n = len(historical)
    k = _response_np.where((ts.hour[:n] >= 11) & (ts.hour[:n] <= 15), 3.0, 1.0).astype(_response_np.float64)
    weight = _response_np.full(len(ts), _response_np.nan, dtype=_response_np.float64)
    weight[:n] = historical.smp.to_numpy(dtype=_response_np.float64) * k
    return {'days': days, 'times_ns': times_ns, 'weight': weight.reshape(-1, 24)}

def _response_forecast_values(frame, channels):
    """파일의 단위를 맞추고 고정된 넓은 물리 범위 밖의 값만 결측으로 둔다."""
    values = _response_np.empty((len(frame), len(channels)), dtype=_response_np.float32)
    for column, channel in enumerate(channels):
        wind_component = channel.endswith('_sin') or channel.endswith('_cos')
        raw_name = channel.rsplit('_', 1)[0] if wind_component else channel
        x = frame[raw_name].to_numpy(dtype=_response_np.float32, copy=True)
        if wind_component:
            valid = _response_np.isfinite(x) & (x >= 0) & (x <= 360)
            x = (_response_np.sin if channel.endswith('_sin') else _response_np.cos)(_response_np.deg2rad(x))
        elif channel.endswith('cloud') or channel.endswith('_prob') or channel == 'wb_rel_hum':
            valid = _response_np.isfinite(x) & (x >= 0) & (x <= 100)
            x /= 100.0
        elif channel == 'wa_humidity':
            valid = _response_np.isfinite(x) & (x >= 0) & (x <= 110)
            x /= 100.0
        elif 'temp' in channel or channel == 'wb_dew_point':
            valid = _response_np.isfinite(x) & (x >= -100) & (x <= 100)
        elif 'wind_speed' in channel or channel == 'wb_wind_gust_spd':
            if channel.startswith('wb_'):
                x /= 3.6
            valid = _response_np.isfinite(x) & (x >= 0) & (x <= 150)
        elif channel == 'wa_ground_press':
            valid = _response_np.isfinite(x) & (x >= 800) & (x <= 1200)
        elif channel == 'wb_uv_idx':
            valid = _response_np.isfinite(x) & (x >= 0) & (x <= 30)
        elif channel == 'wb_vis':
            valid = _response_np.isfinite(x) & (x >= 0) & (x <= 1000)
        elif channel == 'wb_ceiling':
            valid = _response_np.isfinite(x) & (x >= 0) & (x <= 100000)
        else:
            valid = _response_np.isfinite(x) & (x >= 0) & (x < 9999)
            if channel == 'wb_snow':
                x *= 10.0
        x[~valid] = _response_np.nan
        values[:, column] = x
    return values

def _response_forecast(provider, days, times_ns, stations, include_test):
    """회차·시각을 그대로 배정하며 비정시각 예보를 다른 시간으로 옮기지 않는다."""
    channels = _response_A_CHANNELS if provider == 'wa' else _response_B_CHANNELS
    shape = (len(days), len(stations), 2, 24)
    result = _response_np.full(shape + (len(channels),), _response_np.nan, dtype=_response_np.float32)
    flat = result.reshape(-1, len(channels))
    seen = _response_np.zeros(shape, dtype=bool).reshape(-1)
    lookup = {name: i for i, name in enumerate(stations)}
    station_name = f'{provider}_station'
    raw_columns = list(dict.fromkeys((c.rsplit('_', 1)[0] if c.endswith(('_sin', '_cos')) else c for c in channels)))
    info = {'source_rows': 0, 'off_hour_rows': 0, 'duplicate_keys': 0, 'outside_axis_or_unknown_keys': 0}
    for split in ('train', 'test') if include_test else ('train',):
        path = _response_DATA / split / f'forecast_{provider}.parquet'
        for batch in _response_pq.ParquetFile(path).iter_batches(batch_size=131072, columns=[station_name, 'round', 'ts'] + raw_columns):
            frame = batch.to_pandas()
            ns = _response_pd.DatetimeIndex(frame.ts).as_unit('ns').asi8
            location = (ns - times_ns[0, 0]) // _response_HOUR_NS
            station = frame[station_name].map(lookup).fillna(-1).to_numpy(dtype=_response_np.int64)
            rnd = frame['round'].map({10: 0, 17: 1}).fillna(-1).to_numpy(dtype=_response_np.int64)
            exact = (ns - times_ns[0, 0]) % _response_HOUR_NS == 0
            inside = (location >= 0) & (location < len(days) * 24) & (station >= 0) & (rnd >= 0)
            info['source_rows'] += len(frame)
            info['off_hour_rows'] += int((~exact).sum())
            info['outside_axis_or_unknown_keys'] += int((~inside).sum())
            selected = _response_np.flatnonzero(exact & inside)
            loc = location[selected]
            linear = ((loc // 24 * len(stations) + station[selected]) * 2 + rnd[selected]) * 24 + loc % 24
            _, first = _response_np.unique(linear, return_index=True)
            info['duplicate_keys'] += len(linear) - len(first)
            selected, linear = (selected[first], linear[first])
            new = ~seen[linear]
            info['duplicate_keys'] += int((~new).sum())
            selected, linear = (selected[new], linear[new])
            flat[linear] = _response_forecast_values(frame.iloc[selected], channels)
            seen[linear] = True
    mask = _response_np.isfinite(result)
    info['missing_keys'] = int((~seen).sum())
    info['valid_values_per_channel'] = mask.sum(axis=(0, 1, 2, 3)).tolist()
    return (result, mask, info)

def _response_geometry(days, times_ns, latitude, longitude):
    """제공 좌표와 고정 대기 가정으로 우측닫힘 구간의 여섯 중간 시각을 계산한다."""
    result = _response_np.empty((len(days), len(latitude), 24, len(_response_GEOMETRY_CHANNELS)), dtype=_response_np.float32)
    lat = _response_np.deg2rad(latitude)[None, :]
    lon = longitude[None, :]
    offsets = ((_response_np.arange(6) + 0.5) * _response_HOUR_NS / 6 - _response_HOUR_NS).astype(_response_np.int64)
    for start in range(0, len(days), 14):
        stop = min(start + 14, len(days))
        sub = (times_ns[start:stop, :, None] + offsets).reshape(-1)
        t = _response_pd.to_datetime(sub, utc=True)
        doy = t.dayofyear.to_numpy()[:, None]
        hours = (t.hour + t.minute / 60 + t.second / 3600).to_numpy()[:, None]
        g = 2 * _response_np.pi * (doy - 1) / 365
        decl = 0.006918 - 0.399912 * _response_np.cos(g) + 0.070257 * _response_np.sin(g) - 0.006758 * _response_np.cos(2 * g) + 0.000907 * _response_np.sin(2 * g) - 0.002697 * _response_np.cos(3 * g) + 0.00148 * _response_np.sin(3 * g)
        eot = 229.18 * (7.5e-05 + 0.001868 * _response_np.cos(g) - 0.032077 * _response_np.sin(g) - 0.014615 * _response_np.cos(2 * g) - 0.040849 * _response_np.sin(2 * g))
        ha = (15 * (hours - 12) + lon + eot / 4 + 180) % 360 - 180
        cosz = _response_np.clip(_response_np.sin(lat) * _response_np.sin(decl) + _response_np.cos(lat) * _response_np.cos(decl) * _response_np.cos(_response_np.deg2rad(ha)), -1, 1)
        zen = _response_np.rad2deg(_response_np.arccos(cosz))
        with _response_np.errstate(invalid='ignore', divide='ignore'):
            cosa = (cosz * _response_np.sin(lat) - _response_np.sin(decl)) / (_response_np.sqrt(_response_np.maximum(1 - cosz * cosz, 0)) * _response_np.cos(lat))
        cosa = _response_np.nan_to_num(_response_np.clip(cosa, -1, 1), nan=1.0)
        sina = _response_np.sqrt(_response_np.maximum(1 - cosa * cosa, 0)) * _response_np.sign(ha)
        z = _response_np.minimum(zen, 90)
        am = 1 / (_response_np.cos(_response_np.deg2rad(z)) + 0.50572 * (6.07995 + 90 - z) ** (-1.6364)) * _response_np.exp(-100 / 8434.5)
        ghi = (5.09e-05 * 100 + 0.868) * 1361 * (1 + 0.033 * _response_np.cos(2 * _response_np.pi * doy / 365)) * cosz * _response_np.exp(-(3.92e-05 * 100 + 0.0387) * am * (_response_np.exp(-100 / 8000) + _response_np.exp(-100 / 1250) * 2)) * _response_np.exp(0.01 * am ** 1.8)
        ghi = _response_np.where(cosz > 0, _response_np.maximum(ghi, 0), 0.0)
        g0h = (1 + 0.033 * _response_np.cos(2 * _response_np.pi * doy / 365)) * _response_np.maximum(cosz, 0)
        for channel, values in enumerate((cosz, sina, cosa, ghi / 1000, g0h, (cosz > 0).astype(float))):
            result[start:stop, :, :, channel] = values.reshape(stop - start, 24, 6, len(latitude)).mean(2).transpose(0, 2, 1)
    return result

def _response_targets(times_ns, site_ids, capacities):
    """관측 발전량만 CF로 배정하며 없는 발전소·시간의 NaN을 보존한다."""
    target = _response_np.full((len(times_ns), len(site_ids), 24), _response_np.nan, dtype=_response_np.float64)
    frame = _response_pd.read_parquet(_response_DATA / 'train' / 'generation.parquet')
    ns = _response_pd.DatetimeIndex(frame.ts).as_unit('ns').asi8
    location = (ns - times_ns[0, 0]) // _response_HOUR_NS
    site = frame.site_id.map({name: i for i, name in enumerate(site_ids)}).to_numpy(dtype=_response_np.int64)
    target[location // 24, site, location % 24] = frame.energy.to_numpy(dtype=_response_np.float64) / capacities[site]
    info = {'source_rows': len(frame), 'observed_cells': int(_response_np.isfinite(target).sum()), 'raw_generation_max_ts': _response_pd.Timestamp(ns.max(), tz='UTC').tz_convert('Asia/Seoul').isoformat(), 'missing_target_policy': 'NaN; no zero fill; no target clipping'}
    return (target, _response_np.isfinite(target), info)

def _response_prepare_raw(include_test=False, source_sha=_SOURCE_SHA256):
    """입력 자료의 서명별 배열 캐시와 출처 기록을 생성하고 두 절대 경로를 반환한다."""
    pack_path, manifest_path, signature = _response_paths(include_test, source_sha)
    if pack_path.exists() and manifest_path.exists():
        return (str(pack_path.resolve()), str(manifest_path.resolve()))
    started = _response_time.perf_counter()
    _response_CACHE.mkdir(parents=True, exist_ok=True)
    sites = _response_pd.read_csv(_response_DATA / 'sites.csv').sort_values('site_id', kind='stable')
    site_ids = sites.site_id.to_numpy(dtype='U5')
    capacities = sites.capacity_kw.to_numpy(dtype=_response_np.float64)
    station_a_ids = _response_np.array(sorted(sites.wa_station.unique()), dtype='U5')
    station_b_ids = _response_np.array(sorted(sites.wb_station.unique()), dtype='U5')
    pack = _response_time_axis(include_test)
    pack.update({'site_ids': site_ids, 'capacities': capacities, 'station_a_ids': station_a_ids, 'station_b_ids': station_b_ids, 'station_a_index': sites.wa_station.map({s: i for i, s in enumerate(station_a_ids)}).to_numpy(dtype=_response_np.int16), 'station_b_index': sites.wb_station.map({s: i for i, s in enumerate(station_b_ids)}).to_numpy(dtype=_response_np.int16), 'site_static': _response_np.column_stack((sites.lat, sites.lon, capacities, sites.wa_dist / 1000, sites.wb_dist / 1000)).astype(_response_np.float32)})
    pack['a_forecast'], pack['a_mask'], a_info = _response_forecast('wa', pack['days'], pack['times_ns'], station_a_ids, include_test)
    print(f'[site_response] A ready {_response_time.perf_counter() - started:.1f}s', flush=True)
    pack['b_forecast'], pack['b_mask'], b_info = _response_forecast('wb', pack['days'], pack['times_ns'], station_b_ids, include_test)
    print(f'[site_response] B ready {_response_time.perf_counter() - started:.1f}s', flush=True)
    pack['geometry'] = _response_geometry(pack['days'], pack['times_ns'], sites.lat.to_numpy(), sites.lon.to_numpy())
    pack['target_cf'], pack['actual_mask'], target_info = _response_targets(pack['times_ns'], site_ids, capacities)
    _response_np.savez(pack_path, **pack)
    sources = signature['sources']
    for name in sources:
        sources[name]['sha256'] = _response_sha(_response_DATA / name)
    manifest = {**signature, 'pack_path': str(pack_path.resolve()), 'pack_sha256': _response_sha(pack_path), 'arrays': {name: {'shape': list(value.shape), 'dtype': str(value.dtype)} for name, value in pack.items()}, 'a_channels': list(_response_A_CHANNELS), 'b_channels': list(_response_B_CHANNELS), 'static_channels': list(_response_STATIC_CHANNELS), 'geometry_channels': list(_response_GEOMETRY_CHANNELS), 'rounds': list(_response_ROUNDS), 'timezone': 'Asia/Seoul', 'times_ns_timezone': 'UTC', 'target_day': '(ts-1 hour).date in KST; slots0..23 are01..24', 'forecast_a': a_info, 'forecast_b': b_info, 'targets': target_info, 'forecast_mask': 'finite original forecast after fixed units/ranges, before any fill', 'forecast_scaler_fit': False, 'actual_weather_read': False, 'target_as_feature': False, 'physical_label_fit': False, 'current_group_as_feature': False, 'geometry_constants': {'linke_turbidity': 3.0, 'altitude_m': 100.0, 'hour_substeps': 6}, 'units': {'percent': 'fraction; A humidity104% retained as1.04', 'b_wind': 'm/s', 'b_snow': 'mm', 'distance': 'km', 'ceiling': 'm;9144 retained'}, 'bytes_uncompressed': sum((v.nbytes for v in pack.values())), 'prepare_seconds': _response_time.perf_counter() - started}
    manifest_path.write_text(_response_json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(f"[site_response] cache {pack_path.name} {manifest['prepare_seconds']:.1f}s", flush=True)
    return (str(pack_path.resolve()), str(manifest_path.resolve()))

def _response_raw_cache_paths(include_test, source_sha=_SOURCE_SHA256):
    """같은 원자료 서명의 기존 배열은 데이터로만 읽고, 없으면 독립 생성한다."""
    own_pack, own_manifest, _ = _response_paths(include_test, source_sha)
    if own_pack.exists() and own_manifest.exists():
        return (str(own_pack.resolve()), str(own_manifest.resolve()))
    previous = _response_Path(__file__).resolve().parent / 'cache' / 'forecast_tensor_v1'
    prefix = 'raw_all_' if include_test else 'raw_train_'
    expected = {str(p.relative_to(_response_DATA)): (p.stat().st_size, p.stat().st_mtime_ns) for p in _response_source_files(include_test)}
    for manifest_path in sorted(previous.glob(prefix + '*.json')):
        info = _response_json.loads(manifest_path.read_text(encoding='utf8'))
        same = info.get('include_test') == include_test and info.get('a_channels') == list(_response_A_CHANNELS) and (info.get('b_channels') == list(_response_B_CHANNELS)) and (info.get('geometry_channels') == list(_response_GEOMETRY_CHANNELS)) and (info.get('rounds') == list(_response_ROUNDS))
        same = same and all(((info.get('sources', {}).get(k, {}).get('size'), info.get('sources', {}).get(k, {}).get('mtime_ns')) == v for k, v in expected.items()))
        pack_path = manifest_path.with_suffix('.npz')
        if same and pack_path.exists():
            return (str(pack_path.resolve()), str(manifest_path.resolve()))
    return _response_prepare_raw(include_test, source_sha)

def _response_load_pack(include_test=False, source_sha=_SOURCE_SHA256):
    """정답 누락과 예보 회차를 보존한 원시 배열을 읽는다. 통계 적합은 하지 않는다."""
    pack_path, manifest_path = _response_raw_cache_paths(include_test, source_sha)
    with _response_np.load(pack_path, allow_pickle=False) as stored:
        pack = {name: stored[name] for name in stored.files}
    pack.update({'pack_path': pack_path, 'manifest_path': manifest_path, 'manifest': _response_json.loads(_response_Path(manifest_path).read_text(encoding='utf8'))})
    return pack

def _response_season(days):
    phase = 2 * _response_np.pi * (_response_np.asarray(days).astype('datetime64[D]').astype(_response_np.int64) % 365.2425) / 365.2425
    return _response_np.stack((_response_np.sin(phase), _response_np.cos(phase)), axis=-1)

def _response_irradiance(geometry, normal):
    """시간 평균 태양 벡터로 유효 경사면 출력을 근사한다. 실제 설비 형상은 뜻하지 않는다."""
    z = _response_np.clip(geometry[..., 0], 0.0, 1.0)
    horizontal = _response_np.sqrt(_response_np.maximum(1 - z * z, 0.0))
    projection = horizontal * geometry[..., 2] * normal[..., 0] + horizontal * geometry[..., 1] * normal[..., 1] + z * normal[..., 2]
    factor = 0.3 + 0.7 * _response_np.maximum(projection, 0.0) / _response_np.maximum(z, 0.12)
    return _response_np.where(geometry[..., 5] > 0, _response_np.maximum(geometry[..., 3], 0.0) * factor, 0.0)

def _response_profile(geometry, target, selected, month, season):
    """맑음 예보의 상위 출력 셀을 작은 방향 격자와 제한된 계절항에 적합한다."""
    day, slot = _response_np.nonzero(selected)
    keys = month[day] * 24 + slot
    cells, output, counts, phases = ([], [], [], [])
    for key in _response_np.unique(keys):
        chosen = keys == key
        if chosen.sum() < 4:
            continue
        di, hi = (day[chosen], slot[chosen])
        g = geometry[di, hi]
        ratio = target[di, hi] / g[:, 3]
        upper = _response_np.quantile(ratio, 0.8)
        if upper <= 1e-06:
            continue
        cell = _response_np.median(g, axis=0)
        cells.append(cell)
        output.append(upper * cell[3])
        counts.append(chosen.sum())
        phases.append(_response_np.mean(season[di], axis=0))
    if len(cells) < 8:
        return (None, len(cells))
    g, y = (_response_np.asarray(cells), _response_np.asarray(output))
    phases = _response_np.asarray(phases)
    use_season = len(_response_np.unique(month[day])) >= 6
    x = _response_np.column_stack((_response_np.ones(len(y)), phases)) if use_season else _response_np.ones((len(y), 1))
    weight = _response_np.sqrt(_response_np.asarray(counts, dtype=float))
    best_loss, best = (_response_np.inf, None)
    for tilt in (0, 15, 30, 45, 60):
        for azimuth in (0,) if tilt == 0 else (-60, -30, 0, 30, 60):
            beta, gamma = _response_np.deg2rad([tilt, azimuth])
            normal = _response_np.array([_response_np.sin(beta) * _response_np.cos(gamma), _response_np.sin(beta) * _response_np.sin(gamma), _response_np.cos(beta)])
            irradiance = _response_irradiance(g, normal)
            log_ratio = _response_np.log(y / _response_np.maximum(irradiance, 1e-06))
            robust = weight.copy()
            for _ in range(3):
                coef = _response_np.linalg.lstsq(x * robust[:, None], log_ratio * robust, rcond=None)[0]
                if use_season:
                    coef[1:] = _response_np.clip(coef[1:], -0.3, 0.3)
                    coef[0] = _response_np.average(log_ratio - x[:, 1:] @ coef[1:], weights=robust ** 2)
                coef[0] = _response_np.clip(coef[0], _response_np.log(0.05), _response_np.log(2.5))
                residual = log_ratio - x @ coef
                robust = weight * _response_np.sqrt(_response_np.minimum(1.0, 0.15 / _response_np.maximum(_response_np.abs(residual), 1e-06)))
            loss = _response_np.average(_response_np.where(_response_np.abs(residual) <= 0.15, 0.5 * residual ** 2, 0.15 * (_response_np.abs(residual) - 0.075)), weights=weight ** 2)
            if loss < best_loss:
                seasonal = coef[1:] if use_season else _response_np.zeros(2)
                best = _response_np.r_[normal, _response_np.exp(coef[0]), seasonal]
                best_loss = loss
    return (best, len(cells))

def _response_pooled(parameters):
    p = _response_np.median(parameters, axis=0)
    p[:3] /= _response_np.maximum(_response_np.linalg.norm(p[:3]), 1e-06)
    return p

def _response_mix(left, right, confidence):
    p = (1 - confidence) * left + confidence * right
    p[:3] /= _response_np.maximum(_response_np.linalg.norm(p[:3]), 1e-06)
    p[3] = _response_np.exp((1 - confidence) * _response_np.log(left[3]) + confidence * _response_np.log(right[3]))
    return p

def _response_apply_site_response(pack, response, days=None, shared=False):
    """과거에 고정한 응답을 지정한 날짜의 태양기하에 적용해 CF 기준 출력을 반환한다."""
    take = _response_np.arange(len(pack['days'])) if days is None else _response_np.asarray(days, dtype=int)
    params = response['parameters_shared'] if shared else response['parameters']
    result = _response_np.empty((len(take), len(pack['site_ids']), 24), dtype=_response_np.float32)
    for start in range(0, len(take), 32):
        selected = take[start:start + 32]
        geometry = _response_np.asarray(pack['geometry'][selected], dtype=float)
        normal = params[:3] if shared else params[:, :3][None, :, None, :]
        irradiance = _response_irradiance(geometry, normal)
        season = _response_season(pack['days'][selected])
        gain = params[3] if shared else params[:, 3][None, :, None]
        coefficients = params[4:6] if shared else params[:, 4:6]
        seasonal = (season @ coefficients)[:, None, None] if shared else (season @ coefficients.T)[:, :, None]
        result[start:start + len(selected)] = irradiance * gain * _response_np.exp(seasonal)
    return result

def _response_fit_site_response(pack, origin, source_sha=_SOURCE_SHA256):
    """기준 시각 이하의 비음수 관측만 유효 응답·공유 사전분포 적합에 사용한다."""
    started = _response_time.perf_counter()
    origin = _response_stamp(origin)
    target = _response_np.asarray(pack['target_cf'])
    geometry = _response_np.asarray(pack['geometry'])
    past = pack['times_ns'][:, None, :] <= origin.value
    observed = _response_np.isfinite(target) & (target >= 0) & past
    cloud_a = pack['a_forecast'][:, :, 1, :, 0][:, pack['station_a_index']]
    cloud_b = pack['b_forecast'][:, :, 1, :, -1][:, pack['station_b_index']]
    cloud = _response_np.fmax(cloud_a, cloud_b)
    clean = observed & (cloud <= 0.35) & (geometry[..., 0] >= 0.15) & (geometry[..., 3] >= 0.12) & (geometry[..., 5] > 0)
    hours = observed.sum(axis=(0, 2))
    clear_hours = clean.sum(axis=(0, 2))
    dates = _response_pd.DatetimeIndex(_response_np.asarray(pack['days']).astype('datetime64[ns]'))
    month = dates.month.to_numpy() - 1
    season = _response_season(pack['days'])
    month_count = _response_np.array([len(_response_np.unique(month[_response_np.any(clean[:, s], axis=1)])) for s in range(len(hours))])
    default = _response_np.r_[_response_np.sin(_response_np.deg2rad(30)), 0.0, _response_np.cos(_response_np.deg2rad(30)), 0.9, 0.0, 0.0]
    raw = _response_np.tile(default, (len(hours), 1))
    fitted = _response_np.zeros(len(hours), dtype=bool)
    cell_count = _response_np.zeros(len(hours), dtype=int)
    for site in range(len(hours)):
        value, cells = _response_profile(geometry[:, site], target[:, site], clean[:, site], month, season)
        cell_count[site] = cells
        if value is not None:
            raw[site] = value
            fitted[site] = True
    stable = fitted & (clear_hours >= 240) & (month_count >= 6)
    pool = stable if stable.any() else fitted
    shared = _response_pooled(raw[pool]) if pool.any() else default
    priors = []
    for key in ('station_a_index', 'station_b_index'):
        table = {}
        for station in _response_np.unique(pack[key]):
            members = pool & (pack[key] == station)
            if members.sum() >= 3:
                table[int(station)] = _response_mix(shared, _response_pooled(raw[members]), members.sum() / (members.sum() + 8))
        priors.append(table)
    confidence = clear_hours / (clear_hours + 240) * _response_np.minimum(month_count / 9, 1) * _response_np.minimum(cell_count / 48, 1) * fitted
    parameters = _response_np.empty_like(raw)
    for site in range(len(hours)):
        local = [table.get(int(pack[key][site]), shared) for table, key in zip(priors, ('station_a_index', 'station_b_index'))]
        prior = _response_mix(local[0], local[1], 0.5)
        parameters[site] = _response_mix(prior, raw[site], confidence[site])
    features = _response_np.column_stack((parameters, _response_np.log1p(hours), _response_np.log1p(clear_hours), month_count / 12, confidence)).astype(_response_np.float32)
    times = _response_np.broadcast_to(pack['times_ns'][:, None, :], target.shape)[observed]
    label_max = _response_pd.Timestamp(int(times.max()), tz='UTC').tz_convert('Asia/Seoul').isoformat() if len(times) else None
    metadata = {'fit_origin': origin.isoformat(), 'label_max_ts': label_max, 'source_sha256': source_sha, 'feature_columns': list(_response_RESPONSE_FEATURES), 'parameters': ['normal_south', 'normal_west', 'normal_up', 'gain', 'season_sin', 'season_cos'], 'effective_response_only': True, 'true_orientation_reconstruction': False, 'label_upper_clip': False, 'missing_actual_zero_fill': False, 'clean_selection': 'round17 forecast max(A,B)<=.35; cosz>=.15; GHI>=.12; original finite nonnegative actual<=origin', 'envelope': 'month/hour cells with>=4 labels; capacity CF/GHI 80th percentile; no target upper clipping', 'fixed_bounds': {'tilt_degrees': [0, 60], 'azimuth_degrees': [-60, 60], 'gain': [0.05, 2.5], 'season_log_coefficient': [-0.3, 0.3]}, 'shrink_rule': 'clear_hours/(clear_hours+240) * min(months/9,1) * min(cells/48,1); station profile with>=3 members shrunk by members/(members+8)', 'observed_hours': hours.tolist(), 'clear_hours': clear_hours.tolist(), 'clean_months': month_count.tolist(), 'envelope_cells': cell_count.tolist(), 'shrink_confidence': confidence.tolist(), 'own_profile_fitted': fitted.tolist(), 'shared_stable_sites': int(stable.sum()), 'shared_pool_sites': int(pool.sum()), 'negative_actual_excluded': int((_response_np.isfinite(target) & (target < 0) & past).sum()), 'pack_sha256': pack.get('manifest', {}).get('pack_sha256'), 'fit_seconds': _response_time.perf_counter() - started}
    response = {'parameters': parameters.astype(_response_np.float32), 'parameters_shared': shared.astype(_response_np.float32), 'site_features': features, 'site_ids': pack['site_ids'], 'times_ns': pack['times_ns'], 'metadata': metadata}
    response['baseline_cf'] = _response_apply_site_response(pack, response)
    response['global_baseline_cf'] = _response_apply_site_response(pack, response, shared=True)
    metadata['baseline_all_finite'] = bool(_response_np.isfinite(response['baseline_cf']).all())
    metadata['baseline_nonnegative'] = bool((response['baseline_cf'] >= 0).all())
    return response

def _response_response_artifact(pack, origin, source_sha=_SOURCE_SHA256):
    key = _response_hashlib.sha256(_response_json.dumps({'origin': _response_stamp(origin).isoformat(), 'source': source_sha, 'pack': pack['manifest']['pack_sha256']}, sort_keys=True).encode()).hexdigest()[:16]
    path = _response_RESPONSE_CACHE / ('response_' + key + '.npz')
    info_path = path.with_suffix('.json')
    if not (path.exists() and info_path.exists()):
        response = _response_fit_site_response(pack, origin, source_sha)
        _response_RESPONSE_CACHE.mkdir(parents=True, exist_ok=True)
        _response_np.savez(path, **{k: v for k, v in response.items() if k != 'metadata'})
        info_path.write_text(_response_json.dumps(response['metadata'], ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    return (str(path.resolve()), str(info_path.resolve()))

def load_pack(include_test=False, source_sha=_SOURCE_SHA256):
    """전체 시간의 예보 회차와 결측 실적을 보존한 배열을 읽는다."""
    return _response_load_pack(include_test, source_sha)


_extra_RAIN_AHEAD = 3   # [t, t+3] 창
_extra_RAIN_SCALES = (50.0, 150.0)   # km
_extra_CTL_START = _response_pd.Timestamp("2023-04-01")   # 육지 계통 출력제어 시행일
_extra_HOLIDAYS = _response_pd.to_datetime([   # 한국 공휴일 (대체·임시 공휴일·선거일 포함), 출력제어 시행 이후
    "2023-05-05", "2023-05-27", "2023-05-29",
    "2023-06-06", "2023-08-15", "2023-09-28", "2023-09-29", "2023-09-30", "2023-10-02", "2023-10-03",
    "2023-10-09", "2023-12-25", "2024-01-01", "2024-02-09", "2024-02-10", "2024-02-11", "2024-02-12",
    "2024-03-01", "2024-04-10", "2024-05-05", "2024-05-06", "2024-05-15",
    "2024-06-06", "2024-08-15", "2024-09-16", "2024-09-17", "2024-09-18", "2024-10-01", "2024-10-03",
    "2024-10-09", "2024-12-25", "2025-01-01", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30",
    "2025-03-01", "2025-03-03", "2025-05-05", "2025-05-06",
    "2025-06-03", "2025-06-06", "2025-08-15", "2025-10-03", "2025-10-05", "2025-10-06", "2025-10-07", "2025-10-08",
    "2025-10-09", "2025-12-25", "2026-01-01", "2026-02-16", "2026-02-17", "2026-02-18", "2026-03-01", "2026-03-02",
    "2026-05-05", "2026-05-24", "2026-05-25"])


def _extra_rain_field(frame, provider, names):
    """지점별 [t, t+3] 강수 세기 log1p(최댓값)의 exp(−d/L) 가중 평균 (결측 지점 제외, 전 지점 결측 = 결측)."""
    np = _response_np
    st = f"{provider}_station"
    loc = _hgb_pd.read_csv(_hgb_DATA / "sites.csv", usecols=[st, "lat", "lon"]).groupby(st)[["lat", "lon"]].mean()
    stations = loc.index
    cols = [f"r17_{provider}_rain", f"r17_{provider}_snow"] if provider == "wa" else ["r17_wb_total_liq"]
    f = _hgb_forecast(provider, 17)[[st, "ts"] + cols]
    f = f[f[st].isin(stations) & (f.ts.dt.minute == 0)].copy()
    v = f[cols].to_numpy(float)
    with np.errstate(invalid="ignore"), _hgb_warnings.catch_warnings():
        _hgb_warnings.simplefilter("ignore", RuntimeWarning)
        f["_r"] = np.log1p(np.clip(np.nanmax(v, 1), 0, None))
    wide = f.pivot(index="ts", columns=st, values="_r").reindex(columns=stations)
    times = _hgb_pd.date_range(wide.index.min(), wide.index.max(), freq="h")
    day = _hgb_target_day(_hgb_pd.Series(times)).to_numpy()
    values = wide.reindex(times).to_numpy(dtype=float)
    window = []
    for k in range(_extra_RAIN_AHEAD + 1):
        shifted = np.full_like(values, np.nan)
        same = np.zeros(len(times), bool)
        shifted[: len(times) - k] = values[k:]
        same[: len(times) - k] = day[k:] == day[: len(times) - k]
        shifted[~same] = np.nan
        window.append(shifted)
    with np.errstate(invalid="ignore"), _hgb_warnings.catch_warnings():
        _hgb_warnings.simplefilter("ignore", RuntimeWarning)
        stat = np.nanmax(np.stack(window), 0)
    ok = np.isfinite(stat)
    filled = np.where(ok, stat, 0.0)
    lat, lon = np.radians(loc.lat.to_numpy()), np.radians(loc.lon.to_numpy())
    distance = 6371.0 * np.hypot(lat[:, None] - lat[None, :], (lon[:, None] - lon[None, :]) * np.cos(lat[:, None]))
    table = _hgb_pd.DataFrame({st: np.tile(stations.to_numpy(), len(times)), "ts": np.repeat(times, len(stations))})
    for scale, name in zip(_extra_RAIN_SCALES, names):
        kernel = np.exp(-distance / scale).T
        num, den = filled @ kernel, ok.astype(float) @ kernel
        table[name] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan).ravel().astype(np.float32)
    table["ts"] = table["ts"].astype(frame.ts.dtype)
    merged = frame[[st, "ts"]].merge(table, on=[st, "ts"], how="left", sort=False)
    assert len(merged) == len(frame)
    return {name: merged[name].to_numpy() for name in names}


def _extra_columns(frame):
    """주변 강수 장 4열 + 출력제어 휴일 1열을 HGB 입력에 더한다 (행 순서·개수 유지)."""
    contract = dict(frame.attrs["strict_context"])
    added = {}
    for provider, short in (("wa", "a"), ("wb", "b")):
        added.update(_extra_rain_field(frame, provider, [f"rk_{short}_l{int(s)}" for s in _extra_RAIN_SCALES]))
    day = _hgb_target_day(frame.ts.dt.tz_localize(None))
    holiday = (day.dt.dayofweek >= 5) | day.isin(_extra_HOLIDAYS)
    added["cal_ctl"] = (holiday & (day >= _extra_CTL_START)).astype(_response_np.float32).to_numpy()
    for name, values in added.items():
        frame[name] = values
    contract["base_numeric_columns"] = list(contract["base_numeric_columns"]) + list(added)
    contract["outer_input_count"] = contract["outer_input_count"] + len(added)
    frame.attrs["strict_context"] = contract
    return frame


_thermal_DAY0 = _hgb_np.datetime64("2021-01-01")
_thermal_ND = int((_hgb_np.datetime64("2026-05-31") - _thermal_DAY0).astype(int)) + 1
_thermal_DAYS = _thermal_DAY0 + _hgb_np.arange(_thermal_ND)
_thermal_NEIGHBORS = 8
_thermal_NSUB = 6
_thermal_HOURS = _hgb_np.arange(1, 25)


def _thermal_sites():
    return _hgb_pd.read_csv(_hgb_DATA / "sites.csv")


def _thermal_fill(c, min_present=20):
    """하루 24칸 안에서만 선형 보간 (그날 20칸 이상 있을 때). 날을 넘나들지 않는다."""
    np = _hgb_np
    x = c.reshape(-1, 24)
    n = np.isfinite(x).sum(1)
    idx = np.arange(24)
    for r in np.flatnonzero((n >= min_present) & (n < 24)):
        m = np.isfinite(x[r])
        x[r] = np.interp(idx, idx[m], x[r, m])
    return x.reshape(c.shape)


def _thermal_cubes(provider, sites):
    """[관측지점, 회차(0=r10, 1=r17), 날, 칸 0..23(=1..24시)] 운량·기온. 정각이 아닌 원자료는 그 칸 결측."""
    np, pd = _hgb_np, _hgb_pd
    st = f"{provider}_station"
    values = [f"{provider}_cloud", f"{provider}_temp"]
    f = pd.concat([pd.read_parquet(_hgb_DATA / part / f"forecast_{provider}.parquet", columns=[st, "round", "ts"] + values)
                   for part in ("train", "test")], ignore_index=True)
    f = f[((f.ts.dt.minute == 0) & (f.ts.dt.second == 0)).to_numpy()].reset_index(drop=True)
    names = sorted(sites[st].unique())
    local = f.ts.dt.tz_convert("Asia/Seoul").dt.tz_localize(None) - pd.Timedelta(hours=1)
    day = (local.dt.normalize().to_numpy().astype("datetime64[D]") - _thermal_DAY0).astype(int)
    hour = local.dt.hour.to_numpy()
    station = pd.Index(names).get_indexer(f[st])
    rnd = (f["round"].to_numpy() == 17).astype(int)
    ok = (station >= 0) & (day >= 0) & (day < _thermal_ND)
    out = {}
    for v in values:
        cube = np.full((len(names), 2, _thermal_ND, 24), np.nan)
        cube[station[ok], rnd[ok], day[ok], hour[ok]] = f[v].to_numpy(float)[ok]
        out[v.split("_", 1)[1]] = _thermal_fill(cube)
    return names, out


def _thermal_clear_poa(lat, lon):
    """남향 25° 경사면 청천 일사 (Haurwitz·Meinel, 각 칸 (h-1, h] 6분할 평균) [날, 24]."""
    np = _hgb_np
    off = (np.arange(_thermal_ND)[:, None, None] * 24 + np.arange(24)[None, :, None]
           + (np.arange(_thermal_NSUB)[None, None, :] + 0.5) / _thermal_NSUB - 9.0)
    t = (_thermal_DAY0.astype("datetime64[s]") + (off * 3600).round().astype("timedelta64[s]")).ravel()
    doy = (t.astype("datetime64[D]") - t.astype("datetime64[Y]")).astype(int) + 1
    hr = (t - t.astype("datetime64[D]")).astype(np.int64) / 3600.0
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    i0 = 1361 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365))
    beta = np.radians(25.0)
    phi = np.radians(lat)
    ha = np.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)
    north = np.cos(phi) * np.sin(dec) - np.sin(phi) * np.cos(dec) * np.cos(ha)
    up_c = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(ha)
    up = up_c > 0.01
    uc = np.where(up, up_c, 1.0)
    zdeg = np.degrees(np.arccos(np.clip(uc, -1, 1)))
    am = 1 / (uc + 0.50572 * (96.07995 - zdeg) ** -1.6364)
    dni = i0 * 0.7 ** (am ** 0.678)
    ghi = 1098 * uc * np.exp(-0.057 / uc)
    dhi = np.maximum(ghi - dni * uc, 0.1 * ghi)
    cosaoi = np.maximum(-north * np.sin(beta) + uc * np.cos(beta), 0)
    poa = dni * cosaoi + dhi * (1 + np.cos(beta)) / 2 + ghi * 0.2 * (1 - np.cos(beta)) / 2
    return np.where(up, poa, 0.0).reshape(_thermal_ND, 24, _thermal_NSUB).mean(-1)


def _thermal_weighted(x, poa):
    np = _hgb_np
    m = np.isfinite(x) & (poa > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m, x * poa, 0).sum(-1) / np.where(m, poa, 0).sum(-1)


def _thermal_station_features(provider, sites):
    """관측지점·날 진폭 A1T 와 회귀 설명변수 [지점, 날, 11]."""
    np = _hgb_np
    names, cube = _thermal_cubes(provider, sites)
    st = f"{provider}_station"
    poa = np.zeros((len(names), _thermal_ND, 24))
    for i, n in enumerate(names):
        s = sites[sites[st] == n]
        poa[i] = _thermal_clear_poa(np.average(s.lat, weights=s.capacity_kw), np.average(s.lon, weights=s.capacity_kw))
    cloud17, cloud10, temp17 = cube["cloud"][:, 1], cube["cloud"][:, 0], cube["temp"][:, 1]
    h = _thermal_HOURS
    basis = np.stack([np.ones(24), h - 12.5, np.cos(2 * np.pi * h / 24), np.sin(2 * np.pi * h / 24)], 1)
    coef = temp17 @ np.linalg.pinv(basis).T
    amplitude = np.hypot(coef[..., 2], coef[..., 3])
    weighted = _thermal_weighted(cloud17, poa)
    doy = _hgb_pd.DatetimeIndex(_thermal_DAYS).dayofyear.to_numpy()
    season = np.stack([np.cos(2 * np.pi * doy / 365.25), np.sin(2 * np.pi * doy / 365.25),
                       np.cos(4 * np.pi * doy / 365.25), np.sin(4 * np.pi * doy / 365.25)], 1)
    columns = [_thermal_weighted(np.clip(1 - np.abs(cloud17 - knot) / 25, 0, None), poa) for knot in (25, 50, 75, 100)]
    columns += [_thermal_weighted(cloud10, poa)]
    columns += [np.broadcast_to(season[:, j], (len(names), _thermal_ND)) for j in range(4)]
    columns += [weighted * season[None, :, 0], weighted * season[None, :, 1]]
    return names, amplitude, np.stack(columns, -1)


def _thermal_anomaly(amplitude, design, bound):
    """A1T − 회귀 예측 (지점 절편 + 공통 기울기). 적합은 날짜 ≤ bound 만, 예측은 전체 날짜."""
    np = _hgb_np
    stations = amplitude.shape[0]
    ok = np.isfinite(design).all(-1) & np.isfinite(amplitude)
    fit = ok & (_thermal_DAYS <= bound)[None, :]
    station = np.broadcast_to(np.arange(stations)[:, None], amplitude.shape)

    def full(mask):
        dummy = np.zeros((mask.sum(), stations))
        dummy[np.arange(mask.sum()), station[mask]] = 1
        return np.column_stack([dummy, design[mask]])
    beta = np.linalg.lstsq(full(fit), amplitude[fit], rcond=None)[0]
    out = np.full(amplitude.shape, np.nan)
    out[ok] = amplitude[ok] - full(ok) @ beta
    return out


def _thermal_neighbors(sites, st, names):
    """발전소마다 가까운 관측지점 8곳 (자기 지점 제외, 발전소 좌표 haversine 최단 거리)."""
    np = _hgb_np
    lat, lon = np.deg2rad(sites.lat.to_numpy(float)), np.deg2rad(sites.lon.to_numpy(float))
    a = np.sin((lat[:, None] - lat) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    dist = 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    code = _hgb_pd.Index(names).get_indexer(sites[st])
    neighbors = np.zeros((len(sites), _thermal_NEIGHBORS), int)
    for s in range(len(sites)):
        nearest = np.array([dist[s, code == j].min() for j in range(len(names))])
        nearest[code[s]] = np.inf
        neighbors[s] = np.argsort(nearest, kind="stable")[:_thermal_NEIGHBORS]
    return neighbors


def _thermal_columns(frame):
    """지역 열적 이상 2열(외부)과 inner_ 2열을 더하고 HGB 입력·inner 대체 목록에 넣는다 (행 순서·개수 유지)."""
    np, pd = _hgb_np, _hgb_pd
    contract = dict(frame.attrs["strict_context"])
    bounds = {"": _hgb_stamp(contract["outer_origin"]), "inner_": _hgb_stamp(contract["inner_origin"])}
    bounds = {k: np.datetime64(v.tz_convert("Asia/Seoul").strftime("%Y-%m-%d")) for k, v in bounds.items()}
    sites = _thermal_sites()
    local = (frame.ts - pd.Timedelta(hours=1)).dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    day = (local.dt.normalize().to_numpy().astype("datetime64[D]") - _thermal_DAY0).astype(int)
    site = pd.Index(sites.site_id.astype(str)).get_indexer(frame.site_id.astype(str))
    if (site < 0).any() or (day < 0).any() or (day >= _thermal_ND).any():
        raise ValueError("Thermal anomaly table does not cover every row")
    names_added = []
    for provider in ("wa", "wb"):
        names, amplitude, design = _thermal_station_features(provider, sites)
        neighbors = _thermal_neighbors(sites, f"{provider}_station", names)
        column = f"ta_{provider}_nn8"
        for prefix, bound in bounds.items():
            anomaly = _thermal_anomaly(amplitude, design, bound)
            with np.errstate(invalid="ignore"), _hgb_warnings.catch_warnings():
                _hgb_warnings.simplefilter("ignore", RuntimeWarning)
                plant = np.nanmean(anomaly[neighbors], 1).astype(np.float32)
            frame[prefix + column] = plant[site, day]
        names_added.append(column)
    contract["base_numeric_columns"] = list(contract["base_numeric_columns"]) + names_added
    contract["physical_columns"] = list(contract["physical_columns"]) + names_added
    contract["outer_input_count"] = contract["outer_input_count"] + len(names_added)
    contract["inner_replacement_count"] = contract.get("inner_replacement_count", 35) + len(names_added)
    frame.attrs["strict_context"] = contract
    return frame


_phase_VARIABLES = ("wa_humidity", "wa_cloud", "wa_wind_speed", "wa_rain")
_phase_DAYTIME = _hgb_np.arange(5, 19)          # 시각 칸 5..18 = ts 6~19


def _phase_cubes(names):
    """[A 지점, 날, 시각 칸 0..23] r17 예보 (정각만, 시각 칸 = ts − 1시간)."""
    np, pd = _hgb_np, _hgb_pd
    f = pd.concat([pd.read_parquet(_hgb_DATA / part / "forecast_wa.parquet",
                                   columns=["wa_station", "round", "ts", *_phase_VARIABLES])
                   for part in ("train", "test")], ignore_index=True)
    f = f[(f["round"] == 17) & (f.ts.dt.minute == 0) & (f.ts.dt.second == 0)].reset_index(drop=True)
    local = f.ts.dt.tz_convert("Asia/Seoul").dt.tz_localize(None) - pd.Timedelta(hours=1)
    day = (local.dt.normalize().to_numpy().astype("datetime64[D]") - _thermal_DAY0).astype(int)
    hour = local.dt.hour.to_numpy()
    station = pd.Index(names).get_indexer(f["wa_station"])
    ok = (station >= 0) & (day >= 0) & (day < _thermal_ND)
    cubes = {}
    for name in _phase_VARIABLES:
        cube = np.full((len(names), _thermal_ND, 24), np.nan)
        cube[station[ok], day[ok], hour[ok]] = f[name].to_numpy(float)[ok]
        cubes[name] = cube
    return cubes


def _phase_min_hour(x, lo, hi):
    """시각 칸 lo..hi−1 중 최솟값 시각 (ts 단위), 모두 결측이면 NaN."""
    np = _hgb_np
    window = x[..., lo:hi]
    empty = ~np.isfinite(window).any(-1)
    index = np.nanargmin(np.where(np.isfinite(window), window, np.inf), -1).astype(float)
    return np.where(empty, np.nan, index + lo + 1)


def _phase_timing(x):
    """낮(ts 6~19) 양의 값의 무게중심 시각·합·(오전 − 오후)/합."""
    np = _hgb_np
    weight = np.clip(x[..., _phase_DAYTIME], 0, None)
    total = np.nansum(weight, -1)
    centre = np.where(total > 1e-6, np.nansum(weight * (_phase_DAYTIME + 1), -1) / np.maximum(total, 1e-9), np.nan)
    morning = np.nansum(np.clip(x[..., 5:12], 0, None), -1)
    afternoon = np.nansum(np.clip(x[..., 12:19], 0, None), -1)
    return centre, total, (morning - afternoon) / np.maximum(morning + afternoon, 1e-6)


def _phase_dist_wet(wet):
    """시각마다 가장 가까운 젖은 시각까지 부호 있는 시간 (±8 h, 같은 거리면 앞쪽, 없으면 24)."""
    np = _hgb_np
    dist = np.full(wet.shape, 24.0)
    for h in range(24):
        for k in range(-8, 9):
            other = h + k
            if 0 <= other < 24:
                closer = wet[..., other] & (abs(k) < np.abs(dist[..., h]))
                dist[..., h] = np.where(closer, k, dist[..., h])
    return dist


def _phase_station_features(names):
    np = _hgb_np
    cubes = _phase_cubes(names)
    humidity, cloud, wind, rain = (cubes[name] for name in _phase_VARIABLES)
    with np.errstate(invalid="ignore", divide="ignore"), _hgb_warnings.catch_warnings():
        _hgb_warnings.simplefilter("ignore", RuntimeWarning)
        features = {"dawn_rh": np.nanmean(humidity[..., 3:7], -1),
                    "night_cloud": np.nanmean(cloud[..., 0:5], -1),
                    "dawn_wind": np.nanmean(wind[..., 3:7], -1),
                    "minh": _phase_min_hour(humidity, 5, 20)}
        features["rain_cen"], features["rain_sum"], features["rain_ampm"] = _phase_timing(rain)
        features["fog"] = features["dawn_rh"] / 100 * (1 - features["night_cloud"] / 100) / (1 + features["dawn_wind"])
        features["dist_wet"] = _phase_dist_wet(np.nan_to_num(rain) > 0.1)
    return features


def _phase_values(frame):
    """행마다 ph_wa_* 18열 (float32, 행 순서 유지)."""
    np, pd = _hgb_np, _hgb_pd
    sites = _thermal_sites()
    names = sorted(sites["wa_station"].unique())
    features = _phase_station_features(names)
    neighbors = _thermal_neighbors(sites, "wa_station", names)
    code = pd.Index(names).get_indexer(sites["wa_station"])
    local = (frame.ts - pd.Timedelta(hours=1)).dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    day = (local.dt.normalize().to_numpy().astype("datetime64[D]") - _thermal_DAY0).astype(int)
    hour = local.dt.hour.to_numpy()
    site = pd.Index(sites.site_id.astype(str)).get_indexer(frame.site_id.astype(str))
    if (site < 0).any() or (day < 0).any() or (day >= _thermal_ND).any():
        raise ValueError("Phase table does not cover every row")
    values = {}
    with np.errstate(invalid="ignore"), _hgb_warnings.catch_warnings():
        _hgb_warnings.simplefilter("ignore", RuntimeWarning)
        for key, station_values in features.items():
            for suffix, plant in (("loc", station_values[code]), ("nn8", np.nanmean(station_values[neighbors], axis=1))):
                rows = plant[site, day, hour] if plant.ndim == 3 else plant[site, day]
                values[f"ph_wa_{key}_{suffix}"] = rows.astype(np.float32)
    return values


def _phase_columns(frame):
    """A 예보 하루 시간 지표 18열을 HGB 입력 끝에 더한다 (행 순서·개수 유지, inner/outer 같은 값)."""
    contract = dict(frame.attrs["strict_context"])
    values = _phase_values(frame)
    for name, column in values.items():
        frame[name] = column
    contract["base_numeric_columns"] = list(contract["base_numeric_columns"]) + list(values)
    contract["outer_input_count"] = contract["outer_input_count"] + len(values)
    frame.attrs["strict_context"] = contract
    return frame


def _amp_station_tables():
    """지점·날 표: B 기온 진폭 원값 [B 지점, 날], A 오전 증분 sd 이상값 {경계: [A 지점, 날]} 와 이웃 표."""
    np = _hgb_np
    sites = _thermal_sites()
    names_b, amp_b, _ = _thermal_station_features("wb", sites)
    names_a, _, design_a = _thermal_station_features("wa", sites)
    cube_names, cube = _thermal_cubes("wa", sites)
    assert cube_names == names_a
    temp = cube["temp"][:, 1]                                   # [A 지점, 날, 24], r17
    with np.errstate(invalid="ignore"), _hgb_warnings.catch_warnings():
        _hgb_warnings.simplefilter("ignore", RuntimeWarning)
        rise = np.nanstd(np.diff(temp[..., 5:14], axis=-1), -1)   # ts 6→14 증분 8개의 표준편차
        fall = np.nanstd(np.diff(temp[..., 12:20], axis=-1), -1)  # ts 13→20 증분 7개의 표준편차
    rise = np.where(np.isfinite(rise), rise, np.nan)
    fall = np.where(np.isfinite(fall), fall, np.nan)
    return sites, (names_b, amp_b, _thermal_neighbors(sites, "wb_station", names_b)), (names_a, (rise, fall), design_a, _thermal_neighbors(sites, "wa_station", names_a))


def _amp_columns(frame):
    """기온 일주기 흔적 2열(+ inner_ 1열)을 HGB 입력 끝에 더한다 (행 순서·개수 유지)."""
    np, pd = _hgb_np, _hgb_pd
    contract = dict(frame.attrs["strict_context"])
    bounds = {"": _hgb_stamp(contract["outer_origin"]), "inner_": _hgb_stamp(contract["inner_origin"])}
    bounds = {k: np.datetime64(v.tz_convert("Asia/Seoul").strftime("%Y-%m-%d")) for k, v in bounds.items()}
    sites, (names_b, amp_b, nb_b), (names_a, (rise, fall), design_a, nb_a) = _amp_station_tables()
    local = (frame.ts - pd.Timedelta(hours=1)).dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    day = (local.dt.normalize().to_numpy().astype("datetime64[D]") - _thermal_DAY0).astype(int)
    site = pd.Index(sites.site_id.astype(str)).get_indexer(frame.site_id.astype(str))
    if (site < 0).any() or (day < 0).any() or (day >= _thermal_ND).any():
        raise ValueError("Amplitude table does not cover every row")
    with np.errstate(invalid="ignore"), _hgb_warnings.catch_warnings():
        _hgb_warnings.simplefilter("ignore", RuntimeWarning)
        plant_b = np.nanmean(amp_b[nb_b], 1).astype(np.float32)
        frame["am_wb_tamp_nn8"] = plant_b[site, day]
        for prefix, bound in bounds.items():
            for name, value in (("sh_wa_rise_sd_nn8", rise), ("sh_wa_fall_sd_nn8", fall)):
                anomaly = _thermal_anomaly(value, design_a, bound)
                plant_a = np.nanmean(anomaly[nb_a], 1).astype(np.float32)
                frame[prefix + name] = plant_a[site, day]
    contract["base_numeric_columns"] = list(contract["base_numeric_columns"]) + ["am_wb_tamp_nn8", "sh_wa_rise_sd_nn8", "sh_wa_fall_sd_nn8"]
    contract["physical_columns"] = list(contract["physical_columns"]) + ["sh_wa_rise_sd_nn8", "sh_wa_fall_sd_nn8"]
    contract["outer_input_count"] = contract["outer_input_count"] + 3
    contract["inner_replacement_count"] = contract.get("inner_replacement_count", 35) + 2
    frame.attrs["strict_context"] = contract
    return frame


# ---------------------------------------------------------------- 신경망 입력 A 기압 정의 변화 보정
import warnings as _pfix_warnings

_pfix_SPREAD_HPA = 5.0     # 지점 하루 평균 기압의 지점 간 표준편차 > 이 값 = 정의가 바뀐 대상일
_pfix_BASE_DAYS = 90       # 기준 = 바뀌기 전 직전 날들의 (지점 − 전 지점 중앙값) 중앙값
_pfix_TRAIL_DAYS = 14      # 상대 편이 = d 포함 최근 바뀐 날들의 (지점 − 전 지점 중앙값) 중앙값 − 기준
_pfix_TOP_REF = 3          # 편이 0 기준 = 상대 편이가 가장 큰 지점들의 평균
_pfix_CACHE = _response_Path(__file__).resolve().parent / 'cache' / 'hybrid_context_pfix_v1'


def _pfix_correct(a_forecast, a_mask):
    """A 기압의 정의 변화에 따른 지점 편이를 대상일과 과거 예보만으로 보정한다.
    배열 축은 (날, 지점, 회차, 칸, 채널)이며, 보정 배열과 회차별 기록을 반환한다."""
    ch = list(_response_A_CHANNELS).index('wa_ground_press')
    a = _response_np.array(a_forecast, copy=True)
    m = _response_np.asarray(a_mask)[..., ch]
    with _pfix_warnings.catch_warnings():
        _pfix_warnings.simplefilter('ignore', RuntimeWarning)
        dm = _response_np.nanmean(_response_np.where(m, a[..., ch], _response_np.nan), axis=3)        # (날, 지점, 회차)
        rel = dm - _response_np.nanmedian(dm, axis=1, keepdims=True)
        spread = _response_np.nanstd(dm, axis=1)                                                      # (날, 회차)
        info = {}
        for r, rnd in enumerate(_response_ROUNDS):
            regime = spread[:, r] > _pfix_SPREAD_HPA
            normal = _response_np.flatnonzero(~regime)
            last = None
            for d in _response_np.flatnonzero(regime):
                before = normal[normal < d][-_pfix_BASE_DAYS:]
                recent = [x for x in range(max(0, d - _pfix_TRAIL_DAYS + 1), d + 1) if regime[x]]
                rs = _response_np.nanmedian(rel[recent, :, r], 0) - _response_np.nanmedian(rel[before, :, r], 0)
                ref = _response_np.mean(_response_np.sort(rs[_response_np.isfinite(rs)])[-_pfix_TOP_REF:])
                off = _response_np.nan_to_num(rs - ref)
                a[d, :, r, :, ch] = _response_np.where(m[d, :, r, :], a[d, :, r, :, ch] - off[:, None], a[d, :, r, :, ch])
                last = off
            info[str(rnd)] = {'days': int(regime.sum()),
                              'day_index': [int(x) for x in _response_np.flatnonzero(regime)[[0, -1]]] if regime.any() else [],
                              'last_offset_hpa': {'min': float(last.min()), 'median': float(_response_np.median(last)), 'max': float(last.max())} if last is not None else None}
    return a, info


def _pfix_pack(pack, code_sha=_SOURCE_SHA256):
    """기압 보정 pack 을 자기 캐시에 저장하고 그 경로·메타로 바꾼 pack 을 반환한다 (바뀐 날이 없으면 원 pack 그대로)."""
    corrected, info = _pfix_correct(pack['a_forecast'], pack['a_mask'])
    if not any(v['days'] for v in info.values()):
        return pack
    settings = {'spread_hpa': _pfix_SPREAD_HPA, 'base_days': _pfix_BASE_DAYS, 'trail_days': _pfix_TRAIL_DAYS, 'top_ref': _pfix_TOP_REF}
    source_sha = pack['manifest']['pack_sha256']
    key = _response_hashlib.sha256(_response_json.dumps({'pack': source_sha, 'source': code_sha, 'settings': settings}, sort_keys=True).encode()).hexdigest()[:16]
    path = _pfix_CACHE / f'pfix_{key}.npz'
    manifest_path = path.with_suffix('.json')
    arrays = {k: v for k, v in pack.items() if isinstance(v, _response_np.ndarray)}
    arrays['a_forecast'] = corrected
    if not (path.exists() and manifest_path.exists()):
        _pfix_CACHE.mkdir(parents=True, exist_ok=True)
        _response_np.savez(path, **arrays)
        days = _response_np.asarray(pack['days']).astype('datetime64[D]')
        for v in info.values():
            v['first_last_day'] = [str(days[i]) for i in v.pop('day_index')]
        manifest = dict(pack['manifest'], pack_path=str(path.resolve()), pack_sha256=_response_sha(path),
                        source_pack_path=str(pack['pack_path']), source_pack_sha256=source_sha,
                        pressure_fix=dict(settings, channel='wa_ground_press', rounds=info))
        manifest_path.write_text(_response_json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf8')
        print(f"[pfix] A 기압 보정 pack {path.name}: {dict((r, v['days']) for r, v in info.items())} 대상일", flush=True)
    manifest = _response_json.loads(manifest_path.read_text(encoding='utf8'))
    return dict(arrays, pack_path=str(path.resolve()), manifest_path=str(manifest_path.resolve()), manifest=manifest)


def _build_base(cutoff, inner_cutoff=None, jobs=4, source_sha=_SOURCE_SHA256):
    return _amp_columns(_phase_columns(_thermal_columns(_extra_columns(
        _hgb_build(cutoff, inner_cutoff=inner_cutoff, jobs=jobs, source_sha=source_sha)))))


def _attach_neural(frame, source_sha=_SOURCE_SHA256):
    """동일 기준 시각의 HGB 표에 신경망 입력·학습 구간 경로를 연결한다."""
    contract = frame.attrs["strict_context"]
    cut = _response_stamp(contract["outer_cutoff"])
    inner_cut = _response_stamp(contract["inner_cutoff"])
    origin = _response_stamp(contract["outer_origin"])
    inner_origin = _response_stamp(contract["inner_origin"])
    calibration_origin = inner_origin - _response_pd.DateOffset(years=1)
    pack = _pfix_pack(load_pack(include_test=True, source_sha=source_sha), code_sha=source_sha)   # 신경망 입력 A 기압 정의 변화 보정 사본 (바뀐 날 없으면 원 pack)
    paths = {}
    for prefix, fitted_origin in (("", origin), ("inner_", inner_origin),
                                 ("calibration_", calibration_origin)):
        response_path, manifest_path = _response_response_artifact(pack, fitted_origin, source_sha)
        paths[prefix + "response_path"] = response_path
        paths[prefix + "response_manifest_path"] = manifest_path
        paths[prefix + "response_metadata_path"] = manifest_path
    observed_time = _response_np.broadcast_to(pack["times_ns"][:, None, :],
                                              pack["actual_mask"].shape)
    eligible = pack["actual_mask"] & (observed_time <= origin.value)
    label_max = _response_pd.Timestamp(int(observed_time[eligible].max()), tz="UTC")
    attrs = {"pack_path": pack["pack_path"], "manifest_path": pack["manifest_path"],
             "origin": origin.isoformat(), "inner_origin": inner_origin.isoformat(),
             "calibration_origin": calibration_origin.isoformat(),
             "cutoff": cut.isoformat(), "inner_cutoff": inner_cut.isoformat(),
             "includes_night": False, "pack_includes_night": True,
             "schema_version": _response_SCHEMA_VERSION,
             "training_label_max_ts": label_max.tz_convert("Asia/Seoul").isoformat(),
             **paths}
    frame.attrs.update(attrs)
    frame.attrs["site_response"] = attrs.copy()
    frame.attrs["hybrid_context"] = {"hgb_feature_contract": "strict_context_v2",
                                     "neural_input": "full_day_forecast_and_site_response",
                                     "source_sha256": source_sha,
                                     "calibration_origin": calibration_origin.isoformat()}
    return frame


def build(cutoff, inner_cutoff=None, jobs=4):
    return _attach_neural(_build_base(cutoff, inner_cutoff, jobs))
