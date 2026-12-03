"""NOAA GFS·GEFS 캐시에서 상자 평균 일사·운량 특징을 만들어 행에 붙인다.
모든 발전소에 같은 값을 쓰며, 구간 밖 시각과 자료가 없는 날은 NaN으로 둔다."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GFS = ROOT / 'modules/preprocessing/cache/gfs_korea_v1'
LAT0, LON0 = 35.9, 127.5


def _toa(start_utc, hours):
    t = start_utc + pd.to_timedelta(np.arange(5, hours * 60, 10), unit='min')
    doy = t.dayofyear.to_numpy(); hr = (t.hour + t.minute / 60).to_numpy()
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.deg2rad((hr * 60 + eqt + 4 * LON0) / 4 - 180); la = np.deg2rad(LAT0)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return float(np.mean(1361 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365)) * np.maximum(cz, 0)))


@lru_cache(maxsize=None)
def day_table(date_str):
    """KST 날짜 → (sw3[6], toa3[6], tcc6[3], lcc6[3]) 또는 None."""
    d = pd.Timestamp(date_str)
    f6, f3 = GFS / f'{d:%Y%m%d}.npz', GFS / f'{d:%Y%m%d}_3h.npz'
    if not f6.exists():
        return None
    v6 = np.nanmean(np.load(f6)['values'], (2, 3))                 # (변수, 6시간 구간 3)
    sw6, tcc6, lcc6 = v6[0], v6[1], v6[2]
    if f3.exists():
        a = np.nanmean(np.load(f3)['values'][0], (1, 2))            # 앞 3시간 평균 3개
        sw3 = np.ravel([[x, 2 * y - x] for x, y in zip(a, sw6)])
    else:
        sw3 = np.repeat(sw6, 2)
    start = pd.Timestamp(d, tz='Asia/Seoul') + pd.Timedelta(hours=3)
    toa3 = np.array([_toa((start + pd.Timedelta(hours=3 * j)).tz_convert('UTC'), 3) for j in range(6)])
    return np.maximum(sw3, 0), toa3, tcc6, lcc6


def attach(x, rows):
    slot = pd.DatetimeIndex(rows.ts).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)
    day = slot.normalize().tz_localize(None)
    hr = np.asarray(slot.hour)
    j3 = np.where((hr >= 3) & (hr < 21), (hr - 3) // 3, -1)
    j6 = np.where(j3 >= 0, j3 // 2, -1)
    uniq, inv = np.unique(np.asarray(day), return_inverse=True)
    tab = np.full((len(uniq), 4, 6), np.nan)
    for i, u in enumerate(uniq):
        r = day_table(str(pd.Timestamp(u).date()))
        if r is not None:
            sw3, toa3, tcc6, lcc6 = r
            tab[i, 0] = sw3; tab[i, 1] = toa3; tab[i, 2] = np.repeat(tcc6, 2); tab[i, 3] = np.repeat(lcc6, 2)
    kday = np.nansum(tab[:, 0], 1) / np.maximum(np.nansum(tab[:, 1], 1), 1e-9)
    kday[~np.isfinite(tab[:, 0]).all(1)] = np.nan
    ok = j3 >= 0
    jj = np.where(ok, j3, 0)
    pick = lambda c: np.where(ok, tab[inv, c, jj], np.nan)
    sw3, toa3 = pick(0), pick(1)
    return x.assign(gfs_kday=kday[inv], gfs_sw3=sw3, gfs_k3=np.where(toa3 > 1, sw3 / np.maximum(toa3, 1e-9), np.nan),
                    gfs_tcc6=pick(2), gfs_lcc6=pick(3))


EXT = ('gfs_t2', 'gfs_rh2', 'gfs_pwat', 'gfs_snod', 'gfs_apcp6', 'gfs_mcc6', 'gfs_hcc6', 'gfs_csnow6')


@lru_cache(maxsize=None)
def day_table2(date_str):
    """KST 날짜 → (ext[8, 3], gefs[4, 3], toa6[3]) — 없는 묶음은 NaN. 6시간 구간 03-09·09-15·15-21 (그 시각 값은 구간 끝)."""
    d = pd.Timestamp(date_str)
    out = []
    for suf, n in (('_ext', 8), ('_gefs', 4)):
        f = GFS / f'{d:%Y%m%d}{suf}.npz'
        out.append(np.nanmean(np.load(f)['values'], (2, 3)) if f.exists() else np.full((n, 3), np.nan))
    start = pd.Timestamp(d, tz='Asia/Seoul') + pd.Timedelta(hours=3)
    toa6 = np.array([_toa((start + pd.Timedelta(hours=6 * j)).tz_convert('UTC'), 6) for j in range(3)])
    return out[0], out[1], toa6


def attach2(x, rows):
    """GFS 추가 변수 8열·GEFS 6열 (모든 발전소 같은 값). 구간 밖 칸은 NaN, 하루 값은 그날 전체."""
    slot = pd.DatetimeIndex(rows.ts).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)
    day = slot.normalize().tz_localize(None)
    hr = np.asarray(slot.hour)
    j6 = np.where((hr >= 3) & (hr < 21), (hr - 3) // 6, -1)
    uniq, inv = np.unique(np.asarray(day), return_inverse=True)
    E = np.full((len(uniq), 8, 3), np.nan); Gm = np.full((len(uniq), 4, 3), np.nan); T6 = np.full((len(uniq), 3), np.nan)
    for i, u in enumerate(uniq):
        E[i], Gm[i], T6[i] = day_table2(str(pd.Timestamp(u).date()))
    ok = j6 >= 0
    jj = np.where(ok, j6, 0)
    pickE = lambda c: np.where(ok, E[inv, c, jj], np.nan)
    pickG = lambda c: np.where(ok, Gm[inv, c, jj], np.nan)
    kday = Gm[:, 0].sum(1) / np.maximum(T6.sum(1), 1e-9)
    sdday = Gm[:, 2].sum(1) / np.maximum(T6.sum(1), 1e-9)
    cols = {n: pickE(c) for c, n in enumerate(EXT)}
    cols.update(gefs_sw6=pickG(0), gefs_tcc6=pickG(1), gefs_swsd6=pickG(2), gefs_tccsd6=pickG(3), gefs_kday=kday[inv], gefs_sdday=sdday[inv])
    return x.assign(**cols)


@lru_cache(maxsize=None)
def lag18_sw6(date_str):
    """D−2 18Z GFS의 고정 상자 평균 6시간 일사 (3,). 없는 날은 NaN."""
    f = GFS / f'{pd.Timestamp(date_str):%Y%m%d}_lag18.npz'
    return np.nanmean(np.load(f)['values'][0], (1, 2)).astype(np.float64) if f.exists() else np.full(3, np.nan)
