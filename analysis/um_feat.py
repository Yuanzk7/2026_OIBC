"""기상청 UM·영국 기상청·AIFS 캐시의 일사를 공통 상자·타일 맑음 특징으로 변환한다.
모든 발전소에 같은 고정 영역 요약을 쓰며, 자료가 없는 날은 결측으로 둔다."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.solar_geom import HOURS, toa1, _index

ROOT = Path(__file__).resolve().parents[1]
UM = ROOT / 'modules/preprocessing/cache/um_g120_v1'
BOX = (33.0, 38.75, 124.5, 130.5)
WIN = np.clip((HOURS - 6) // 3, 0, 3)      # 칸 시작 시각 4~20 → 창 0~3 (06~09 … 15~18; 밖은 가장 가까운 창)


@lru_cache(maxsize=2)
def tiles_of_box(n):
    g = np.load(UM / 'um_g120_grid.npz'); box = g['box']
    lat, lon = g['lat'][box], g['lon'][box]
    la = np.clip(np.floor((lat - BOX[0]) / (BOX[1] - BOX[0]) * n), 0, n - 1); lo = np.clip(np.floor((lon - BOX[2]) / (BOX[3] - BOX[2]) * n), 0, n - 1)
    return (la * n + lo).astype(int)


_AI_LAT, _AI_LON = np.arange(38.75, 32.99, -0.25), np.arange(124.5, 130.51, 0.25)


def _tw(ds):
    t = toa1(str(pd.Timestamp(ds).date()))
    return np.array([t[(HOURS >= 6 + 3 * w) & (HOURS < 9 + 3 * w)].mean() for w in range(4)])


def _um_tile_k(ds, n=6):
    f = UM / f'{pd.Timestamp(ds):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f); sw = z['arr'][:, list(z['vars']).index('swdr')].astype(np.float64)
    if not np.isfinite(sw).any():
        return None
    ti = tiles_of_box(n)
    tm = np.array([np.nanmean(sw[:, ti == k], 1) if (ti == k).any() else np.full(4, np.nan) for k in range(n * n)]).T
    return np.clip(tm / np.maximum(_tw(ds)[:, None], 1e-9), 0, 1.5)


@lru_cache(maxsize=4096)
def day_table(date_str, n):
    """UM 직달의 상자·하루·타일 맑음. 자료가 없는 날은 None."""
    f = UM / f'{pd.Timestamp(date_str):%Y%m%d}.npz'
    if not f.exists():                                       # 파일 없는 날 (UM 생산 종료 뒤 2026-04~05 등) 은 None
        return None
    z = np.load(f); sw = z['arr'][:, list(z['vars']).index('swdr')].astype(np.float64)     # (4 창, 점)
    if not np.isfinite(sw).any():
        return None
    t = toa1(date_str)
    tw = np.array([t[(HOURS >= 6 + 3 * w) & (HOURS < 9 + 3 * w)].mean() for w in range(4)])
    box = np.nanmean(sw, 1)
    k4 = np.clip(np.where(tw > 1, box / np.maximum(tw, 1e-9), np.nan), 0, 1.5)
    kday = float(np.nansum(box) / max(tw[np.isfinite(box)].sum(), 1e-9))
    tiles = None
    if n:
        ti = tiles_of_box(n)
        tm = np.array([np.nanmean(sw[:, ti == k], 1) if (ti == k).any() else np.full(4, np.nan) for k in range(n * n)])    # (n², 4)
        tiles = np.clip(np.where(tw[None] > 1, tm / np.maximum(tw[None], 1e-9), np.nan), 0, 1.5)[:, WIN]
    return k4[WIN], kday, tiles


_UMT = ROOT / 'modules/preprocessing/cache/um_g120_tdsw_v1'


@lru_cache(maxsize=4096)
def _total_table(date_str, n):
    """UM 총 일사 tdsw (직달 + 산란, 캐시 um_g120_tdsw_v1). → (상자 맑음 (17,), 하루 맑음, 타일 맑음 (n², 17), 상자 직달 몫 (17,)) 또는 None. 고정 영역 요약, 모든 발전소 같은 값."""
    d = pd.Timestamp(date_str); ft, fd = _UMT / f'{d:%Y%m%d}.npz', UM / f'{d:%Y%m%d}.npz'
    if not ft.exists():
        return None
    z = np.load(ft); sw = z['arr'][:, list(z['vars']).index('tdsw')].astype(np.float64)
    if not np.isfinite(sw).any():
        return None
    tw = _tw(date_str); box = np.nanmean(sw, 1)
    k4 = np.clip(np.where(tw > 1, box / np.maximum(tw, 1e-9), np.nan), 0, 1.5)
    kday = float(np.nansum(box) / max(tw[np.isfinite(box)].sum(), 1e-9))
    ti = tiles_of_box(n)
    tm = np.array([np.nanmean(sw[:, ti == k], 1) if (ti == k).any() else np.full(4, np.nan) for k in range(n * n)])
    tiles = np.clip(np.where(tw[None] > 1, tm / np.maximum(tw[None], 1e-9), np.nan), 0, 1.5)[:, WIN]
    frac = np.full(4, np.nan)
    if fd.exists():
        y = np.load(fd); dr = y['arr'][:, list(y['vars']).index('swdr')].astype(np.float64)
        frac = np.clip(np.nanmean(dr, 1) / np.maximum(box, 1e-9), 0, 1)
    return k4[WIN], kday, tiles, frac[WIN]


def attach_total(x, rows, n):
    """직달 열은 그대로 두고 총 일사 umtT{n}_{k}_k3·umt_k3·umt_kday·umt_dirfrac 를 더한다. 자료 없는 날 NaN."""
    uniq, inv, jj, ok = _index(rows)
    TT = np.full((len(uniq), n * n, len(HOURS)), np.nan); K = np.full((len(uniq), len(HOURS)), np.nan); KD = np.full(len(uniq), np.nan); FR = np.full((len(uniq), len(HOURS)), np.nan)
    for i, u in enumerate(uniq):
        r = _total_table(str(pd.Timestamp(u).date()), n)
        if r is not None:
            K[i], KD[i], TT[i], FR[i] = r
    cols = {f'umtT{n}_{k}_k3': np.where(ok, TT[inv, k, jj], np.nan).astype(np.float32) for k in range(n * n)}
    return x.assign(umt_k3=np.where(ok, K[inv, jj], np.nan).astype(np.float32), umt_kday=KD[inv].astype(np.float32), umt_dirfrac=np.where(ok, FR[inv, jj], np.nan).astype(np.float32), **cols)


_UK = ROOT / 'modules/preprocessing/cache/ukmo_g10_v1'


def _load_uk(ds):
    """마감 전 공개가 확인된 영국 예보 캐시만 읽는다."""
    d = pd.Timestamp(ds)
    f = _UK / f'{d:%Y%m%d}.npz'
    if not f.exists():
        return None
    with np.load(f) as z:
        if ('late' in z.files and bool(z['late'])) or 'lm_max' not in z.files:
            return None
        published = pd.Timestamp(str(z['lm_max']))
        deadline = pd.Timestamp(d.date(), tz='UTC') - pd.Timedelta(days=1) + pd.Timedelta(hours=8)
        if pd.isna(published) or published.tzinfo is None or published > deadline:
            return None
        return {key: z[key] for key in z.files}


@lru_cache(maxsize=1)
def _uk_tiles(n=6):
    for f in _UK.glob('2*.npz'):
        z = _load_uk(f.stem)
        if z is not None:
            break
    else:
        raise FileNotFoundError('마감 전 공개된 영국 예보 캐시가 없다')
    A, O = np.meshgrid(z['lat'], z['lon'], indexing='ij')
    return (np.clip(np.floor((A - BOX[0]) / (BOX[1] - BOX[0]) * n), 0, n - 1) * n + np.clip(np.floor((O - BOX[2]) / (BOX[3] - BOX[2]) * n), 0, n - 1)).astype(int).ravel()


def _uk_k4(ds, n=6):
    """영국 직달 순시값을 사다리꼴로 적분한 3시간 창 맑음 (4, n²)과 대기 상한 (4,)."""
    z = _load_uk(ds)
    if z is None:
        return None
    v = list(z['vars'])
    if 'direct' not in v:
        return None
    a = z['arr'][:, v.index('direct')].astype(np.float64)
    if not np.isfinite(a).any():
        return None
    w = np.stack([(.5 * a[3 * i] + a[3 * i + 1] + a[3 * i + 2] + .5 * a[3 * i + 3]) / 3. for i in range(4)])     # (창, 위도, 경도) 사다리꼴 3시간 평균 (직달 파일은 그 시각 값)
    ti = _uk_tiles(n); tw = _tw(ds)
    tm = np.stack([np.bincount(ti, w[i].ravel(), minlength=n * n) / np.maximum(np.bincount(ti, minlength=n * n), 1) for i in range(4)])
    return np.clip(np.where(tw[:, None] > 1, tm / np.maximum(tw[:, None], 1e-9), np.nan), 0, 1.5), tw      # (4, n²) 맑음


def uk_day_table(ds, n=6):
    """영국 직달을 사상 없이 상자·하루·타일 맑음으로 변환한다. 없는 날은 None."""
    r = _uk_k4(ds, n)
    if r is None:
        return None
    k, tw = r
    box = np.nanmean(k, 1)
    kday = float(np.nansum(box * tw) / max(tw[np.isfinite(box)].sum(), 1e-9))
    return box[WIN], kday, k.T[:, WIN]


_AI = ROOT / 'modules/preprocessing/cache/aifs_g25_v1'


@lru_cache(maxsize=2048)
def _ai_k4(ds, n=6):
    """ECMWF AIFS Single D−1 00Z ssrd (aifs_fetch, 캐시 aifs_g25_v1, 6시간 값) → 창 4개 × 타일 맑음, 사상 없음. 06~09 창 = lead 18~24 (03~09시), 09~12·12~15 = lead 24~30 (09~15시), 15~18 = lead 30~36 (15~21시). 맑음은 각 6시간의 대기 상한으로 나눈다."""
    f = _AI / f'{pd.Timestamp(ds):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f); v = z['values'].astype(np.float64); st = list(z['steps']); t = toa1(str(pd.Timestamp(ds).date()))
    LA, LO = np.meshgrid(_AI_LAT, _AI_LON, indexing='ij')
    ti = ((np.clip(np.floor((LA - BOX[0]) / (BOX[1] - BOX[0]) * n), 0, n - 1) * n) + np.clip(np.floor((LO - BOX[2]) / (BOX[3] - BOX[2]) * n), 0, n - 1)).astype(int).ravel(); cnt = np.maximum(np.bincount(ti, minlength=n * n), 1)
    def part(a, b, s0, s1):
        tt = t[(HOURS >= s0) & (HOURS < s1)]
        tt = tt.sum() / 6. if len(tt) else 0.                    # 6시간 평균 대기 상한 (칸 밖은 해가 없다고 본다)
        fl = np.maximum(v[st.index(b)] - v[st.index(a)], 0).ravel() / 21600.
        return np.bincount(ti, fl, minlength=n * n) / cnt / max(tt, 1e-9)
    a0, a1, a2 = part(18, 24, 3, 9), part(24, 30, 9, 15), part(30, 36, 15, 21)
    return np.clip(np.stack([a0, a1, a1, a2]), 0, 1.5), _tw(ds)


def attach_aifs(rows, n=6):
    """UM 열 이름 그대로 AIFS 총 일사 맑음 (총 일사로 학습한 H 의 추론 입력용, 없는 날 NaN)."""
    uniq, inv, jj, ok = _index(rows)
    TT = np.full((len(uniq), n * n, len(HOURS)), np.nan); K = np.full((len(uniq), len(HOURS)), np.nan); KD = np.full(len(uniq), np.nan)
    for i, u in enumerate(uniq):
        r = _ai_k4(str(pd.Timestamp(u).date()), n)
        if r is not None:
            k, tw = r; box = np.nanmean(k, 1)
            K[i], KD[i], TT[i] = box[WIN], float(np.nansum(box * tw) / max(tw[np.isfinite(box)].sum(), 1e-9)), k.T[:, WIN]
    out = {f'umT{n}_{k}_k3': np.where(ok, TT[inv, k, jj], np.nan) for k in range(n * n)}
    out['um_k3'] = np.where(ok, K[inv, jj], np.nan); out['um_kday'] = KD[inv]
    return pd.DataFrame(out, index=range(len(rows)))


def attach_tile(x, rows, n):
    """UM n×n 타일 맑음 umT{n}_{k}_k3·상자 맑음 um_k3·하루 맑음 um_kday 를 x 에 더한다 (모든 발전소 같은 값, 없는 날 NaN)."""
    uniq, inv, jj, ok = _index(rows)
    TT = np.full((len(uniq), n * n, len(HOURS)), np.nan); K = np.full((len(uniq), len(HOURS)), np.nan); KD = np.full(len(uniq), np.nan)
    for i, u in enumerate(uniq):
        r = day_table(str(pd.Timestamp(u).date()), n)
        if r is not None:
            K[i], KD[i], TT[i] = r
    cols = {f'umT{n}_{k}_k3': np.where(ok, TT[inv, k, jj], np.nan).astype(np.float32) for k in range(n * n)}
    return x.assign(um_k3=np.where(ok, K[inv, jj], np.nan), um_kday=KD[inv], **cols)


# ---- 영국 총 일사 파일의 시각 규약 판별 -------------------------------------------------------------
# 영국 기상청 총 일사 (radiation_flux_in_shortwave_total_downward_at_surface) 는 2026-01-23 대상일 파일부터 값의 시각 기준이 바뀌었다
# (메타데이터는 같음). 그 전에는 '그 시각 뒤 1시간 평균', 그 뒤에는 '그 시각 값' 이다. 직달 파일은 처음부터 '그 시각 값' 이다.
# 판별: 대상일 D 의 파일과 직전 두 파일 (D−1·D−2 대상일, 모두 D−1 17시 전 공개) 각각에서 상자 평균 총·직달 시각 무게중심 차 (시간) 를 재고,
# 그 중앙값이 −0.25 시간 (1시간 평균 −0.5 와 순시값 0 의 가운데) 보다 크면 '순시값' 으로 본다.

@lru_cache(maxsize=4096)
def _uk_tot_dir_centroid(ds):
    z = _load_uk(ds)
    if z is None:
        return None
    v = list(z['vars'])
    if 'total' not in v or 'direct' not in v:
        return None
    a = z['arr'].astype(np.float64); T = np.nanmean(a[:, v.index('total')], (1, 2)); D = np.nanmean(a[:, v.index('direct')], (1, 2))
    if not (np.isfinite(T).all() and np.isfinite(D).all()) or D.sum() < 50 or T.sum() <= 0:
        return None
    h = np.asarray(z['leads'], dtype=np.float64) if 'leads' in z else np.arange(21, 34, dtype=np.float64)
    return float((T * h).sum() / T.sum() - (D * h).sum() / D.sum())


@lru_cache(maxsize=4096)
def uk_total_convention(ds):
    """'mean' (그 시각 뒤 1시간 평균, 2026-01-22 이전) 또는 'inst' (그 시각 값). 판정할 파일이 없으면 'mean'."""
    d = pd.Timestamp(ds)
    c = [_uk_tot_dir_centroid(str((d - pd.Timedelta(days=b)).date())) for b in (0, 1, 2)]
    c = [x for x in c if x is not None]
    if not c:
        return 'mean'
    return 'inst' if float(np.median(c)) > -0.25 else 'mean'


@lru_cache(maxsize=2048)
def _uk_k4_total_conv(ds, n=6):
    """영국 총 일사를 시각 규약에 맞춰 3시간 창으로 평균한다: mean은 1시간 평균값 셋, inst는 사다리꼴 적분."""
    z = _load_uk(ds)
    if z is None:
        return None
    v = list(z['vars'])
    if 'total' not in v:
        return None
    a = z['arr'][:, v.index('total')].astype(np.float64)
    if not np.isfinite(a).any():
        return None
    if uk_total_convention(ds) == 'inst':
        w = np.stack([(.5 * a[3 * i] + a[3 * i + 1] + a[3 * i + 2] + .5 * a[3 * i + 3]) / 3. for i in range(4)])
    else:
        w = np.stack([np.nanmean(a[3 * i:3 * i + 3], 0) for i in range(4)])
    ti = _uk_tiles(n); tw = _tw(ds)
    tm = np.stack([np.bincount(ti, w[i].ravel(), minlength=n * n) / np.maximum(np.bincount(ti, minlength=n * n), 1) for i in range(4)])
    return np.clip(np.where(tw[:, None] > 1, tm / np.maximum(tw[:, None], 1e-9), np.nan), 0, 1.5), tw


def uk_total_day_table(ds, n=6):
    """UM 총 일사 열 꼴 (상자 맑음 (17,), 하루 맑음, 타일 (n², 17)) 의 영국 총 일사 (사상 없음, 시각 규약 판별). 없으면 None."""
    r = _uk_k4_total_conv(ds, n)
    if r is None:
        return None
    k, tw = r
    box = np.nanmean(k, 1)
    if not np.isfinite(box).all():
        return None
    kday = float(np.nansum(box * tw) / max(tw[np.isfinite(box)].sum(), 1e-9))
    return box[WIN], kday, k.T[:, WIN]
