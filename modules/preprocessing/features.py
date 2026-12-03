"""대회 예보와 외부 예보 캐시로 UM·영국 판의 HGB 입력 표와 신경망 입력 묶음을 만든다.
ts는 KST 1시간 구간의 끝이며, 대상일은 (ts − 1시간)의 날짜다.
입력 열과 내부 적합용 대체 열은 frame.attrs['strict_context']에 기록한다.
외부 예보는 모든 발전소에 같은 고정 영역 요약을 쓴다. 자료 출처는 README.md에 있다."""
from __future__ import annotations

from . import competition_features as _base
from .competition_features import (
    _hgb_np, _hgb_pd, _hgb_Path, _hgb_DATA, _hgb_ThreadPoolExecutor,
    _hgb_log, _hgb_warnings, _thermal_sites, _thermal_fill,
    _thermal_neighbors, _thermal_DAY0, _thermal_ND,
)

_BASE_SHA256 = '0762d5d694d366da5a91bfbf1cf53f2e5e9a22489f6cde66da7b508c7808c089'

# ---------------------------------------------------------------- 패널 눈 덮임 지수
_snowc_KEEP = (0.5, 0.3)   # 하루 남는 비율 = exp(−(a + b·도일)), 도일 = Σ칸 max(기온, 0)/24 (℃·일)
SNOW_COLUMNS = ("snc_wa", "snc_wa_nn8", "snc_wb", "snc_wb_nn8")


def _snowc_cube(provider, variable):
    """[관측지점, 날, 칸 0..23] 17시 회차 예보 (정각만, 하루 안 보간)."""
    np, pd = _hgb_np, _hgb_pd
    sites = _thermal_sites()
    st = f"{provider}_station"
    names = sorted(sites[st].unique())
    f = pd.concat([pd.read_parquet(_hgb_DATA / part / f"forecast_{provider}.parquet", columns=[st, "round", "ts", variable])
                   for part in ("train", "test")], ignore_index=True)
    f = f[((f["round"] == 17) & (f.ts.dt.minute == 0) & (f.ts.dt.second == 0)).to_numpy()].reset_index(drop=True)
    local = f.ts.dt.tz_convert("Asia/Seoul").dt.tz_localize(None) - pd.Timedelta(hours=1)
    day = (local.dt.normalize().to_numpy().astype("datetime64[D]") - _thermal_DAY0).astype(int)
    hour = local.dt.hour.to_numpy()
    station = pd.Index(names).get_indexer(f[st])
    ok = (station >= 0) & (day >= 0) & (day < _thermal_ND)
    cube = np.full((len(names), _thermal_ND, 24), np.nan)
    cube[station[ok], day[ok], hour[ok]] = f[variable].to_numpy(float)[ok]
    return names, _thermal_fill(cube)


def _snowc_tables():
    """대상일 이전 예보만 적분한 눈 덮임 지수를 {열 이름: [발전소(sites.csv 순서), 날]}로 반환한다."""
    np, pd = _hgb_np, _hgb_pd
    sites = _thermal_sites()
    a, b = _snowc_KEEP
    out = {}
    for p, sv, tv in (("wa", "wa_snow", "wa_temp"), ("wb", "wb_snow", "wb_temp")):
        names, snow = _snowc_cube(p, sv)
        _, temp = _snowc_cube(p, tv)
        fall = np.nansum(np.clip(snow, 0, None), -1)
        dd = np.nansum(np.clip(temp, 0, None), -1) / 24.0
        keep = np.exp(-(a + b * dd))
        cover = np.zeros_like(fall)
        for d in range(1, fall.shape[1]):
            cover[:, d] = (cover[:, d - 1] + fall[:, d - 1]) * keep[:, d - 1]
        code = pd.Index(names).get_indexer(sites[f"{p}_station"])
        nb = _thermal_neighbors(sites, f"{p}_station", names)
        out[f"snc_{p}"] = cover[code]
        out[f"snc_{p}_nn8"] = cover[nb].mean(1)
    return sites, {k: out[k].astype(np.float32) for k in SNOW_COLUMNS}


def _snowc_columns(frame):
    """눈 덮임 지수 4열을 HGB 입력 끝에 더한다 (행 순서·개수 유지)."""
    np, pd = _hgb_np, _hgb_pd
    contract = dict(frame.attrs["strict_context"])
    sites, tables = _snowc_tables()
    local = (frame.ts - pd.Timedelta(hours=1)).dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    day = (local.dt.normalize().to_numpy().astype("datetime64[D]") - _thermal_DAY0).astype(int)
    site = pd.Index(sites.site_id.astype(str)).get_indexer(frame.site_id.astype(str))
    if (site < 0).any() or (day < 0).any() or (day >= _thermal_ND).any():
        raise ValueError("Snow cover table does not cover every row")
    for name in SNOW_COLUMNS:
        frame[name] = tables[name][site, day]
    contract["base_numeric_columns"] = list(contract["base_numeric_columns"]) + list(SNOW_COLUMNS)
    contract["outer_input_count"] = contract["outer_input_count"] + len(SNOW_COLUMNS)
    contract["snow_columns"] = list(SNOW_COLUMNS)
    frame.attrs["strict_context"] = contract
    return frame


# ---------------------------------------------------------------- 외부 수치예보 GFS·GEFS 전국 요약 열

_gfs_ROOT = _hgb_Path(__file__).resolve().parents[2]
_gfs_DIR = _gfs_ROOT / 'modules/preprocessing/cache/gfs_korea_v1'
GFS_COLUMNS = ('gfs_kday', 'gfs_sw3', 'gfs_k3', 'gfs_tcc6', 'gfs_lcc6')
GEFS_COLUMNS = ('gefs_sw6', 'gefs_tcc6', 'gefs_kday')
GFS_VARIANT = {'lag': ('lag_kday', 'lag_k6', 'lag_tcc6')}

GEFS_TILES = (6,)              # 고정 타일 나눔 (GEFS 앙상블 평균 6시간 일사; 상자 24줄·25칸을 고르게, 발전소 좌표와 무관), 변형용 열 gefsT<n>_<i>_k6


def _gefs_tile_k6(day, n, toa6):
    """KST 날짜 → GEFS 앙상블 평균 6시간 타일 맑음 (n², 3). 자료가 없으면 None."""
    np = _hgb_np
    f = _gfs_DIR / f'{day:%Y%m%d}_gefs.npz'
    if not f.exists():
        return None
    v = np.load(f)['values'][0]
    rows, cols = np.array_split(np.arange(24), n), np.array_split(np.arange(25), n)
    out = np.array([[np.nanmean(v[j][np.ix_(r, c)]) for j in range(3)] for r in rows for c in cols])
    return out / np.maximum(toa6[None], 1e-9)


_cams_DIR = _gfs_ROOT / 'modules/preprocessing/cache/cams_korea_v1'   # 대상일 D 의 D−2 12Z 실행 (analysis/cams_fetch.py)
_umt_DIR = _gfs_ROOT / 'modules/preprocessing/cache/um_g120_tdsw_v1'   # 같은 UM 실행의 총 일사 (tdsw), 변형용 열 umtot6
_um_DIR = _gfs_ROOT / 'modules/preprocessing/cache/um_g120_v1'       # 기상청 UM 지역모델 g120 (12 km) 대상일 D 의 D−1 00Z 실행 (analysis/um_fetch.py; 2026-03-31 생산 종료)
UM_TILES = (6,)                # 고정 타일 나눔 (같은 상자 북위 33~38.75°·동경 124.5~130.5° 를 등간격 위경도 칸으로; 발전소 좌표와 무관)
UM_WIN = _hgb_np.clip((_hgb_np.arange(4, 4 + 17) - 6) // 3, 0, 3)   # KST 칸 시작 4~20시 → UM 3시간 창 0~3 (06~09·09~12·12~15·15~18; 밖은 가장 가까운 창)
CAMS_TILES = (6,)              # 고정 타일 나눔 (GFS 상자 북위 33~38.75°·동경 124.5~130.5° 안 0.4° 격자를 고르게; GFS 타일과 같은 경계)
CAMS_HOURS = 17                # KST 칸 시작 4~20시 (리드 h+27 → h+28)
CAMS_BOX = (33.0, 38.75, 124.5, 130.5)


def _cams_day(day, toa1):
    """KST 날짜 → CAMS 상자 1시간 일사·하루 맑음과 타일별 맑음. 없으면 None."""
    np = _hgb_np
    f = _cams_DIR / f'{day:%Y%m%d}.npz'
    if not f.exists():
        return None
    try:
        z = np.load(f)
        lat, lon, leads = z['lat'], z['lon'], list(z['leads'])
        r = (lat >= CAMS_BOX[0]) & (lat <= CAMS_BOX[1]); c = (lon >= CAMS_BOX[2]) & (lon <= CAMS_BOX[3])
        i0 = [leads.index(h + 27) for h in range(4, 4 + CAMS_HOURS)]; i1 = [leads.index(h + 28) for h in range(4, 4 + CAMS_HOURS)]
        rad = z['rad'][0][:, r][:, :, c].astype(np.float64)
    except Exception:                  # 받는 중인 파일 등 → 그 날 없음
        return None
    sw = np.maximum(rad[i1] - rad[i0], 0) / 3600.
    box = sw.mean((1, 2))
    out = dict(box_sw=box, kday=float(box.sum() / max(toa1.sum(), 1e-9)), tiles={})
    for n in CAMS_TILES:
        rows, cols = np.array_split(np.arange(sw.shape[1]), n), np.array_split(np.arange(sw.shape[2]), n)
        tm = np.array([sw[:, rr][:, :, cc].mean((1, 2)) for rr in rows for cc in cols])
        out['tiles'][n] = np.clip(np.where(toa1[None] > 1, tm / np.maximum(toa1[None], 1e-9), 0.), 0, 1.5)
    return out


def _um_day(day, toa1, src=None, var='swdr'):
    """KST 날짜 → UM 상자·타일 맑음과 하루 맑음. 자료가 없으면 None.
    ef 24·27·30·33은 KST 06~09·09~12·12~15·15~18시 평균이며, 같은 창 대기 상한 평균으로 나눈다."""
    np = _hgb_np
    f = (src or _um_DIR) / f'{day:%Y%m%d}.npz'
    g = _um_DIR / 'um_g120_grid.npz'
    if not f.exists() or not g.exists():
        return None
    try:
        z = np.load(f); sw = z['arr'][:, list(z['vars']).index(var)].astype(np.float64)        # (4 창, 점)
        gz = np.load(g); box = gz['box']; lat = gz['lat'][box]; lon = gz['lon'][box]
    except Exception:
        return None
    if sw.shape[0] != 4 or not np.isfinite(sw).any():
        return None
    tw = np.array([toa1[2 + 3 * w:5 + 3 * w].mean() for w in range(4)])                           # 창별 1시간 TOA 평균 (칸 4~20 중 6~8, 9~11, 12~14, 15~17시)
    bx = np.nanmean(sw, 1)
    k4 = np.clip(np.where(tw > 1, bx / np.maximum(tw, 1e-9), np.nan), 0, 1.5)
    out = dict(box_k=k4[UM_WIN], kday=float(np.nansum(bx) / max(tw[np.isfinite(bx)].sum(), 1e-9)), tiles={})
    for n in UM_TILES:
        la = np.clip(np.floor((lat - CAMS_BOX[0]) / (CAMS_BOX[1] - CAMS_BOX[0]) * n), 0, n - 1); lo = np.clip(np.floor((lon - CAMS_BOX[2]) / (CAMS_BOX[3] - CAMS_BOX[2]) * n), 0, n - 1)
        ti = (la * n + lo).astype(int)
        tm = np.array([np.nanmean(sw[:, ti == k], 1) if (ti == k).any() else np.full(4, np.nan) for k in range(n * n)])   # (n², 4)
        out['tiles'][n] = np.clip(np.where(tw[None] > 1, tm / np.maximum(tw[None], 1e-9), np.nan), 0, 1.5)[:, UM_WIN]
    return out


GFS_TILES = (6,)               # 고정 타일 나눔 (상자 24줄·25칸을 고르게; 발전소 좌표와 무관), 변형용 열 gfsT<n>_<i>_k3

def _gfs_tile_k3(day, n, toa3):
    """KST 날짜 → GFS 3시간 타일 맑음 (n², 6). 자료가 없으면 None."""
    np = _hgb_np
    f6, f3 = _gfs_DIR / f'{day:%Y%m%d}.npz', _gfs_DIR / f'{day:%Y%m%d}_3h.npz'
    if not f6.exists():
        return None
    v6 = np.load(f6)['values'][0]
    v3 = np.load(f3)['values'][0] if f3.exists() else None
    rows, cols = np.array_split(np.arange(24), n), np.array_split(np.arange(25), n)
    out = []
    for r in rows:
        for c in cols:
            sw6 = np.nanmean(v6[:, r][:, :, c], (1, 2))
            if v3 is not None:
                a = np.nanmean(v3[:, r][:, :, c], (1, 2))
                sw3 = np.ravel([[x, 2 * y - x] for x, y in zip(a, sw6)])
            else:
                sw3 = np.repeat(sw6, 2)
            out.append(np.maximum(sw3, 0) / np.maximum(toa3, 1e-9))
    return np.array(out)


_gfs_LAT0, _gfs_LON0 = 35.9, 127.5


def _gfs_toa(start_utc, hours):
    np, pd = _hgb_np, _hgb_pd
    t = start_utc + pd.to_timedelta(np.arange(5, hours * 60, 10), unit='min')
    doy = t.dayofyear.to_numpy(); hr = (t.hour + t.minute / 60).to_numpy()
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.deg2rad((hr * 60 + eqt + 4 * _gfs_LON0) / 4 - 180); la = np.deg2rad(_gfs_LAT0)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return float(np.mean(1361 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365)) * np.maximum(cz, 0)))


def _gfs_load(day, suffix):
    f = _gfs_DIR / f'{day:%Y%m%d}{suffix}.npz'
    return _hgb_np.nanmean(_hgb_np.load(f)['values'], (2, 3)) if f.exists() else None


def _gfs_day_table(day):
    """KST 날짜 → GFS·GEFS 상자 요약, 대기 상한, lag18. 없는 묶음은 NaN."""
    np, pd = _hgb_np, _hgb_pd
    v6, a3, ge, lg = (_gfs_load(day, k) for k in ('', '_3h', '_gefs', '_lag18'))
    start = pd.Timestamp(day, tz='Asia/Seoul') + pd.Timedelta(hours=3)
    toa3 = np.array([_gfs_toa((start + pd.Timedelta(hours=3 * j)).tz_convert('UTC'), 3) for j in range(6)])
    toa6 = np.array([_gfs_toa((start + pd.Timedelta(hours=6 * j)).tz_convert('UTC'), 6) for j in range(3)])
    if v6 is None:
        base = None
    else:
        sw3 = np.ravel([[x, 2 * y - x] for x, y in zip(a3[0], v6[0])]) if a3 is not None else np.repeat(v6[0], 2)
        base = (np.maximum(sw3, 0), toa3, np.repeat(v6[1], 2), np.repeat(v6[2], 2))
    more = np.full((2, 3), np.nan)
    if ge is not None:
        more[:] = ge[:2]
    return base, more, toa6, lg


def _gfs_columns(frame, include_um_total=True):
    """GFS·GEFS 상자 요약과 외부 예보 타일을 HGB 입력에 더한다 (행 순서·개수 유지, 모든 발전소 같은 값)."""
    np, pd = _hgb_np, _hgb_pd
    contract = dict(frame.attrs["strict_context"])
    slot = (frame.ts - pd.Timedelta(hours=1)).dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    day = slot.dt.normalize().to_numpy()
    hr = slot.dt.hour.to_numpy()
    uniq, inv = np.unique(day, return_inverse=True)
    with _hgb_ThreadPoolExecutor(8) as ex:
        tables = list(ex.map(lambda u: _gfs_day_table(pd.Timestamp(u)), uniq))
    tab = np.full((len(uniq), 4, 6), np.nan); more = np.full((len(uniq), 2, 3), np.nan); toa6 = np.full((len(uniq), 3), np.nan)
    lag = np.full((len(uniq), 2, 3), np.nan)                 # D−2 18Z GFS 6시간 평균 DSWRF·TCDC (KST 03-09·09-15·15-21)
    for i, (b, m, t6, lg) in enumerate(tables):
        if lg is not None:
            lag[i] = lg
        if b is not None:
            tab[i] = np.stack(b)
        more[i], toa6[i] = m, t6
    kday = np.nansum(tab[:, 0], 1) / np.maximum(np.nansum(tab[:, 1], 1), 1e-9)
    kday[~np.isfinite(tab[:, 0]).all(1)] = np.nan
    j3 = np.where((hr >= 3) & (hr < 21), (hr - 3) // 3, -1)
    ok = j3 >= 0
    jj, j6 = np.where(ok, j3, 0), np.where(ok, j3 // 2, 0)
    pick = lambda c: np.where(ok, tab[inv, c, jj], np.nan)
    pick6 = lambda c: np.where(ok, more[inv, c, j6], np.nan)
    sw3, t3 = pick(0), pick(1)
    frame["gfs_kday"] = kday[inv]
    frame["gfs_sw3"] = sw3
    frame["gfs_k3"] = np.where(t3 > 1, sw3 / np.maximum(t3, 1e-9), np.nan)
    frame["gfs_tcc6"] = pick(2)
    frame["gfs_lcc6"] = pick(3)
    for c, name in enumerate(('gefs_sw6', 'gefs_tcc6')):
        frame[name] = pick6(c)
    frame["gefs_kday"] = (more[:, 0].sum(1) / np.maximum(toa6.sum(1), 1e-9))[inv]
    frame["lag_kday"] = (lag[:, 0].sum(1) / np.maximum(toa6.sum(1), 1e-9))[inv]
    tile_names = {}
    start3 = [pd.Timestamp(u, tz='Asia/Seoul') + pd.Timedelta(hours=3) for u in uniq]
    toa3 = np.array([[_gfs_toa((s0 + pd.Timedelta(hours=3 * j)).tz_convert('UTC'), 3) for j in range(6)] for s0 in start3])
    for n in GFS_TILES:
        T = np.full((len(uniq), n * n, 6), np.nan)
        for i, u in enumerate(uniq):
            t = _gfs_tile_k3(pd.Timestamp(u), n, toa3[i])
            if t is not None:
                T[i] = t
        tile_names[f'tile{n}'] = [f'gfsT{n}_{k}_k3' for k in range(n * n)]
        for k in range(n * n):
            frame[f'gfsT{n}_{k}_k3'] = np.where(ok, T[inv, k, jj], np.nan).astype(np.float32)
    for n in GEFS_TILES:
        T = np.full((len(uniq), n * n, 3), np.nan)
        for i, u in enumerate(uniq):
            t = _gefs_tile_k6(pd.Timestamp(u), n, toa6[i])
            if t is not None:
                T[i] = t
        tile_names[f'gefstile{n}'] = [f'gefsT{n}_{k}_k6' for k in range(n * n)]
        for k in range(n * n):
            frame[f'gefsT{n}_{k}_k6'] = np.where(ok, T[inv, k, j6], np.nan).astype(np.float32)
    j1 = hr - 4
    ok1 = (j1 >= 0) & (j1 < CAMS_HOURS)
    jj1 = np.where(ok1, j1, 0)
    toa1 = np.array([[_gfs_toa((pd.Timestamp(u, tz='Asia/Seoul') + pd.Timedelta(hours=4 + h)).tz_convert('UTC'), 1) for h in range(CAMS_HOURS)] for u in uniq])
    CD = [_cams_day(pd.Timestamp(u), toa1[i]) for i, u in enumerate(uniq)]
    pickd = lambda key: np.array([d[key] if d is not None else np.full(CAMS_HOURS, np.nan) for d in CD])
    KD = np.array([d['kday'] if d is not None else np.nan for d in CD])
    frame['cams_kday'] = KD[inv].astype(np.float32)
    SW = pickd('box_sw')   # 신경망 시간 모양 보정용 CAMS 상자 1시간 일사
    j1c = np.where((hr >= 4) & (hr < 4 + CAMS_HOURS), hr - 4, -1)   # 신경망 1시간 모양 보정용 CAMS 상자 1시간 일사
    frame['cams_sw1'] = np.where(j1c >= 0, SW[inv, np.maximum(j1c, 0)], np.nan).astype(np.float32)
    for n in CAMS_TILES:
        T = np.array([d['tiles'][n] if d is not None else np.full((n * n, CAMS_HOURS), np.nan) for d in CD])
        names_t = [f'camsT{n}_{k}_k1' for k in range(n * n)]
        tile_names[f'camstile{n}'] = names_t + ['cams_kday']
        for k in range(n * n):
            frame[names_t[k]] = np.where(ok1, T[inv, k, jj1], np.nan).astype(np.float32)
    _hgb_log(f"CAMS 전지구 예보 (D−2 12Z): 날 {len(uniq)} 중 없음 {int(sum(d is None for d in CD))}")
    UD = [_um_day(pd.Timestamp(u), toa1[i]) for i, u in enumerate(uniq)]
    frame['um_kday'] = np.array([d['kday'] if d is not None else np.nan for d in UD])[inv].astype(np.float32)
    UK = np.array([d['box_k'] if d is not None else np.full(CAMS_HOURS, np.nan) for d in UD])
    frame['um_k3'] = np.where(ok1, UK[inv, jj1], np.nan).astype(np.float32)
    for n in UM_TILES:
        T = np.array([d['tiles'][n] if d is not None else np.full((n * n, CAMS_HOURS), np.nan) for d in UD])
        names_u = [f'umT{n}_{k}_k3' for k in range(n * n)]
        tile_names[f'umtile{n}'] = names_u + ['um_k3', 'um_kday']
        for k in range(n * n):
            frame[names_u[k]] = np.where(ok1, T[inv, k, jj1], np.nan).astype(np.float32)
    _hgb_log(f"기상청 UM 지역모델 (D−1 00Z, 2026-03-31 생산 종료): 날 {len(uniq)} 중 없음 {int(sum(d is None for d in UD))}")
    if include_um_total:
        UT = [_um_day(pd.Timestamp(u), toa1[i], _umt_DIR, 'tdsw') for i, u in enumerate(uniq)]          # UM 총 일사 (같은 실행·같은 창·같은 타일)
        frame['umt_kday'] = np.array([d['kday'] if d is not None else np.nan for d in UT])[inv].astype(np.float32)
        UKT = np.array([d['box_k'] if d is not None else np.full(CAMS_HOURS, np.nan) for d in UT])
        frame['umt_k3'] = np.where(ok1, UKT[inv, jj1], np.nan).astype(np.float32)
        for n in UM_TILES:
            T = np.array([d['tiles'][n] if d is not None else np.full((n * n, CAMS_HOURS), np.nan) for d in UT])
            names_t = [f'umtT{n}_{k}_k3' for k in range(n * n)]
            tile_names[f'umtot{n}'] = names_t + ['umt_k3', 'umt_kday']
            for k in range(n * n):
                frame[names_t[k]] = np.where(ok1, T[inv, k, jj1], np.nan).astype(np.float32)
        _hgb_log(f"기상청 UM 총 일사 (tdsw, gfs13): 날 {len(uniq)} 중 없음 {int(sum(d is None for d in UT))}")
        _sp_src = ('um_kday', 'gfs_kday', 'cams_kday', 'gefs_kday')                                       # 모델 간 하루 맑음 불일치 (umspread)
        if all(c in frame.columns for c in _sp_src):
            _v = frame[list(_sp_src)].to_numpy(dtype=np.float64)
            with _hgb_warnings.catch_warnings():
                _hgb_warnings.simplefilter('ignore', RuntimeWarning)
                frame['nwp_kday_sd'] = np.nanstd(_v, axis=1).astype(np.float32)
                frame['nwp_kday_rng'] = (np.nanmax(_v, axis=1) - np.nanmin(_v, axis=1)).astype(np.float32)
            frame['nwp_um_minus_cams'] = (frame['um_kday'].to_numpy(dtype=np.float64) - frame['cams_kday'].to_numpy(dtype=np.float64)).astype(np.float32)
            tile_names['umspread'] = ['nwp_kday_sd', 'nwp_kday_rng', 'nwp_um_minus_cams']
            _hgb_log(f"UM 퍼짐 (gfs14): 하루 맑음 4모델 표준편차 평균 {np.nanmean(frame['nwp_kday_sd']):.3f}")
        else:
            _hgb_log(f"UM 퍼짐 (gfs14): 원천 열 없음 {[c for c in _sp_src if c not in frame.columns]}")
    frame["lag_k6"] = np.where(ok, lag[inv, 0, j6] / np.maximum(toa6[inv, j6], 1e-9), np.nan)
    frame["lag_tcc6"] = np.where(ok, lag[inv, 1, j6], np.nan)
    names = list(GFS_COLUMNS) + list(GEFS_COLUMNS)
    _hgb_log(f"GFS·GEFS 전국 요약 {len(names)}열: 날 {len(uniq)} 중 GFS·GEFS 없음 {int(sum(t[0] is None for t in tables))}·{int(np.isnan(more[:, 0, 0]).sum())}")
    contract["base_numeric_columns"] = list(contract["base_numeric_columns"]) + names
    contract["outer_input_count"] = contract["outer_input_count"] + len(names)
    contract["gfs_columns"] = names
    contract["gfs_variant_columns"] = dict({k: list(v) for k, v in GFS_VARIANT.items()}, **tile_names)
    contract["external_sources"] = ["NOAA GFS 0.25 + GEFS 0.25 (ens mean/std) AWS Open Data, D-1 00Z run, Korea box mean (same value for all sites)",
                                    "Copernicus CAMS global atmospheric composition forecasts, D-2 12Z run, fixed box/tiles (CC-BY 4.0)",
                                    "KMA UM regional model (RDAPS g120 12 km) downward shortwave, D-1 00Z run via KMA API Hub (nwp_vars_down.php, 공공누리 출처표시), fixed 6x6 tiles (same value for all sites); production ended 2026-03-31"]
    frame.attrs["strict_context"] = contract
    return frame


def _response_raw_cache_paths(include_test):
    return _base._response_raw_cache_paths(include_test, source_sha=_BASE_SHA256)


def build(cutoff, inner_cutoff=None, jobs=4, *, include_um_total=True):
    frame = _base._build_base(cutoff, inner_cutoff, jobs, source_sha=_BASE_SHA256)
    frame = _gfs_columns(_snowc_columns(frame), include_um_total=include_um_total)
    frame = _base._attach_neural(frame, source_sha=_BASE_SHA256)
    frame.attrs['hybrid_context'].update(
        gfs_source_sha256=_base._response_sha(__file__),
        external_sources=['NOAA GFS 0.25 + GEFS 0.25 AWS Open Data, D-1 00Z, Korea box mean'])
    return frame
