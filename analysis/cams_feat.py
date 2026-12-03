"""CAMS D−2 12Z 캐시에서 상자·타일별 시간 맑음과 청천비를 만든다.
모든 발전소에 같은 고정 영역 요약을 쓰며, 자료가 없는 날은 결측으로 둔다."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.solar_geom import HOURS, toa1, _index

ROOT = Path(__file__).resolve().parents[1]
CAMS = ROOT / 'modules/preprocessing/cache/cams_korea_v1'
BOX = (33.0, 38.75, 124.5, 130.5)




@lru_cache(maxsize=4096)
def day_table(date_str, n):
    """KST 날짜 → (상자 맑음 (17,), 하루 맑음, 상자 청천비 (17,), 상자 전운량 (17,), 타일 (n², 17) 또는 None) — 파일 없으면 None."""
    f = CAMS / f'{pd.Timestamp(date_str):%Y%m%d}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    lat, lon, leads = z['lat'], z['lon'], list(z['leads'])
    r = (lat >= BOX[0]) & (lat <= BOX[1]); c = (lon >= BOX[2]) & (lon <= BOX[3])
    i0 = [leads.index(h + 27) for h in HOURS]; i1 = [leads.index(h + 28) for h in HOURS]
    rad = z['rad'][:, :, r][:, :, :, c].astype(np.float64)                 # (2, 리드, 줄, 칸)
    sw = np.maximum(rad[0, i1] - rad[0, i0], 0) / 3600.                    # (17, 줄, 칸) W/m²
    cs = np.maximum(rad[1, i1] - rad[1, i0], 0) / 3600.
    tcc = z['tcc'][:, r][:, :, c][i1].astype(np.float64)
    t = toa1(date_str)
    box = sw.mean((1, 2))
    k = np.clip(np.where(t > 1, box / np.maximum(t, 1e-9), 0.), 0, 1.5)
    kday = float(box.sum() / max(t.sum(), 1e-9))
    cbox = np.clip(np.where(cs.mean((1, 2)) > 1, box / np.maximum(cs.mean((1, 2)), 1e-9), np.nan), 0, 1.5)
    tiles = None
    if n:
        rows, cols = np.array_split(np.arange(sw.shape[1]), n), np.array_split(np.arange(sw.shape[2]), n)
        tm = np.array([sw[:, rr][:, :, cc].mean((1, 2)) for rr in rows for cc in cols])
        tiles = np.clip(np.where(t[None] > 1, tm / np.maximum(t[None], 1e-9), 0.), 0, 1.5)
    return k, kday, cbox, tcc.mean((1, 2)), tiles


def attach_tile(x, rows, n):
    uniq, inv, jj, ok = _index(rows)
    TT = np.full((len(uniq), n * n, len(HOURS)), np.nan)
    KD = np.full(len(uniq), np.nan)
    for i, u in enumerate(uniq):
        r = day_table(str(pd.Timestamp(u).date()), n)
        if r is not None:
            TT[i], KD[i] = r[4], r[1]
    cols = {f'camsT{n}_{k}_k1': np.where(ok, TT[inv, k, jj], np.nan).astype(np.float32) for k in range(n * n)}
    return x.assign(cams_kday=KD[inv], **cols)
