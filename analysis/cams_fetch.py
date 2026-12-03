"""Copernicus CAMS 일사·청천 일사·운량 예보를 고정 상자로 잘라 날짜별 NPZ로 저장한다.
출처: https://ads.atmosphere.copernicus.eu/datasets/cams-global-atmospheric-composition-forecasts
CC BY 4.0. Generated using Copernicus Atmosphere Monitoring Service information 2026.
D−2 12Z 회차는 22:00 UTC 배포로 D−1 17:00 KST 전에 공개된다. 파일별 공개 시각은 제공되지 않는다.
인증은 ~/.cdsapirc를 사용한다. 명령은 `python analysis/cams_fetch.py <시작월 YYYY-MM> <종료월 YYYY-MM> [작업자 수]`이다."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'modules/preprocessing/cache/cams_korea_v1'
RAW = OUT / 'raw'
DATASET = 'cams-global-atmospheric-composition-forecasts'
VARS = ['surface_solar_radiation_downwards', 'surface_solar_radiation_downward_clear_sky', 'total_cloud_cover']
LEADS = list(range(30, 49))
AREA = [39.2, 124.0, 32.4, 131.2]   # 북·서·남·동


def fetch_month(month):
    """실행 달 month (Timestamp) 의 모든 날 12Z 실행을 한 요청으로 받는다."""
    import cdsapi
    dst = RAW / f'{month:%Y%m}.grib'
    if dst.exists() and dst.stat().st_size > 0:
        return month, 'skip', 0.
    first, last = month, month + pd.offsets.MonthEnd(0)
    req = {'variable': VARS, 'date': [f'{first:%Y-%m-%d}/{last:%Y-%m-%d}'], 'time': ['12:00'], 'leadtime_hour': [str(x) for x in LEADS],
           'type': ['forecast'], 'area': AREA, 'data_format': 'grib'}
    t0 = time.time()
    for k in range(5):
        try:
            tmp = dst.with_suffix('.part')
            cdsapi.Client(quiet=True, progress=False).retrieve(DATASET, req).download(str(tmp))
            tmp.replace(dst)
            return month, 'ok', time.time() - t0
        except Exception as e:   # 대기열 오류 등 → 다시
            print(f'[cams] {month:%Y-%m} 실패 {k + 1}: {str(e)[:200]}', flush=True)
            time.sleep(60 * (k + 1))
    return month, 'fail', time.time() - t0


def unpack(month):
    """달 GRIB → 대상일 (실행일 + 2) npz."""
    import eccodes
    src = RAW / f'{month:%Y%m}.grib'
    data = {}
    lat = lon = None
    with open(src, 'rb') as f:
        while True:
            g = eccodes.codes_grib_new_from_file(f)
            if g is None:
                break
            name, date, step = eccodes.codes_get(g, 'shortName'), str(eccodes.codes_get(g, 'dataDate')), int(eccodes.codes_get(g, 'stepRange'))
            ni, nj = eccodes.codes_get(g, 'Ni'), eccodes.codes_get(g, 'Nj')
            v = eccodes.codes_get_values(g).reshape(nj, ni).astype(np.float32)
            if lat is None:
                la0, la1 = eccodes.codes_get(g, 'latitudeOfFirstGridPointInDegrees'), eccodes.codes_get(g, 'latitudeOfLastGridPointInDegrees')
                lo0, lo1 = eccodes.codes_get(g, 'longitudeOfFirstGridPointInDegrees'), eccodes.codes_get(g, 'longitudeOfLastGridPointInDegrees')
                lat, lon = np.linspace(la0, la1, nj), np.linspace(lo0, lo1, ni)
            eccodes.codes_release(g)
            data.setdefault(date, {}).setdefault(name, {})[step] = v
    n = 0
    for date, d in data.items():
        if not all(k in d and len(d[k]) == len(LEADS) for k in ('ssrd', 'ssrdc', 'tcc')):
            continue
        target = pd.Timestamp(date) + pd.Timedelta(days=2)
        rad = np.stack([np.stack([d[k][s] for s in LEADS]) for k in ('ssrd', 'ssrdc')])
        tcc = np.stack([d['tcc'][s] for s in LEADS])
        np.savez_compressed(OUT / f'{target:%Y%m%d}.npz', rad=rad, tcc=tcc, lat=lat, lon=lon, leads=np.array(LEADS), run=f'{date}12')
        n += 1
    return n


if __name__ == '__main__':
    a, b = pd.Timestamp(sys.argv[1] + '-01'), pd.Timestamp(sys.argv[2] + '-01')
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    RAW.mkdir(parents=True, exist_ok=True)
    months = list(pd.date_range(a, b, freq='MS'))[::-1]   # 최근 달부터
    print(f'[cams] {len(months)}달 {months[-1]:%Y-%m}~{months[0]:%Y-%m}, 동시 {workers}', flush=True)
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_month, m) for m in months]
        for fu in as_completed(futs):
            m, st, sec = fu.result()
            n = unpack(m) if st in ('ok', 'skip') else 0
            print(f'[cams] {m:%Y-%m} {st} {sec / 60:.1f}분 · 대상일 {n}개 {time.strftime("%H:%M")}', flush=True)
    print('[cams] 끝', flush=True)
