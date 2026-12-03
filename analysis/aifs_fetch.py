"""ECMWF AIFS Single 누적 일사 예보를 고정 상자로 잘라 날짜별 NPZ로 저장한다.
출처·이용 조건: ECMWF Open Data, CC BY 4.0 (https://www.ecmwf.int/en/forecasts/datasets/open-data).
기본 D−1 00Z 회차. 마지막 예측시간 파일의 AWS Last-Modified가 D−1 17:00 KST 뒤면 저장하지 않는다.
GCS 사본을 먼저 받고, 실패하면 AWS에서 받는다.
명령은 `python analysis/aifs_fetch.py <시작일> <종료일> [run=00] [jobs=3]`이다."""
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = next((x.split('=', 1)[1] for x in sys.argv[1:] if x.startswith('run=')), '00'); assert RUN in ('00', '18', '12'), RUN
OUT = ROOT / ('modules/preprocessing/cache/aifs_g25_v1' if RUN == '00' else f'modules/preprocessing/cache/aifs_g25_r{RUN}_v1')
AWS = 'https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com'
GCS = 'https://storage.googleapis.com/ecmwf-open-data'
STEPS = {'00': (18, 24, 30, 36), '18': (24, 30, 36, 42), '12': (30, 36, 42, 48)}[RUN]
LAT = np.arange(38.75, 32.99, -0.25); LON = np.arange(124.5, 130.51, 0.25)
LOCK = threading.Lock()


def get(url, rng=None, tries=8, method='GET'):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=dict({'User-Agent': 'Mozilla/5.0'}, **({'Range': f'bytes={rng[0]}-{rng[1]}'} if rng else {})), method=method)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read() if method == 'GET' else r.headers
        except Exception as e:
            if '404' in str(e) or k == tries - 1:
                raise
            time.sleep(min(60, 4 * (k + 1)))


def decode(buf):
    import eccodes
    with LOCK:
        g = eccodes.codes_new_from_message(buf)
        try:
            ni, nj = eccodes.codes_get(g, 'Ni'), eccodes.codes_get(g, 'Nj'); lat0, lon0 = eccodes.codes_get(g, 'latitudeOfFirstGridPointInDegrees'), eccodes.codes_get(g, 'longitudeOfFirstGridPointInDegrees')
            v = eccodes.codes_get_values(g).reshape(nj, ni)
        finally:
            eccodes.codes_release(g)
    ii = np.rint((lat0 - LAT) / 0.25).astype(int); jj = np.rint(((LON - lon0) % 360) / 0.25).astype(int) % ni
    return v[np.ix_(ii, jj)].astype(np.float32)


def one(target):
    f = OUT / f'{target:%Y%m%d}.npz'
    if f.exists():
        return 'skip'
    deadline = (target - pd.Timedelta(days=1)).tz_localize('UTC') + pd.Timedelta(hours=8)
    init = target - pd.Timedelta(days=1 if RUN == '00' else 2); d = f'{init:%Y%m%d}'
    name = lambda s: f'{d}/{RUN}z/aifs-single/0p25/oper/{d}{RUN}0000-{s}h-oper-fc'
    h = get(f'{AWS}/{name(STEPS[-1])}.grib2', method='HEAD')
    lm = pd.Timestamp(h['Last-Modified']); lm = lm.tz_convert('UTC') if lm.tzinfo else lm.tz_localize('UTC')
    if lm >= deadline:
        return f'late {lm:%m-%d %H:%M}'
    vals = np.full((len(STEPS), len(LAT), len(LON)), np.nan, np.float32)
    for si, s in enumerate(STEPS):
        idx = None
        for base in (GCS, AWS):
            try:
                idx = [json.loads(x) for x in get(f'{base}/{name(s)}.index').decode().splitlines() if x.strip().startswith('{')]; src = base
                break
            except Exception:
                continue
        m = next(x for x in idx if x.get('param') == 'ssrd')
        vals[si] = decode(get(f'{src}/{name(s)}.grib2', (m['_offset'], m['_offset'] + m['_length'] - 1)))
    np.savez_compressed(f, values=vals, steps=np.array(STEPS), init=f'{d}{RUN}', published=f'{lm:%Y-%m-%dT%H:%MZ}')
    return f'ok {lm:%H:%M}'


def main():
    a = [x for x in sys.argv[1:] if '=' not in x]; o = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x); OUT.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(a[0], a[1]); t0 = time.time(); print(f'[af] {a[0]}~{a[1]} {len(days)}일', flush=True)

    def run(d):
        try:
            return d, one(d)
        except Exception as e:
            return d, 'fail ' + str(e)[:50]
    with ThreadPoolExecutor(int(o.get('jobs', 3))) as ex:
        for i, (d, m) in enumerate(ex.map(run, days)):
            if i % 10 == 0 or not m.startswith(('ok', 'skip')):
                print(f'[af] {d:%Y-%m-%d} {m} · {time.time() - t0:.0f}s', flush=True)
    print('[af] 끝', flush=True)


if __name__ == '__main__':
    main()
