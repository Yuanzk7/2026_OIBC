"""NOAA GFS·GEFS 예보를 고정 상자로 잘라 날짜·변수 묶음별 NPZ로 저장한다.
출처·이용 조건: NOAA AWS Open Data, 공공 영역.
GFS: https://noaa-gfs-bdp-pds.s3.amazonaws.com / GEFS: https://noaa-gefs-pds.s3.amazonaws.com
기본 D−1 00Z와 지정한 지연 회차를 받으며, 쓰는 파일 하나라도 D−1 17:00 KST 뒤 등록이면 저장하지 않는다.
등록 시각은 pub_log.csv에 기록한다. 명령은 `python analysis/gfs_fetch.py <시작일> <종료일> [작업자 수] [묶음]`이며, 묶음은 SETS에서 고른다."""
import sys
import threading
import time
from datetime import timezone
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'modules/preprocessing/cache/gfs_korea_v1'
BASE = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com'
GEFS = 'https://noaa-gefs-pds.s3.amazonaws.com'
# 묶음: (예보 시간, [(파일 종류, 변수, 층, 값 종류)]); 값 종류 ave = 6시간 경계부터 평균, inst = 그 시각 값, acc = 앞 6시간 누적
SETS = {'base': ((24, 30, 36), [('gfs', 'DSWRF', 'surface', 'ave'), ('gfs', 'TCDC', 'entire atmosphere', 'ave'), ('gfs', 'LCDC', 'low cloud layer', 'ave')]),
        '3h': ((21, 27, 33), [('gfs', 'DSWRF', 'surface', 'ave')]),
        'ext': ((24, 30, 36), [('gfs', 'TMP', '2 m above ground', 'inst'), ('gfs', 'RH', '2 m above ground', 'inst'),
                               ('gfs', 'PWAT', 'entire atmosphere (considered as a single layer)', 'inst'), ('gfs', 'SNOD', 'surface', 'inst'),
                               ('gfs', 'APCP', 'surface', 'acc'), ('gfs', 'MCDC', 'middle cloud layer', 'ave'), ('gfs', 'HCDC', 'high cloud layer', 'ave'),
                               ('gfs', 'CSNOW', 'surface', 'ave')]),
        'gefs': ((24, 30, 36), [('geavg', 'DSWRF', 'surface', 'ave'), ('geavg', 'TCDC', 'entire atmosphere', 'ave'),
                                ('gespr', 'DSWRF', 'surface', 'ave'), ('gespr', 'TCDC', 'entire atmosphere', 'ave')]),
        'lag18': ((30, 36, 42), [('gfs', 'DSWRF', 'surface', 'ave'), ('gfs', 'TCDC', 'entire atmosphere', 'ave')]),
        'aod': ((24, 27, 30, 33), [('chem', 'AOTK', 'entire atmosphere', 'inst', 'aerosol=Total Aerosol:aerosol_size <2e-05:aerosol_wavelength >=5.45e-07'),
                                   ('chem', 'AOTK', 'entire atmosphere', 'inst', 'aerosol=Dust Dry:aerosol_size <2e-05:aerosol_wavelength >=5.45e-07')])}
INIT = {'lag18': (2, 18)}   # 묶음 → (대상일 앞 날 수, 실행 UTC 시각); 없으면 (1, 0) = D−1 00Z
SET = sys.argv[4] if len(sys.argv) > 4 else 'base'
LEADS, SPECS = SETS[SET]
SUFFIX = '' if SET == 'base' else f'_{SET}'
LAT = np.arange(38.75, 32.99, -0.25)       # 24 줄 (북 → 남, GFS 순서)
LON = np.arange(124.5, 130.51, 0.25)       # 25 칸
LOCK = threading.Lock()                    # ecCodes 는 여러 스레드 동시 해독에 안전하지 않다 (받기만 병렬)


def get(url, rng=None, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={rng[0]}-{rng[1]}'} if rng else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def url_of(init, lead, kind):
    d, hh = init.strftime('%Y%m%d'), f'{INIT.get(SET, (1, 0))[1]:02d}'
    if kind == 'gfs':
        path = f'gfs.{d}/{hh}/atmos' if init >= pd.Timestamp('2021-03-22') else f'gfs.{d}/{hh}'
        return f'{BASE}/{path}/gfs.t{hh}z.pgrb2.0p25.f{lead:03d}'
    if kind == 'chem':
        return f'{GEFS}/gefs.{d}/{hh}/chem/pgrb2ap25/gefs.chem.t{hh}z.a2d_0p25.f{lead:03d}.grib2'
    return f'{GEFS}/gefs.{d}/{hh}/atmos/pgrb2sp25/{kind}.t{hh}z.pgrb2s.0p25.f{lead:03d}'


def ranges(init, lead):
    """[(url, (시작, 끝) 바이트)] 변수 순서대로, idx 줄."""
    cache, out, keep = {}, [], []
    for kind, var, level, how, *extra in SPECS:          # extra = 줄에 더 있어야 하는 글자 (에어로졸 종류·파장)
        url = url_of(init, lead, kind)
        if url not in cache:
            lines = get(url + '.idx').decode().strip().split('\n')
            cache[url] = (lines, [int(x.split(':')[1]) for x in lines])
        lines, off = cache[url]
        span = {'ave': f'{6 * ((lead - 1) // 6)}-{lead} hour ave fcst:', 'inst': f'{lead} hour fcst:', 'acc': f'{lead - 6}-{lead} hour acc fcst:'}[how]
        names = [f':{var}:{level}:{span}'] + ([f':TCDC:{level}:{span}'] if var == 'LCDC' else [])
        i = next(j for j, x in enumerate(lines) if any(t in x for t in names) and all(e.lower() in x.lower() for e in extra))   # 2024-04-17 부터 'Total aerosol'·'Dust dry' 소문자
        out.append((url, (off[i], off[i + 1] - 1 if i + 1 < len(off) else '')))
        keep.append(lines[i])
    return out, keep


def decode(buf):
    with LOCK:
        return _decode(buf)


def _decode(buf):
    import eccodes
    g = eccodes.codes_new_from_message(buf)
    try:
        ni, nj = eccodes.codes_get(g, 'Ni'), eccodes.codes_get(g, 'Nj')
        lat0, lon0 = eccodes.codes_get(g, 'latitudeOfFirstGridPointInDegrees'), eccodes.codes_get(g, 'longitudeOfFirstGridPointInDegrees')
        v = eccodes.codes_get_values(g).reshape(nj, ni)
        if eccodes.codes_get(g, 'bitmapPresent'):          # 육지만 정의된 변수 (SNOD 등) 의 바다 칸 = 결측값
            v = np.where(v == eccodes.codes_get(g, 'missingValue'), np.nan, v)
    finally:
        eccodes.codes_release(g)
    assert ni == 1440 and nj == 721 and abs(lat0 - 90) < 1e-6 and abs(lon0) < 1e-6, (ni, nj, lat0, lon0)
    ii = np.rint((90 - LAT) / 0.25).astype(int)
    jj = np.rint(LON / 0.25).astype(int)
    return v[np.ix_(ii, jj)].astype(np.float32)


def published_at(url, tries=4):
    """버킷 등록 시각 (Last-Modified, UTC) — 공개 시각 검사용."""
    from email.utils import parsedate_to_datetime
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as r:
                return parsedate_to_datetime(r.headers['Last-Modified']).astimezone(timezone.utc)
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def deadline_of(target):
    """대상일 target 의 예측시점 = 전날 17:00 KST = D−1 08:00 UTC. 이보다 늦게 공개된 파일은 쓰지 않는다."""
    return (pd.Timestamp(target) - pd.Timedelta(days=1)).replace(hour=8, minute=0, second=0).tz_localize('UTC')


def one_day(target):
    f = OUT / f'{target:%Y%m%d}{SUFFIX}.npz'
    if f.exists():
        return 'skip'
    init = target - pd.Timedelta(days=INIT.get(SET, (1, 0))[0])
    vals = np.full((len(SPECS), len(LEADS), len(LAT), len(LON)), np.nan, np.float32)
    lines, urls = [], []
    for li, lead in enumerate(LEADS):
        rr, keep = ranges(init, lead)
        lines += keep
        for vi, (url, r) in enumerate(rr):
            urls.append(url)
            vals[vi, li] = decode(get(url, r))
    # 공개 시각 검사: 쓰는 파일 하나라도 전날 17:00 KST 뒤에 등록됐으면 저장하지 않고 기록만 남긴다 (예측에 못 쓰는 날)
    pubs = {u: published_at(u) for u in dict.fromkeys(urls)}
    late = {u: t for u, t in pubs.items() if t > deadline_of(target)}
    with LOCK:
        with open(OUT / 'pub_log.csv', 'a', encoding='utf-8') as g:
            for u, t in pubs.items():
                g.write(f'{target:%Y%m%d},{SET},{u.rsplit("/", 1)[-1]},{t:%Y-%m-%d %H:%M:%S},{int(u in late)}\n')
    if late:
        print(f'[late] {target:%Y-%m-%d} {SET}: 전날 17시 뒤 공개 → 저장 안 함 ' + ', '.join(f'{u.rsplit("/", 1)[-1]} {t:%m-%d %H:%M}Z' for u, t in late.items()), flush=True)
        return 'late'
    np.savez(f, values=vals, idx=np.array(lines), init=str(init.date()))
    return 'ok'


def main(first, last, workers=16):
    OUT.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(first, last, freq='D')
    t0, done, fail = time.time(), 0, []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one_day, d): d for d in days}
        for fu in futs:
            d = futs[fu]
            try:
                fu.result(); done += 1
            except Exception as e:
                fail.append((str(d.date()), repr(e)[:120]))
            if done and done % 50 == 0:
                print(f'{done}/{len(days)} {time.time() - t0:.0f}s 실패 {len(fail)}', flush=True)
    print(f'끝 {done}/{len(days)} {time.time() - t0:.0f}s 실패 {len(fail)}', flush=True)
    for x in fail[:20]:
        print('  실패', *x)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
