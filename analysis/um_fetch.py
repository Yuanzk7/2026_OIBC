"""기상청 UM 예보 (D−1 00Z) 를 고정 상자로 잘라 날짜별 NPZ로 저장한다.
출처·이용 조건: 기상청 API허브 수치모델 경량화 다운로드, 공공누리 출처표시.
활용가이드의 발표·호출 가능 시각: D−1 00Z는 09KST 발표·15시 이후 호출.
파일별 공개 시각은 제공되지 않아 이 안내를 근거로 쓴다.
https://apihub.kma.go.kr/getAttachFile.do?fileName=%EC%88%98%EC%B9%98%EB%AA%A8%EB%8D%B8%EC%9E%90%EB%A3%8C_%EA%B2%BD%EB%9F%89%ED%99%94_%EC%A1%B0%ED%9A%8C%EC%84%9C%EB%B9%84%EC%8A%A4_%EC%98%A4%ED%94%88API%ED%99%9C%EC%9A%A9%EA%B0%80%EC%9D%B4%EB%93%9C.docx
없는 날은 파일을 만들지 않으며, live=1은 D−1 17:00 KST 뒤 저장을 막는다.
인증키는 ~/.kma_apihub_key에서 읽는다. 명령은 `python analysis/um_fetch.py <시작일> <종료일>`이다.
총 일사는 같은 명령에 `vars=tdsw out=um_g120_tdsw_v1`을 붙여 별도로 받는다."""
import csv
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'g120': dict(nx=491, ny=419, grid='u120', out='um_g120_v1')}
_opts = dict(x.split('=', 1) for x in sys.argv[3:] if '=' in x)
unknown = set(_opts) - {'model', 'vars', 'ef', 'out', 'live'}
if unknown:
    raise ValueError(f'지원하지 않는 옵션: {sorted(unknown)}')
MODEL = _opts.get('model', 'g120')
if MODEL not in MODELS:
    raise ValueError(f'지원하지 않는 모델: {MODEL}')
LIVE = _opts.get('live') == '1'  # 운영 모드에서는 마감 뒤 저장하지 않는다
OUT = ROOT / 'modules/preprocessing/cache' / MODELS[MODEL]['out']
if 'out' in _opts:
    OUT = ROOT / 'modules/preprocessing/cache' / _opts['out']
KEYFILE = Path.home() / '.kma_apihub_key'
BASE = 'https://apihub.kma.go.kr/api/typ06/url/nwp_vars_down.php'
LATLON = 'https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-nwp_latlon_api'
NX, NY = MODELS[MODEL]['nx'], MODELS[MODEL]['ny']
BOX = (33.0, 38.75, 124.5, 130.5)


def args():
    a = sys.argv[1:]
    opts = dict(x.split('=', 1) for x in a[2:])
    return a[0], a[1], opts.get('vars', 'swdr').split(','), [int(h) for h in opts.get('ef', '24,27,30,33').split(',')]


def http(url, p, k, timeout=300):
    return urlopen(Request(url + '?' + urlencode(dict(p, authKey=k)), headers={'User-Agent': 'Mozilla/5.0'}), timeout=timeout).read()


def grid(k):
    f = OUT / f'um_{MODEL}_grid.npz'
    if f.exists():
        z = np.load(f); return z['lat'], z['lon'], z['box']
    arrs = {}
    try:
        for ll in ('lat', 'lon'):
            t = http(LATLON, dict(nwp=MODELS[MODEL]['grid'], latlon=ll, disp='A'), k).decode('cp949', 'replace')
            v = np.array([float(x) for x in re.split(r'[,\s]+', t.split('=', 1)[1].strip()) if re.fullmatch(r'-?\d+(\.\d+)?', x)])
            assert v.size == NX * NY, (ll, v.size)
            arrs[ll] = v.reshape(NY, NX)
    except Exception as e:                                                   # 위경도 API 미승인·한도 → 전체 격자를 float16 으로 저장 (나중에 자름)
        print(f'[um] 격자 위경도 못 받음 ({type(e).__name__}) → 전체 격자 저장 모드', flush=True)
        return None, None, None
    box = (arrs['lat'] >= BOX[0]) & (arrs['lat'] <= BOX[1]) & (arrs['lon'] >= BOX[2]) & (arrs['lon'] <= BOX[3])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, lat=arrs['lat'].astype(np.float32), lon=arrs['lon'].astype(np.float32), box=box)
    print(f'[um] 격자 저장: 상자 안 {int(box.sum()):,} 점 / {NX * NY:,}', flush=True)
    return arrs['lat'], arrs['lon'], box


def parse_bin(b):
    """(ny, nx) float32 또는 None (파일 없음)."""
    if len(b) < NX * NY * 4:
        return None
    nl = b.index(b'\n') + 1
    nx, ny = np.frombuffer(b[nl:nl + 8], dtype='<i4')
    if (nx, ny) != (NX, NY):
        raise ValueError(f'격자 {nx}×{ny}')
    return np.frombuffer(b[nl + 8:nl + 8 + NX * NY * 4], dtype='<f4').reshape(NY, NX)


QUOTA_WORDS = ('활용신청', '한도', '초과', '제한')


def fetch(k, var, tmfc, ef, tries=6):
    t = -1
    while True:
        t += 1
        if t >= tries:
            break
        try:
            b = http(BASE, dict(nwp=MODELS[MODEL].get('nwp', MODEL), sub='unis', vars=var, tmfc=tmfc, ef=str(ef), dataType='BIN'), k)
            if len(b) < 500:
                msg = b.decode('cp949', 'replace').replace(k, '<KEY>')
                if any(w in msg for w in QUOTA_WORDS):
                    print(f'[um] {tmfc} ef{ef} {var}: {msg.strip()[:100]} → 1800s 대기', flush=True); time.sleep(1800); t -= 1; continue
                return None, len(b)                                    # 파일 없음 등 → NaN
            return parse_bin(b), len(b)
        except HTTPError as e:
            msg = e.read()[:200].decode('utf-8', 'replace').replace(k, '<KEY>')
            quota = e.code == 403 or any(w in msg for w in QUOTA_WORDS)
            wait = 1800 if quota else 30 * (t + 1)
            print(f'[um] {tmfc} ef{ef} {var}: HTTP {e.code} {re.sub(chr(10), " ", msg)[:100]} → {wait}s 대기', flush=True); time.sleep(wait)
            if quota:
                t -= 1
        except (URLError, ValueError, TimeoutError, OSError, __import__("http.client").client.HTTPException) as e:
            print(f'[um] {tmfc} ef{ef} {var}: {e} → 재시도', flush=True); time.sleep(20 * (t + 1))
    raise RuntimeError(f'{tmfc} ef{ef} {var} 실패')


def main():
    start, end, vars_, efs = args()
    k = KEYFILE.read_text(encoding='utf-8').strip().splitlines()[0].strip()
    OUT.mkdir(parents=True, exist_ok=True)
    lat, lon, box = grid(k)
    days = pd.date_range(start, end, freq='D')
    print(f'[um] {MODEL} {start}~{end} {len(days)}일, 변수 {vars_}, ef {efs} → {len(days) * len(vars_) * len(efs):,} 호출 (약 {len(days) * len(vars_) * len(efs) * NX * NY * 4 / 1e9:.1f} GB)', flush=True)
    log = OUT / 'pub_log.csv'; new = not log.exists(); t0 = time.time(); n_call = 0; n_bytes = 0
    with log.open('a', newline='', encoding='utf-8') as lf:
        w = csv.writer(lf)
        if new:
            w.writerow(['target_day', 'tmfc_utc', 'fetched_utc', 'bytes', 'vars', 'ef', 'missing'])
        for d in days:
            f = OUT / f'{d:%Y%m%d}.npz'
            if f.exists():
                continue
            tmfc = f'{d - pd.Timedelta(days=1):%Y%m%d}00'                      # D−1 00Z (발표 09시 KST, 활용가이드 표로는 15시 이후 호출 가능)
            full = box is None
            arr = np.full((len(efs), len(vars_), NY, NX) if full else (len(efs), len(vars_), int(box.sum())), np.nan, dtype=np.float16 if full else np.float32); nb = 0; miss = 0
            for ei, ef in enumerate(efs):
                for vi, var in enumerate(vars_):
                    try:
                        g, b = fetch(k, var, tmfc, ef); nb += b; n_call += 1
                    except RuntimeError as e:                                  # 통신 오류가 계속되는 날은 건너뛰고 다음 날로 (나중에 다시 받음)
                        print(f'[um] {d:%Y-%m-%d} 건너뜀: {e}', flush=True); g = None; n_call += 1
                    if g is None:
                        miss += 1
                    else:
                        arr[ei, vi] = g if full else g[box]
                    time.sleep(0.1)
            if miss == len(efs) * len(vars_):                                 # 하루 전부 실패 → 파일 안 만듦 (다음 실행에서 다시)
                w.writerow([f'{d:%Y-%m-%d}', tmfc, pd.Timestamp.now('UTC').strftime('%Y-%m-%dT%H:%M:%SZ'), nb, ','.join(vars_), ','.join(map(str, efs)), miss]); lf.flush(); continue
            if LIVE and pd.Timestamp.now('Asia/Seoul') > (d - pd.Timedelta(days=1)).tz_localize('Asia/Seoul') + pd.Timedelta(hours=17):
                print(f'[um] {d:%Y-%m-%d} 마감 지남 → 저장 안 함 (그날은 UM 없는 경로로 추론)', flush=True)
                w.writerow([f'{d:%Y-%m-%d}', tmfc, pd.Timestamp.now('UTC').strftime('%Y-%m-%dT%H:%M:%SZ'), nb, ','.join(vars_), ','.join(map(str, efs)), 'late']); lf.flush(); continue
            np.savez_compressed(f, arr=arr, ef=np.array(efs), vars=np.array(vars_), tmfc=tmfc, full=full)
            w.writerow([f'{d:%Y-%m-%d}', tmfc, pd.Timestamp.now('UTC').strftime('%Y-%m-%dT%H:%M:%SZ'), nb, ','.join(vars_), ','.join(map(str, efs)), miss]); lf.flush()
            n_bytes += nb
            if n_call % 120 == 0 or miss:
                print(f'[um] {d:%Y-%m-%d} 저장 (결측 {miss}), 누적 {n_call:,} 호출 {n_bytes / 1e9:.2f} GB, {time.time() - t0:.0f}s', flush=True)
    print(f'[um] 끝: {n_call:,} 호출, {n_bytes / 1e9:.2f} GB, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
