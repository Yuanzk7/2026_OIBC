"""영국 기상청 전구 10 km D−1 00Z 일사 예보를 고정 상자로 잘라 날짜별 NPZ로 저장한다.
출처·이용 조건: Met Office AWS Open Data, CC BY-SA (https://registry.opendata.aws/met-office-global-deterministic/).
파일마다 S3 Last-Modified를 검사해 D−1 17:00 KST 뒤면 저장하지 않는다.
명령은 `python analysis/ukmo_fetch.py <시작일> <종료일> [vars=total,direct] [jobs=6]`이다."""
import io
import multiprocessing as mp
import sys
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com/global-deterministic-10km'
OUT = ROOT / 'modules/preprocessing/cache/ukmo_g10_v1'
FILES = {'total': 'radiation_flux_in_shortwave_total_downward_at_surface',
         'direct': 'radiation_flux_in_shortwave_direct_downward_at_surface'}
LEADS = list(range(21, 34))
BOX = (33.0, 38.75, 124.5, 130.5)
BLOCK = 1 << 17


class Range(io.RawIOBase):
    """HTTP 범위 요청 읽기 (블록 캐시). h5py 파일 객체로 쓴다."""

    def __init__(self, s, url):
        self.s, self.url, self.p, self.c, self.size, self.lm, self.nb = s, url, 0, {}, None, None, 0
        self._block(0)

    def _block(self, i):
        if i in self.c:
            return self.c[i]
        for k in range(5):
            try:
                r = self.s.get(self.url, headers={'Range': f'bytes={i * BLOCK}-{(i + 1) * BLOCK - 1}'}, timeout=120)
                if r.status_code == 404:
                    raise FileNotFoundError(self.url)
                r.raise_for_status()
                break
            except FileNotFoundError:
                raise
            except Exception:
                if k == 4:
                    raise
                time.sleep(3 * (k + 1))
        if self.size is None:
            self.size = int(r.headers['Content-Range'].split('/')[-1]); self.lm = r.headers.get('Last-Modified')
        self.c[i] = r.content; self.nb += len(r.content)
        return r.content

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, o, w=0):
        self.p = o if w == 0 else (self.p + o if w == 1 else self.size + o)
        return self.p

    def tell(self):
        return self.p

    def readinto(self, b):
        n = min(len(b), max(self.size - self.p, 0)); got = 0
        while got < n:
            i = self.p // BLOCK; off = self.p % BLOCK; bk = self._block(i)
            m = min(n - got, len(bk) - off)
            if m <= 0:
                break
            b[got:got + m] = bk[off:off + m]; self.p += m; got += m
        return got


def one(s, tmfc, lead, name, sl=None):
    import h5py
    t0 = pd.Timestamp(tmfc, tz='UTC'); v = t0 + pd.Timedelta(hours=lead)
    url = f'{BASE}/{t0:%Y%m%dT%H%MZ}/{v:%Y%m%dT%H%MZ}-PT{lead:04d}H00M-{name}.nc'
    R = Range(s, url)
    with h5py.File(R, 'r') as f:
        key = [k for k in f.keys() if f[k].ndim == 2 and f[k].shape[0] > 100][0]
        if sl is None:
            la, lo = f['latitude'][()], f['longitude'][()]
            ys = np.where((la >= BOX[0]) & (la <= BOX[1]))[0]; xs = np.where((lo >= BOX[2]) & (lo <= BOX[3]))[0]
            sl = (slice(int(ys[0]), int(ys[-1]) + 1), slice(int(xs[0]), int(xs[-1]) + 1), la[ys], lo[xs])
        a = f[key][sl[0], sl[1]].astype(np.float32)
    return a, sl, parsedate_to_datetime(R.lm), R.nb


def day(arg):
    d, vars_ = arg
    d = pd.Timestamp(d); f = OUT / f'{d:%Y%m%d}.npz'
    if f.exists():
        return f'{d:%Y-%m-%d} 있음', 0
    tm = d - pd.Timedelta(days=1); cut = pd.Timestamp(tm.date(), tz='UTC') + pd.Timedelta(hours=8)
    s = requests.Session(); s.headers['User-Agent'] = 'Mozilla/5.0'
    sl = None; out = None; lm_max = None; nb = 0; miss = 0
    for iv, v in enumerate(vars_):
        for il, le in enumerate(LEADS):
            try:
                a, sl, lm, n = one(s, tm, le, FILES[v], sl)
            except FileNotFoundError:
                miss += 1; continue
            if out is None:
                out = np.full((len(LEADS), len(vars_)) + a.shape, np.nan, dtype=np.float32)
            out[il, iv] = a; nb += n
            lm_max = lm if lm_max is None or lm > lm_max else lm_max
    if out is None:
        return f'{d:%Y-%m-%d} 파일 없음', nb
    late = pd.Timestamp(lm_max) > cut
    if late:
        return f'{d:%Y-%m-%d} 늦음 {lm_max:%m-%d %H:%M}', nb
    np.savez_compressed(f, arr=np.round(out, 2), leads=np.array(LEADS), vars=np.array(vars_), lat=sl[2], lon=sl[3], tmfc=f'{tm:%Y%m%d}00', lm_max=str(lm_max), miss=miss, late=late)
    return f'{d:%Y-%m-%d} 저장 등록 {lm_max:%m-%d %H:%M}Z 늦음 {late} 빠짐 {miss}', nb


def main():
    a = [x for x in sys.argv[1:] if '=' not in x]; o = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x)
    unknown = set(o) - {'vars', 'jobs'}
    if unknown:
        raise ValueError(f'지원하지 않는 옵션: {sorted(unknown)}')
    vars_ = o.get('vars', 'total,direct').split(','); jobs = int(o.get('jobs', 6)); OUT.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(a[0], a[1]); t0 = time.time(); tot = 0
    print(f'[uk] {a[0]}~{a[1]} {len(days)}일 변수 {vars_} 작업자 {jobs}', flush=True)
    with mp.Pool(jobs) as p:
        for i, (m, nb) in enumerate(p.imap(day, [(str(d.date()), vars_) for d in days])):
            tot += nb
            print(f'[uk] {m} · 누적 {tot / 1e6:.0f} MB · {time.time() - t0:.0f}s', flush=True)
    print('[uk] 끝', flush=True)


if __name__ == '__main__':
    main()
