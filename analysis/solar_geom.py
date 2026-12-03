"""KST 칸 시작 4~20시의 대기 상한 일사와 행별 날짜·시간 색인을 계산한다.
입력 ts는 1시간 구간의 끝 시각이며, 일사는 고정 상자 중심에서 계산한다."""
from functools import lru_cache

import numpy as np
import pandas as pd

from analysis.gfs_feat import _toa

HOURS = np.arange(4, 21)


@lru_cache(maxsize=None)
def toa1(date_str):
    d = pd.Timestamp(date_str, tz='Asia/Seoul')
    return np.array([_toa((d + pd.Timedelta(hours=int(h))).tz_convert('UTC'), 1) for h in HOURS])


def _index(rows):
    slot = pd.DatetimeIndex(rows.ts).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)
    day = slot.normalize().tz_localize(None)
    j = np.asarray(slot.hour) - HOURS[0]
    ok = (j >= 0) & (j < len(HOURS))
    uniq, inv = np.unique(np.asarray(day), return_inverse=True)
    return uniq, inv, np.where(ok, j, 0), ok
