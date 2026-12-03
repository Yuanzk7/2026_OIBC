"""공통 전처리로 AIFS 판 입력을 만든다. 총 일사 열은 forecast_aifs가 붙인다."""
from .features import build as _build


def build(cutoff, inner_cutoff=None, jobs=4):
    return _build(cutoff, inner_cutoff, jobs, include_um_total=False)
