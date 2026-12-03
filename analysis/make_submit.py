"""전처리·개별 예측·집합 모듈을 실행해 submission/<개별 모듈>/에 제출 파일을 쓰고 형식을 검사한다.
같은 이름의 출력은 덮어쓴다. 실행: make_submit.py <전처리> <개별> <집합>"""
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STAGES = ['preprocessing', 'individual_prediction', 'set_prediction']
CUT, VCUT = '2025-06-01', '2024-06-01'


def main(names):
    t0 = time.time()
    PRE, IND, SET = (importlib.import_module(f'modules.{s}.{n}') for s, n in zip(STAGES, names))
    m = PRE.build(CUT)
    tr = m[(m.split == 'train') & (m.ts < CUT)]
    ev = m[m.split == 'test']
    del m          # 원본 표를 해제해 메모리 사용을 줄인다
    import gc
    gc.collect()
    val_pred, ev_pred = IND.run(tr, ev, VCUT, SET.penalty)
    groups = SET.compose(tr[tr.ts >= VCUT], val_pred)
    out = ROOT / 'submission' / names[1]
    fc = SET.write(groups, ev, ev_pred, out)
    comp = pd.read_csv(out / 'composition.csv'); f = pd.read_csv(out / 'forecast.csv')
    sites = pd.read_csv(ROOT / 'OIBC_2026_DATA/handover 2/01_participant_dataset/sites.csv')
    cap = sites.set_index('site_id').capacity_kw.groupby(comp.set_index('site_id').group).sum()
    checks = dict(composition_rows=len(comp), composition_sites_ok=set(comp.site_id) == set(sites.site_id), groups=sorted(comp.group.unique()),
                  group_capacity_kw=cap.round(1).to_dict(), forecast_rows=len(f), columns=list(f.columns),
                  per_group=f.groupby('group').size().to_dict(), nonneg_finite=bool(np.isfinite(f.forecast_kwh).all() and (f.forecast_kwh >= 0).all()),
                  tz_in_ts=bool(f.ts.astype(str).str.contains(r'\+09:00').all()), annual_mwh=f.groupby('group').forecast_kwh.sum().div(1e3).round(1).to_dict())
    print(f'[submit] {" + ".join(names)} → {out} ({time.time() - t0:.0f}초)', flush=True)
    print(f'[submit] 검사 {checks}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:4])
