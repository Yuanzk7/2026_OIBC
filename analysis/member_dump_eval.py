"""저장 모델을 재생해 결합 직전 구성원별 집합 예측과 가중을 runs/<저장 태그>/에 저장한다.
개별 예측 빌드와 submission/<개별 모듈>/composition.csv가 먼저 필요하다.
실행: member_dump_eval.py <전처리> <개별 모듈> md_<개별 모듈> (make_final.py 3단계 입력)."""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CUT, VCUT = '2025-06-01', '2024-06-01'
PRE_NAME, IND_NAME, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
OUT = ROOT / 'analysis/runs' / TAG
t0 = time.time()
PRE = importlib.import_module(f'modules.preprocessing.{PRE_NAME}')
IND = importlib.import_module(f'modules.individual_prediction.{IND_NAME}')
SET = importlib.import_module('modules.set_prediction.strata_sum')
COMP = pd.read_csv(ROOT / 'submission' / IND_NAME / 'composition.csv')
GRP = COMP.set_index(COMP.site_id.astype(str)).group
GNAMES = sorted(GRP.unique())
STATE = {'mix': 0, 'hgb': [], 'done_sets': set(), 'nnfix': [], 'nnfix_saved': False}


class Done(Exception):
    pass


_mix0, _hgb_one0, _nnfix_one0 = IND._mix, IND._hgb_one, IND._nnfix_one


def nnfix_one(bi, bo, di, do, ctx):
    r = _nnfix_one0(bi, bo, di, do, ctx)                                   # (검증 구간 배율, 평가 기간 배율, 하루 계수 b, 모양 계수 c, 상관) — 배율은 시각별, 모든 발전소 같음
    try:
        STATE['nnfix'].append(dict(fi=np.asarray(r[0], dtype=np.float32), fo=np.asarray(r[1], dtype=np.float32), b=float(r[2]), cor=float(r[4])))
    except Exception as ex:
        print(f'[mdump] 신경망 보정 배율 저장 건너뜀 {ex!r}', flush=True)
    return r


def hgb_one(tr, ev, vcut):
    v, e, i = _hgb_one0(tr, ev, vcut)
    STATE['hgb'].append(dict(ncol=len(tr.attrs['strict_context']['base_numeric_columns']), fixed=IND.FIXED_TREES, mono=bool(IND.MONO_DECREASING or IND.MONO_INCREASING),
                             v=np.asarray(v, dtype=np.float32), e=np.asarray(e, dtype=np.float32)))
    return v, e, i


def mix(bundles, pack, laws, rows, hgb, level_w, shape_w):
    out = _mix0(bundles, pack, laws, rows, hgb, level_w, shape_w)          # 이 행 집합의 G·G2 조회 함수가 여기서 묶인다
    kind = 'ev' if rows.split.eq('test').all() else 'val'
    k = STATE['mix'] // 2 + 1
    STATE['mix'] += 1
    nns = {m: IND._attach_shared(bundles[m], pack, laws[m]) for m in IND.MEMBERS}
    ref = nns['P']
    grid = IND._hgb_grid(ref, rows, hgb)
    avail = IND._hgb_grid(ref, rows, np.ones(len(rows))) > 0
    cap = np.asarray(ref['cap_kw'], dtype=float)
    sid = np.asarray(ref['site_ids']).astype(str)
    codes = np.array([GNAMES.index(GRP[s]) for s in sid], dtype=np.int8)
    allt = np.arange(len(ref['ts']))
    vals = IND._member_values(nns, (bundles, laws, pack), grid, cap, codes, avail, allt)
    ts = pd.DatetimeIndex(ref['ts'])
    rec = dict(V=np.stack([vals[m] for m in IND.ORDER]).astype(np.float32), ts_ns=ts.as_unit('ns').asi8, order=np.array(IND.ORDER), codes=codes, cap=cap, site_ids=sid,
               level_w=json.dumps(level_w), shape_w=json.dumps(shape_w), mixed=np.asarray(out['group_query'](codes), dtype=np.float32))
    if kind == 'val':
        actual = IND._hgb_grid(ref, rows, rows.cf.to_numpy(dtype=float))
        rec['Y'] = np.stack([(np.where(avail & np.isfinite(actual), actual, 0.) * cap)[:, codes == g].sum(axis=1) for g in (0, 1)], axis=1)
        rec['has_y'] = np.stack([(avail & np.isfinite(actual))[:, codes == g].any(axis=1) for g in (0, 1)], axis=1)
        rec['price'] = (IND._joint_SMP.smp * IND._joint_SMP.k).reindex(ts).to_numpy(dtype=float)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'members_{kind}_E{k}.npz', **rec)
    print(f'[mdump] {kind} E{k}: V {rec["V"].shape} · 가중 총량 {level_w} · 모양 {shape_w} · {time.time() - t0:.0f}초', flush=True)
    if kind not in STATE['done_sets']:                                         # 지금까지 불린 HGB 묶음별 예측을 집합 합으로 (이 행 집합 길이와 맞는 것만)
        key = 'e' if kind == 'ev' else 'v'
        sets = [h for h in STATE['hgb'] if len(h[key]) == len(rows)]
        H = np.stack([np.stack([(np.where(avail, IND._hgb_grid(ref, rows, h[key].astype(float)), 0.) * cap)[:, codes == g].sum(axis=1) for g in (0, 1)], axis=1) for h in sets]).astype(np.float32)
        var = (rows.attrs.get('strict_context') or {}).get('gfs_variant_columns') or {}
        fbcols = [c for kk in IND.H_FALLBACK_KEYS if kk in var for c in var[kk] if c in rows.columns]
        fb = np.isfinite(rows[fbcols].to_numpy(dtype=float)).any(axis=1).astype(float) if fbcols else np.ones(len(rows))
        fbg = IND._hgb_grid(ref, rows, fb)
        um_share = np.stack([(np.where(avail, fbg, 0.) * cap)[:, codes == g].sum(axis=1) / np.maximum((avail * cap)[:, codes == g].sum(axis=1), 1e-9) for g in (0, 1)], axis=1)
        np.savez(OUT / f'hsets_{kind}.npz', H=H, ncol=np.array([h['ncol'] for h in sets]), fixed=np.array([h['fixed'] or 0 for h in sets]), mono=np.array([h['mono'] for h in sets]),
                 um_share=um_share.astype(np.float32), ts_ns=ts.as_unit('ns').asi8, h_sets=json.dumps([list(g) for g in IND.H_SETS]))
        print(f'[mdump] {kind} HGB 호출 {len(sets)}개 저장 (기본 H 묶음 {len(IND.H_SETS)}벌: {" · ".join("+".join(g) for g in IND.H_SETS)})', flush=True)
        STATE['done_sets'].add(kind)
    if STATE['nnfix'] and not STATE['nnfix_saved']:                              # 신경망 보정 배율 (묶음 s0·mean·bday × 구성원 여섯, 부른 순서)
        try:
            np.savez(OUT / 'nnfix.npz', fi=np.stack([h['fi'] for h in STATE['nnfix']]), fo=np.stack([h['fo'] for h in STATE['nnfix']]), b=np.array([h['b'] for h in STATE['nnfix']]),
                     cor=np.array([h['cor'] for h in STATE['nnfix']]), members=np.array(list(IND.MEMBERS)), lam=float(IND.NNFIX_LAMBDA))
            print(f'[mdump] 신경망 보정 배율 {len(STATE["nnfix"])}개 저장 (세기 λ {IND.NNFIX_LAMBDA})', flush=True)
        except Exception as ex:
            print(f'[mdump] 신경망 보정 배율 저장 실패 {ex!r}', flush=True)
        STATE['nnfix_saved'] = True
    if STATE['mix'] >= 8:
        raise Done()
    return out


IND._mix, IND._hgb_one, IND._nnfix_one = mix, hgb_one, nnfix_one
m = PRE.build(CUT)
tr = m[(m.split == 'train') & (m.ts < CUT)]
ev = m[m.split == 'test']
print(f'[mdump] 전처리 끝 · 학습 행 {len(tr):,} · 평가 행 {len(ev):,} · {time.time() - t0:.0f}초', flush=True)
try:
    IND.run(tr, ev, VCUT, SET.penalty)
    print('[mdump] 경고: 멈춤 없이 끝까지 돌았음', flush=True)
except Done:
    print(f'[mdump] 끝 (네 결합 저장) {time.time() - t0:.0f}초', flush=True)
