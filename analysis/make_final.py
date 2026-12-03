"""세 개별 예측·구성원 저장본·비교용 H 두 벌을 결합해 최종 제출 파일을 만든다.
먼저 make_submit.py로 각 예측을 만들고, member_dump_eval.py와 pm_h_eval.py로 결합에 쓸 자료를 준비한다.
예측에는 D−1 17:00 KST까지 알 수 있는 정보만 쓰며, 보정 계수는 학습 구간에서 고정한다.
실행: python -X utf8 analysis/make_final.py <UM 폴더> <영국 폴더> <AIFS 폴더> <출력 폴더>
폴더는 모두 submission/ 아래이며, 구성원 예측은 analysis/runs/md_<판 폴더>/에서 읽는다."""
import functools
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import um_feat as U  # noqa: E402

SUB = ROOT / 'submission'
CACHE = ROOT / 'modules/preprocessing/cache'
RUNS = ROOT / 'analysis/runs'
DATA = ROOT / 'OIBC_2026_DATA/handover 2/01_participant_dataset'
CUT, VCUT = '2025-06-01', '2024-06-01'       # 평가 시작, 내부 검증 시작 (전처리 캐시 이름)
EVAL = ('2025-06-01', '2026-05-31')         # 평가 기간 정산일
FAM_CACHE = {'UM 판': ROOT / 'modules/individual_prediction/cache/forecast_um/20250531',      # forecast_um.CACHE
             '영국 판': ROOT / 'modules/individual_prediction/cache/forecast_uk/20250531'}   # forecast_uk.CACHE
FAM = ['ens', 'ens600', 'pool', 'pool01', 'c3', 'bday']   # 2. 결합 계열 (날 총량은 여섯 계열 평균)
SHAPE_OLD, SHAPE_NEW = ['ens', 'ens600'], ['ens', 'ens600', 'pool', 'pool01']   # 2. 시간 모양 계열
HP_LV, HP_SH = 2 / 3, 0.5                   # 3. 날 총량 비·날 안 모양 비에 거는 몫
LO, HI = 0.95, 1.05                         # 4. 영국/UM 비 범위
W_MEAN = 0.5                                # 4. 평균 비중
H_BASE, H_NEW = 'base', 'ab2w'              # 5. 비교용 H 두 벌 (runs/pm_h_<이름>.npz)
H_WL, H_WS = 0.451, 0.376                   # 5. 결합에서 H 의 총량·모양 비중
A_IN, A_OUT = 0.3333333, 0.6666667          # 6. AIFS 몫 (목록 날, 나머지 날)
WIN, MINP = 30, 10                          # 6. 수준 맞춤 창 (날), 최소 날
SCALE = 1.01                                # 7. 배율
DAYS_CSV = RUNS / 'causal_uk_days_fixed5.csv'


def _settle_day(fc):
    return (pd.to_datetime(fc.ts, utc=True).dt.tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)).dt.strftime('%Y-%m-%d')


def _pair(fa, fb):
    """두 판을 (group, ts) 로 맞춘다. 행 순서는 fa 를 따른다."""
    m = fa.merge(fb, on=['group', 'ts'], suffixes=('', '_b'), how='left', validate='one_to_one')
    assert len(m) == len(fa) == len(fb) and m.forecast_kwh_b.notna().all(), '행이 맞지 않는다'
    return m


def _file_step(fn):
    """단계마다 CSV 쓰기·읽기를 거쳐 제출 파일의 부동소수점 끝자리까지 재현한다.
    마지막 단계는 다시 읽지 않으므로 원래 함수(__wrapped__)를 호출한다."""
    @functools.wraps(fn)
    def step(*args, **kwargs):
        return pd.read_csv(io.StringIO(fn(*args, **kwargs).to_csv(index=False)))
    return step


# ── 공용: 청천 상한 (2·3·7 단계) ───────────────────────────────────────────
# 청천 에너지는 태양 위치·학습 계수·제공 예보 기온으로 계산하며 평가 실적은 쓰지 않는다.

def clear_sky(comp):
    """집합·시각 청천 에너지 (kWh). 키 = (group, 'YYYY-mm-dd HH:MM:SS+zzzz')."""
    feat = pd.read_parquet(CACHE / f'strict_context_v2/features_{CUT}_inner_{VCUT}.parquet', columns=['ts', 'site_id', 'split', 'cap', 'cs_cf'])
    feat = feat[feat.split == 'test']
    feat['group'] = feat.site_id.astype(str).map(comp.set_index('site_id').group)
    assert feat.group.notna().all(), '배정에 없는 발전소'
    feat['cs_kwh'] = feat.cs_cf.astype(float).clip(lower=0) * feat.cap.astype(float)
    return feat.groupby(['group', pd.to_datetime(feat.ts).dt.strftime('%Y-%m-%d %H:%M:%S%z')]).cs_kwh.sum()


@_file_step
def cap(fc, cs, tag):
    key = pd.to_datetime(fc.ts).dt.strftime('%Y-%m-%d %H:%M:%S%z')
    limit = cs.reindex(list(zip(fc.group, key))).to_numpy()
    old = fc.forecast_kwh.to_numpy(float)
    new = np.where(np.isfinite(limit), np.minimum(old, limit), old)
    hit = new < old - 1e-9
    print(f'[상한] {tag}: 청천 짝 {np.isfinite(limit).sum()}/{len(fc)} 행, 자른 칸 {hit.sum()}, 줄어든 에너지 {(old - new).sum() / 1e3:.1f} MWh', flush=True)
    return fc.assign(forecast_kwh=new)


# ── 2. 시간 모양 네 계열 ──────────────────────────────────────────────────────
# 날 총량을 보존하면서 시간 모양을 네 계열로 바꾼다.
# 집합 열 순서는 캐시의 final.npz와 입력을 대조해 확인한다.

def _fam_combine(E, tot, day, shape):
    L = np.mean([tot[f] for f in FAM], 0)[day]
    S = np.mean([np.where(tot[f][day] > 0, E[f] / np.maximum(tot[f][day], 1e-9), 0.) for f in shape], 0)
    return L * S


@_file_step
def shape_fam(f, cdir, tag):
    z = np.load(cdir / 'families.npz', allow_pickle=True)
    te = pd.DatetimeIndex(pd.to_datetime(z['ts_e'], utc=True)).tz_convert('Asia/Seoul')
    day = np.asarray(z['day_e'], int)
    E = {k: np.asarray(z[f'e_{k}'], float) for k in FAM}
    tot = {k: np.stack([np.bincount(day, weights=E[k][:, g], minlength=day.max() + 1) for g in (0, 1)], 1) for k in FAM}
    cur, new = _fam_combine(E, tot, day, SHAPE_OLD), _fam_combine(E, tot, day, SHAPE_NEW)
    ratio = pd.DataFrame(np.where(cur > 1., new / np.maximum(cur, 1e-9), 1.), index=te)
    t = pd.to_datetime(f.ts, utc=True).dt.tz_convert('Asia/Seoul')
    groups = sorted(f.group.unique())
    assert len(groups) == 2 and len(f) == 2 * len(te), (groups, len(f))
    fin = pd.DataFrame(np.asarray(np.load(cdir / 'final.npz', allow_pickle=True)['e_ens'], float), index=te)
    piv = f.assign(t=pd.DatetimeIndex(t)).pivot(index='t', columns='group', values='forecast_kwh').reindex(te)
    assert piv.notna().all().all(), '입력 파일과 계열 저장의 시각이 맞지 않는다'
    err = {o: float(np.abs(piv[list(o)].to_numpy() - fin.to_numpy()).sum() / fin.to_numpy().sum()) for o in (tuple(groups), tuple(groups[::-1]))}
    order = min(err, key=err.get)
    assert err[order] < .2, f'families.npz 와 입력 파일이 같은 판이 아니다: {err}'
    out = f.forecast_kwh.to_numpy(float).copy()
    dkey = (t - pd.Timedelta(hours=1)).dt.strftime('%Y-%m-%d').to_numpy()
    for k, g in enumerate(order):
        sel = (f.group == g).to_numpy()
        r = ratio[k].reindex(pd.DatetimeIndex(t[sel])).to_numpy()
        assert np.isfinite(r).all(), '시각이 맞지 않는다'
        a = out[sel]
        b = a * r
        da, db = pd.Series(a).groupby(dkey[sel]).transform('sum').to_numpy(), pd.Series(b).groupby(dkey[sel]).transform('sum').to_numpy()
        out[sel] = np.where(db > 0, b * da / np.maximum(db, 1e-9), a)
    print(f'[2 모양 네 계열] {tag}: 집합 순서 {order}, 빌드 최종 예측과 차 {err[order] * 100:.3f} %', flush=True)
    return f.assign(forecast_kwh=np.maximum(out, 0.))


# ── 3. H 구성원 바꾸기 ────────────────────────────────────────────────────────
# E2·E4의 H를 E1·E3의 기본 H로 바꾼 결합과 원래 결합의 비를 사용한다.
# 총량 몫 2/3 = (1+1+2)/6, 모양 몫 1/2 = (1+1)/4는 이 H가 계열 결합에서 차지하는 몫이다.

HOUR_NS = 3_600_000_000_000


def _hp_ratio(tag):
    """구성원 저장본 → (UTC ns 시각, 시각×집합별 비, 요약 문자열). 집합 열은 G1·G2 순서다."""
    E = []
    for k in range(1, 5):
        z = np.load(RUNS / tag / f'members_ev_E{k}.npz', allow_pickle=True)
        e = dict(V=z['V'].astype(float), ts=z['ts_ns'], order=[str(x) for x in z['order']], lw=json.loads(str(z['level_w'])), sw=json.loads(str(z['shape_w'])))
        e['day'] = pd.factorize((e['ts'] + 8 * HOUR_NS) // (24 * HOUR_NS))[0]
        E.append(e)

    def mix(e, V):
        lv = sum(e['lw'].get(m, 0.) * V[i] for i, m in enumerate(e['order']))
        sh = sum(e['sw'].get(m, 0.) * V[i] for i, m in enumerate(e['order']))
        nd = e['day'].max() + 1
        dl = np.stack([np.bincount(e['day'], lv[:, g], nd) for g in (0, 1)], 1)
        ds = np.stack([np.bincount(e['day'], sh[:, g], nd) for g in (0, 1)], 1)
        return sh * np.where(ds > 1e-6, dl / np.maximum(ds, 1e-9), 1.)[e['day']]

    base, new = [], []
    for ei, e in enumerate(E):
        base.append(mix(e, e['V']))
        V = e['V']
        if ei in (1, 3):                                         # E2 ← E1 의 H, E4 ← E3 의 H
            p = E[ei - 1]
            V = V.copy()
            V[e['order'].index('H')] = p['V'][p['order'].index('H')]
        new.append(mix(e, V))
    b, a = np.mean(base, 0), np.mean(new, 0)
    full = np.where(b > 1e-6, np.clip(a / np.maximum(b, 1e-9), .5, 2.), 1.)
    day, nd = E[0]['day'], E[0]['day'].max() + 1
    db = np.stack([np.bincount(day, b[:, g], nd) for g in (0, 1)], 1)
    da = np.stack([np.bincount(day, a[:, g], nd) for g in (0, 1)], 1)
    rd = np.where(db > 1e-6, da / np.maximum(db, 1e-9), 1.)[day]
    ratio = rd ** HP_LV * (full / rd) ** HP_SH
    note = f'비 평균 {ratio[b > 1e-6].mean():.4f} · 합 변화 {((b * ratio).sum() / b.sum() - 1) * 100:+.3f} % (몫을 다 걸면 {(a.sum() / b.sum() - 1) * 100:+.3f} %)'
    return E[0]['ts'], ratio, note


@_file_step
def hplain(fc, tag, label):
    ts_ns, ratio, note = _hp_ratio(tag)
    t = pd.to_datetime(fc.ts, utc=True).dt.tz_localize(None).to_numpy().astype('datetime64[ns]').astype('int64')
    pos = pd.Index(np.asarray(ts_ns, 'int64')).get_indexer(t)
    gi = fc.group.map({'G1': 0, 'G2': 1}).to_numpy()
    m = np.where(pos >= 0, np.asarray(ratio, float)[np.clip(pos, 0, None), gi], 1.)
    out = fc.forecast_kwh.to_numpy(float) * m
    print(f'[3 H 구성원] {label} ({tag}): {note} · 비 있는 행 {int((pos >= 0).sum())}/{len(fc)} · 합 {fc.forecast_kwh.sum() / 1e6:.3f} → {out.sum() / 1e6:.3f} GWh', flush=True)
    return fc.assign(forecast_kwh=out)


# ── 4. 두 판 결합 ─────────────────────────────────────────────────────────────
# 날 목록 판정은 D−30~D−1의 예보만 비교하며 대상일은 포함하지 않는다.
# 선택일은 영국 총량과 두 판 평균 모양을, 나머지는 두 판 평균을 쓴다.

def kday(ds, which):
    """정산일 ds 의 직달 하루 맑음 (오전·오후 3시간 창 4개를 대기 상단 일사로 가중 평균). which = 'uk' 또는 'um'. 파일이 없으면 None."""
    tw = U._tw(ds)
    if which == 'uk':
        k = U._uk_k4(ds, 6)
        return None if k is None else float(np.nansum(np.nanmean(k[0], 1) * tw) / tw.sum())
    u = U._um_tile_k(ds)
    return None if u is None else float(np.nansum(np.nanmean(u, 1) * tw) / tw.sum())


def uk_days():
    start, end = EVAL
    days = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=30), end)
    K = pd.Series({d: kday(str(d.date()), 'uk') for d in days}, dtype=float).reindex(days)
    M = pd.Series({d: kday(str(d.date()), 'um') for d in days}, dtype=float).reindex(days)
    assert K.loc[start:end].notna().any(), '영국 기상청 캐시 (ukmo_g10_v1) 가 없다 — ukmo_fetch.py 를 먼저 돌린다'
    both = K.notna() & M.notna(); Ks, Ms = K.where(both), M.where(both)
    r30 = Ks.shift(1).rolling(30, min_periods=10).mean() / Ms.shift(1).rolling(30, min_periods=10).mean()
    um_recent = M.shift(1).rolling(3, min_periods=1).count() > 0
    ev = pd.DataFrame({'r30': r30, 'um_recent': um_recent}).loc[start:end]
    ev['reason'] = np.where(~ev.um_recent, 'um_absent', np.where(ev.r30.isna(), 'no_pair', np.where((ev.r30 >= LO) & (ev.r30 <= HI), 'in_range', 'out_of_range')))
    sel = ev[ev.reason.isin(['um_absent', 'in_range'])].copy(); sel['day'] = sel.index.strftime('%Y-%m-%d')
    sel[['day', 'r30', 'reason']].to_csv(DAYS_CSV, index=False)
    print(f'[4 날 목록] 영국 파일 {int(K.loc[start:end].notna().sum())}날 · 영국 총량 날 {len(sel)} ({sel.reason.value_counts().to_dict()}) → {DAYS_CSV.name}', flush=True)
    return set(sel.day)


@_file_step
def mean(fa, fb, w=W_MEAN):
    m = _pair(fa, fb)
    m['forecast_kwh'] = (1 - w) * m.forecast_kwh + w * m.forecast_kwh_b
    return m[fa.columns]


@_file_step
def level_shape(level, shape):
    m = _pair(level, shape)
    g = m.groupby(['group', _settle_day(m)])
    total = g.forecast_kwh.transform('sum'); s = g.forecast_kwh_b.transform('sum')
    m['forecast_kwh'] = np.where(s > 0, m.forecast_kwh_b / s.where(s > 0, 1) * total, m.forecast_kwh)
    m['forecast_kwh'] = m.forecast_kwh.clip(lower=0)
    return m[level.columns]


@_file_step
def splice(base, other, days):
    m = _pair(base, other)
    use = _settle_day(m).isin(days)
    m.loc[use, 'forecast_kwh'] = m.loc[use, 'forecast_kwh_b']
    print(f'[4 결합] 평균 (w {W_MEAN}) · 목록 날 {int(use.sum() // 48)} 은 영국 총량·평균 모양', flush=True)
    return m[base.columns]


# ── 5. H 가중 변화 ────────────────────────────────────────────────────────────
# H 가중 변경의 총량·모양 비를 결합의 H 비중만큼 반영한다.
# H_WL·H_WS는 hshare_from_selection.py로 재계산한다.
# 모양 보정 뒤에는 총량 보정 결과의 날 합으로 다시 맞춘다.

@_file_step
def hswap(f, comp):
    comp = comp.assign(site_id=comp.site_id.astype(str))
    sites = pd.read_csv(DATA / 'sites.csv')
    capk = pd.Series(sites.capacity_kw.to_numpy(float), index=sites.site_id.astype(str)).reindex(comp.site_id)
    assert capk.notna().all(), '용량 없는 발전소'
    groups = sorted(f.group.unique())
    G = np.stack([(comp.group == g).to_numpy(float) for g in groups], 1)
    t = pd.to_datetime(f.ts, utc=True).dt.tz_convert('Asia/Seoul').dt.tz_localize(None)
    tk = pd.DatetimeIndex(sorted(t.unique()))
    F = f.assign(t=t.to_numpy()).pivot(index='t', columns='group', values='forecast_kwh').reindex(index=tk, columns=groups).to_numpy(float)
    day = (tk - pd.Timedelta(hours=1)).normalize().values

    def load(name):
        z = np.load(RUNS / f'pm_h_{name}.npz', allow_pickle=True)
        W = pd.DataFrame(z['cf'], index=pd.DatetimeIndex(z['tk']), columns=pd.Index(z['site_ids']).astype(str))
        assert set(comp.site_id) <= set(W.columns), f'{name}: 발전소가 모자란다'
        hit = int(W.index.isin(tk).sum())
        assert hit == len(W), f'{name}: 파일에 없는 시각 {len(W) - hit}'
        W = W.reindex(index=tk, columns=comp.site_id)
        return (np.maximum(np.nan_to_num(W.to_numpy(float)), 0.) * capk.to_numpy()[None, :]) @ G, hit

    def dsum(X):
        return pd.DataFrame(X).groupby(day).transform('sum').to_numpy()

    Hb, nb = load(H_BASE)
    Hn, nn = load(H_NEW)
    assert nn == nb, '기준과 변형의 시각 수가 다르다'
    Hc = np.maximum(Hb + (Hn - Hb), 0.)
    Db, Dc = dsum(Hb), dsum(Hc)
    rl = np.where(Db > 0, Dc / np.maximum(Db, 1e-9), 1.)
    sb, sc = np.where(Db > 0, Hb / np.maximum(Db, 1e-9), 0.), np.where(Dc > 0, Hc / np.maximum(Dc, 1e-9), 0.)
    rs = np.clip(np.where(sb > 1e-6, sc / np.maximum(sb, 1e-9), 1.), 0., 3.)
    F1 = F * (1 + H_WL * (rl - 1))
    F2 = F1 * (1 + H_WS * (rs - 1))
    d2 = dsum(F2)
    out = np.maximum(np.where(d2 > 0, F2 * dsum(F1) / np.maximum(d2, 1e-9), F1), 0.)
    O = pd.DataFrame(out, index=tk, columns=groups).stack()
    O.index.names = ['t', 'group']
    res = f[['group', 'ts']].copy()
    res['forecast_kwh'] = O.reindex(pd.MultiIndex.from_arrays([t.to_numpy(), f.group.to_numpy()])).to_numpy()
    assert res.forecast_kwh.notna().all()
    print(f'[5 H 가중 변화] {H_BASE} → {H_NEW}: 비교용 H 총량 비 {Hc.sum() / Hb.sum():.4f} · 합 {F.sum() / 1e6:.3f} → {out.sum() / 1e6:.3f} GWh', flush=True)
    return res


# ── 6. AIFS 총량 섞기 ─────────────────────────────────────────────────────────
# AIFS는 6시간 예보이므로 날 총량에만 섞고 바탕 예측의 시간 모양은 유지한다.
# 수준 배율은 대상일을 제외한 직전 WIN일의 예측 합으로 구한다.

@_file_step
def aifs_blend(base, aifs, days):
    m = _pair(base, aifs)
    day = _settle_day(m)
    out = m.forecast_kwh.to_numpy(float).copy()
    for g in sorted(m.group.unique()):
        sel = (m.group == g).to_numpy()
        d = m[sel].assign(day=day[sel]).groupby('day')[['forecast_kwh', 'forecast_kwh_b']].sum().sort_index()
        A, B = d.forecast_kwh, d.forecast_kwh_b
        k = (A.shift(1).rolling(WIN, min_periods=MINP).sum() / B.shift(1).rolling(WIN, min_periods=MINP).sum())
        k = k.where(np.isfinite(k) & (k > .5) & (k < 2.), 1.).fillna(1.)
        a = pd.Series(np.where(d.index.isin(days), A_IN, A_OUT), index=d.index)
        r = (((1 - a) * A + a * k * B) / A.where(A > 0)).fillna(1.)
        out[sel] = out[sel] * r.reindex(day[sel]).to_numpy()
        print(f'[6 AIFS 섞기] {g}: 수준 배율 k 평균 {k.mean():.4f} (k = 1 인 날 {int((k == 1.).sum())}) · 날 총량 비 중앙 {r.median():.4f}', flush=True)
    return base.assign(forecast_kwh=out)


# ── 7. 배율 (그 뒤 청천 상한) ─────────────────────────────────────────────────

@_file_step
def scale(fc, s=SCALE):
    print(f'[7 배율] × {s}', flush=True)
    return fc.assign(forecast_kwh=fc.forecast_kwh * s)


# ── 실행: 2 → 7 ───────────────────────────────────────────────────────────────

def main(um_name, uk_name, aifs_name, out_name):
    names = (um_name, uk_name, aifs_name)
    um, uk, ai = (pd.read_csv(SUB / n / 'forecast.csv') for n in names)
    comp, *others = (pd.read_csv(SUB / n / 'composition.csv') for n in names)
    key = comp.sort_values('site_id').reset_index(drop=True)
    assert all(key.equals(c.sort_values('site_id').reset_index(drop=True)) for c in others), '세 판의 구성 (composition) 이 다르다'
    cs = clear_sky(comp)
    ai = cap(ai, cs, 'AIFS 판')                                                         # 2
    um = cap(shape_fam(um, FAM_CACHE['UM 판'], 'UM 판'), cs, 'UM 판')
    uk = cap(shape_fam(uk, FAM_CACHE['영국 판'], '영국 판'), cs, '영국 판')
    ai = cap(hplain(ai, f'md_{aifs_name}', 'AIFS 판'), cs, 'AIFS 판 (3)')               # 3
    um = cap(hplain(um, f'md_{um_name}', 'UM 판'), cs, 'UM 판 (3)')
    uk = cap(hplain(uk, f'md_{uk_name}', '영국 판'), cs, '영국 판 (3)')
    days = uk_days()                                                                    # 4
    avg = mean(um, uk)
    fc = splice(avg, level_shape(uk, avg), days)
    fc = hswap(fc, comp)                                                                # 5
    fc = aifs_blend(fc, ai, days)                                                       # 6
    fc = cap.__wrapped__(scale(fc), cs, '최종 (7)')                                     # 7: 마지막 결과는 CSV로 다시 읽지 않고 저장한다
    out = SUB / out_name; out.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out / 'composition.csv', index=False); fc.to_csv(out / 'forecast.csv', index=False)
    # 제출 형식 검사 (공지 1항)
    c2, f2 = pd.read_csv(out / 'composition.csv'), pd.read_csv(out / 'forecast.csv')
    sites = pd.read_csv(DATA / 'sites.csv')
    capg = sites.set_index('site_id').capacity_kw.groupby(c2.set_index('site_id').group).sum()
    checks = dict(composition_rows=len(c2), composition_sites_ok=set(c2.site_id) == set(sites.site_id), groups=sorted(c2.group.unique()),
                  group_capacity_kw=capg.round(1).to_dict(), forecast_rows=len(f2), columns=list(f2.columns), per_group=f2.groupby('group').size().to_dict(),
                  nonneg_finite=bool(np.isfinite(f2.forecast_kwh).all() and (f2.forecast_kwh >= 0).all()), tz_in_ts=bool(f2.ts.astype(str).str.contains(r'\+09:00').all()))
    print(f'[검사] {checks}', flush=True)
    print(f'[완료] {out} · forecast.csv sha256 {hashlib.sha256((out / "forecast.csv").read_bytes()).hexdigest()}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:5])
