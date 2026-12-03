"""발전소별 입력을 집합·시각으로 용량 가중 집계해 집합 HGB 구성원 G·G2를 학습·조회한다.
학습에는 고정 난수 분할을 쓰며, 조회 결과는 집합 예측에만 사용한다."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PARAMS = dict(loss='absolute_error', max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=3.0, random_state=0)
N_SPLITS = 6          # 학습용 난수 균등 2분할 수 (용량 비슷하게)
SPATIAL = True        # 집합 단위 공간 특징 (발전소 간 운량 퍼짐·흐린 비율·A/B 엇갈림·고정 4분면 평균)
KEY_COLS = ('r17_wa_cloud', 'r17_wb_cloud', 'r17_wb_uv_idx', 'r10_wa_cloud', 'r10_wb_cloud', 'r17_wa_humidity', 'r17_wb_rel_hum')


class Frame:
    """행 (발전소·시각) 단위 특징과 집계에 필요한 보조 배열."""

    def __init__(self, rows, x, inner, sites_meta):
        rows = rows.reset_index(drop=True)
        self.cols = list(x.columns)
        self.F = np.ascontiguousarray(x.to_numpy(dtype=np.float32))
        self.fin = np.isfinite(self.F)
        self.site = rows.site_id.astype(str).to_numpy()
        self.cap = rows.cap.to_numpy(dtype=float)
        self.cs = rows['inner_cs_cf' if inner else 'cs_cf'].to_numpy(dtype=float)
        self.cf = rows.cf.to_numpy(dtype=float) if 'cf' in rows else np.full(len(rows), np.nan)
        ts = pd.DatetimeIndex(rows.ts).tz_convert('UTC')
        self.ts_ns = ts.as_unit('ns').asi8
        self.hour = ts.tz_convert('Asia/Seoul').hour.to_numpy(dtype=float)
        self.month = ts.tz_convert('Asia/Seoul').month.to_numpy(dtype=float)
        self.key_idx = [self.cols.index(c) for c in KEY_COLS if c in self.cols]
        lat = sites_meta.lat.reindex(self.site).to_numpy(dtype=float); lon = sites_meta.lon.reindex(self.site).to_numpy(dtype=float)
        self.quad = (lat >= np.nanmedian(sites_meta.lat)).astype(int) * 2 + (lon >= np.nanmedian(sites_meta.lon)).astype(int)

    def feature_names(self):
        names = list(self.cols)
        if SPATIAL:
            kc = [self.cols[i] for i in self.key_idx]
            names += [f'sp_sd_{c}' for c in kc] + [f'sp_frac80_{c}' for c in ('r17_wa_cloud', 'r17_wb_cloud') if c in self.cols]
            if 'r17_wa_cloud' in self.cols and 'r17_wb_cloud' in self.cols:
                names.append('sp_ab_gap')
            names += [f'sp_q{q}_{c}' for q in range(4) for c in kc]
        return names + ['csE', 'capS', 'cnt', 'hour', 'month', 'group']

    def aggregate(self, group_of_row, use):
        """use: 행 선택 (bool). group_of_row: 행마다 집합 번호 (0/1, 쓰지 않으면 −1). → 표 dict (시각·집합 단위)."""
        use = use & (group_of_row >= 0)
        ts, g = self.ts_ns[use], group_of_row[use]
        key = pd.MultiIndex.from_arrays([ts, g]); code, uniq = pd.factorize(key, sort=True); n = len(uniq)
        w = self.cap[use]; F = self.F[use]; fin = self.fin[use]
        num = np.zeros((n, F.shape[1])); den = np.zeros((n, F.shape[1]))
        np.add.at(num, code, np.where(fin, F, 0) * w[:, None]); np.add.at(den, code, fin * w[:, None])
        feat = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        parts = [feat]
        if SPATIAL and self.key_idx:
            ci = self.key_idx
            sq = np.zeros((n, len(ci))); np.add.at(sq, code, np.where(fin[:, ci], F[:, ci], 0) ** 2 * w[:, None])
            sd = np.sqrt(np.maximum(sq / np.maximum(den[:, ci], 1e-9) - feat[:, ci] ** 2, 0)); parts.append(sd)
            for c in ('r17_wa_cloud', 'r17_wb_cloud'):
                if c in self.cols:
                    v = F[:, self.cols.index(c)]; okv = np.isfinite(v)
                    frac = np.bincount(code, np.where(okv & (v >= 80), w, 0), n) / np.maximum(np.bincount(code, np.where(okv, w, 0), n), 1e-9)
                    parts.append(frac[:, None])
            if 'r17_wa_cloud' in self.cols and 'r17_wb_cloud' in self.cols:
                d = np.abs(F[:, self.cols.index('r17_wa_cloud')] - F[:, self.cols.index('r17_wb_cloud')]); okd = np.isfinite(d)
                parts.append((np.bincount(code, np.where(okd, d * w, 0), n) / np.maximum(np.bincount(code, np.where(okd, w, 0), n), 1e-9))[:, None])
            quad = self.quad[use]
            for q in range(4):
                sel = quad == q; nq = np.zeros((n, len(ci))); dq = np.zeros((n, len(ci)))
                np.add.at(nq, code[sel], np.where(fin[sel][:, ci], F[sel][:, ci], 0) * w[sel][:, None]); np.add.at(dq, code[sel], fin[sel][:, ci] * w[sel][:, None])
                parts.append(np.where(dq > 0, nq / np.maximum(dq, 1e-9), np.nan))
        csE = np.bincount(code, self.cs[use] * w, n); capS = np.bincount(code, w, n); cnt = np.bincount(code, minlength=n).astype(float)
        E = np.bincount(code, np.where(np.isfinite(self.cf[use]), self.cf[use], 0) * w, n)
        hour = np.bincount(code, self.hour[use], n) / np.maximum(cnt, 1); month = np.bincount(code, self.month[use], n) / np.maximum(cnt, 1)
        X = np.hstack(parts + [np.column_stack([csE, capS, cnt, hour, month, uniq.get_level_values(1).to_numpy(dtype=float)])])
        return dict(X=X, csE=csE, E=E, ts=uniq.get_level_values(0).to_numpy(), g=uniq.get_level_values(1).to_numpy(), code=code)


def random_splits(site_ids, cap, n_splits, seed=0):
    """용량이 비슷한 난수 2분할 n_splits 벌 (발전소 → 0/1)."""
    rng = np.random.default_rng(seed); out = []
    order = np.argsort(-np.asarray(cap))
    for _ in range(n_splits):
        g = np.zeros(len(site_ids), dtype=int); tot = [0., 0.]
        for i in rng.permutation(order):
            k = int(tot[1] < tot[0]) if rng.random() < 0.8 else int(rng.random() < 0.5)
            g[i] = k; tot[k] += cap[i]
        out.append(dict(zip(site_ids, g)))
    return out


def fit(frame, price_k, site_ids, cap, extra_groupings=(), params=None):
    """학습: 난수 분할 + 추가 배정들로 집합 표를 쌓아 HGB 를 맞춘다. price_k: 행 시각 → SMP×k (시각 ns → 값)."""
    tables = []
    for grouping in list(random_splits(site_ids, cap, N_SPLITS)) + list(extra_groupings):
        gr = np.array([grouping.get(s, -1) for s in frame.site])
        tables.append(frame.aggregate(gr, np.isfinite(frame.cf)))
    X = np.vstack([t['X'] for t in tables]); csE = np.concatenate([t['csE'] for t in tables]); E = np.concatenate([t['E'] for t in tables])
    ts = np.concatenate([t['ts'] for t in tables])
    y = np.where(csE > 1, E / np.maximum(csE, 1e-9), np.nan)
    pr = price_k(ts)
    ok = np.isfinite(y) & (csE > 1) & np.isfinite(pr)
    w = pr[ok] * csE[ok]; w = w / w.mean()
    model = HistGradientBoostingRegressor(**dict(PARAMS, **(params or {})))
    model.fit(X[ok], np.clip(y[ok], 0, 1.5), sample_weight=w)
    return dict(model=model, n_rows=int(ok.sum()), n_feat=int(X.shape[1]), names=frame.feature_names())


def query(fitted, frame, codes_of_site, row_site_index, mask_rows, selected_ts_ns):
    """조회: codes_of_site (발전소 → 0/1), mask_rows (행 bool), selected_ts_ns (뽑은 시각 ns, 정렬 무관) → (len(selected), 2) 집합 에너지."""
    gr = codes_of_site[row_site_index]
    T = frame.aggregate(gr, mask_rows)
    out = np.zeros((len(selected_ts_ns), 2))
    if len(T['X']) == 0:                   # 마스크가 아무 행도 고르지 않음 (예: 사후 보정의 부분 집합 조회) → 집합 에너지 0 (H 의 빈 합과 같음)
        return out
    pred = np.clip(fitted['model'].predict(T['X']), 0, 1.5) * T['csE']
    pos = pd.Series(np.arange(len(selected_ts_ns)), index=selected_ts_ns)
    p = pos.reindex(T['ts']).to_numpy()
    okp = np.isfinite(p)
    out[p[okp].astype(int), T['g'][okp].astype(int)] = pred[okp]
    return out


def digest(frame, params=None):
    return hashlib.sha256(json.dumps([frame.cols, dict(PARAMS, **(params or {})), N_SPLITS, SPATIAL, 'gmember-v1']).encode()).hexdigest()[:12]
