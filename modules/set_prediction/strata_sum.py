"""발전소를 지역·용량으로 층화하고 근접 쌍을 분리해 G1·G2를 구성한 뒤 집합 예측·정산·저장을 수행한다.
배정에는 제공 좌표·용량과 기준 시각까지의 발전량만 쓴다. 각 집합 용량은 20MW 이상으로 맞춘다."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "OIBC_2026_DATA" / "handover 2" / "01_participant_dataset"
CAP_MIN = 20_000.
SCENARIO_COUNT = 129
SCENARIO_SEED = 20261009
TIME_CHUNK = 48
REGIONS = 5
PAIR_R, PAIR_N = .995, 300
DAY_HOURS = (9, 16)


def _times(values):
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_convert("Asia/Seoul")


def _smp(path):
    frame = pd.read_csv(path)
    frame["ts_str"] = frame.ts
    frame["ts"] = _times(frame.ts)
    if "k" not in frame:
        frame["k"] = np.where(frame.ts.dt.hour.between(11, 15), 3., 1.)
    return frame.set_index("ts")


def _axis(path):
    """시각 축만 읽는다 (평가 기간 smp.csv 의 값 열은 읽지 않는다)."""
    frame = pd.read_csv(path, usecols=["ts"])
    frame["ts_str"] = frame.ts
    frame["ts"] = _times(frame.ts)
    return frame.set_index("ts")


SMP_TEST = _axis(DATA / "smp.csv")          # 평가 기간: 제출 파일의 시각 축만
SMP = _smp(DATA / "train" / "smp.csv")      # 정산 가격은 학습 기간 값만
SITES = pd.read_csv(DATA / "sites.csv").set_index("site_id").sort_index()


def _regions():
    from sklearn.cluster import KMeans
    xy = np.column_stack([SITES.lat.to_numpy(dtype=float), SITES.lon.to_numpy(dtype=float) * np.cos(np.deg2rad(36.))])
    model = KMeans(n_clusters=REGIONS, n_init=20, random_state=0).fit(xy, sample_weight=SITES.capacity_kw.to_numpy(dtype=float))
    return pd.Series(model.labels_, index=SITES.index)


def _pairs(cut):
    """기준 시각까지 낮 시간별 이용률 상관이 높은 발전소 쌍 (상관 내림차순)."""
    gen = pd.read_parquet(DATA / "train" / "generation.parquet", columns=["site_id", "ts", "energy"])
    gen = gen[gen.ts.dt.hour.between(*DAY_HOURS)]
    if cut is not None:
        gen = gen[gen.ts <= cut]
    gen = gen.assign(cf=gen.energy.clip(lower=0) / SITES.capacity_kw.reindex(gen.site_id).to_numpy())
    table = gen.pivot_table(index="ts", columns="site_id", values="cf").reindex(columns=SITES.index)
    seen = table.notna().to_numpy(dtype=float)
    value = np.where(seen > 0, table.to_numpy(), 0.)
    count = seen.T @ seen
    total, square = value.T @ seen, (value ** 2).T @ seen
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_i, mean_j = total / count, total.T / count
        corr = ((value.T @ value) / count - mean_i * mean_j) / np.sqrt((square / count - mean_i ** 2) * (square.T / count - mean_j ** 2))
    upper = np.triu_indices(len(SITES), 1)
    pairs = pd.DataFrame({"i": SITES.index[upper[0]], "j": SITES.index[upper[1]], "r": corr[upper], "n": count[upper]})
    pairs = pairs[(pairs.n >= PAIR_N) & (pairs.r >= PAIR_R)]
    return pairs.sort_values("r", ascending=False, kind="stable").reset_index(drop=True)


@lru_cache(maxsize=4)
def _assign(cut):
    cap = SITES.capacity_kw
    region = _regions()
    side = {}
    for _, members in SITES.assign(region=region).groupby("region"):
        order = members.reset_index().sort_values(["capacity_kw", "site_id"], ascending=[False, True], kind="stable").site_id
        for rank, site in enumerate(order):
            side[site] = rank % 2
    side = pd.Series(side).reindex(SITES.index).astype(int)
    pairs = _pairs(cut)
    partners = {}
    for i, j in zip(pairs.i, pairs.j):
        partners.setdefault(i, set()).add(j)
        partners.setdefault(j, set()).add(i)
    locked = set()
    for i, j in zip(pairs.i, pairs.j):
        if side[i] != side[j]:
            locked |= {i, j}
            continue
        best = None
        for moved in (m for m in (j, i) if m not in locked):
            pool = SITES.index[(region == region[moved]) & (side != side[moved]) & ~SITES.index.isin(list(locked | {i, j}))]
            options = [k for k in pool if not any(side[q] == side[moved] for q in partners.get(k, ()) if q != moved)]
            if not options:
                continue
            k = min(options, key=lambda q: (abs(cap[q] - cap[moved]), q))
            gap = abs(cap[k] - cap[moved])
            if best is None or gap < best[2]:
                best = (moved, k, gap)
        if best is None:
            continue
        moved, k, _ = best
        side[moved], side[k] = side[k], side[moved]
        locked |= {i, j}
    sign = np.where(side.to_numpy() == 0, 1, -1)
    capacity = cap.to_numpy(dtype=float)
    for _ in range(len(sign)):
        first = capacity[sign == 1].sum()
        second = capacity.sum() - first
        if min(first, second) >= CAP_MIN - 1e-8:
            break
        small = 1 if first < second else -1
        donors = np.flatnonzero((sign != small) & (capacity <= max(first, second) - CAP_MIN + 1e-8))
        moved = donors[np.argmin(np.abs(capacity[donors] - abs(first - second) / 2))]
        sign[moved] *= -1
    return pd.Series(np.where(sign == 1, "G1", "G2"), index=SITES.index, name="group")


def compose(val, val_pred):
    """검증 행의 마지막 시각까지 자료로 층화 축소판 배정을 만들고 두 집합의 용량을 각각 20MW 이상으로 맞춘다."""
    cut = None if val is None or len(val) == 0 else _times(val.ts).max()
    return _assign(cut).copy()


def _codes(groups, site_ids):
    if isinstance(groups, pd.Series):
        values = groups.reindex(np.asarray(site_ids).astype(str)).to_numpy()
    elif isinstance(groups, dict):
        values = np.asarray([groups[str(site)] for site in site_ids])
    else:
        values = np.asarray(groups)
    return np.where(values == "G1", 0, np.where(values == "G2", 1, values)).astype(np.int8)


def predict_groups(bundle, groups, site_mask=None, time_indices=None,
                   count=SCENARIO_COUNT, seed=SCENARIO_SEED):
    """집합 질의를 우선 사용하여 관측 발전소와 같은 범위의 혼합 예측을 반환한다."""
    point = np.asarray(bundle["point_cf"])
    cap = np.asarray(bundle["cap_kw"], dtype=float)
    codes = _codes(groups, bundle["site_ids"])
    indices = np.arange(len(point)) if time_indices is None else np.asarray(time_indices, dtype=int)
    mask = np.ones((len(indices), len(cap)), dtype=bool) if site_mask is None else np.asarray(site_mask, dtype=bool)
    if mask.shape != (len(indices), len(cap)):
        raise ValueError("Subset membership must match requested time/site axes")
    frozen = bundle.get("group_prediction_kwh")
    if frozen is not None:
        saved_codes = _codes(bundle["group_codes"], bundle["site_ids"])
        saved_mask = bundle.get("group_prediction_mask", bundle.get("score_mask"))
        same_mask = mask.all() if saved_mask is None else np.array_equal(np.asarray(saved_mask)[indices], mask)
        if np.array_equal(codes, saved_codes) and same_mask:
            return np.asarray(frozen, dtype=float)[indices]
        if not callable(bundle.get("group_query")) and not callable(bundle.get("generate_scenarios")):
            raise ValueError("Frozen predictions cannot score a different subset or partition")
    query, factory = bundle.get("group_query"), bundle.get("generate_scenarios")
    result = np.zeros((len(indices), 2), dtype=float)
    for start in range(0, len(indices), TIME_CHUNK):
        stop = min(start+TIME_CHUNK, len(indices))
        chosen, members = indices[start:stop], mask[start:stop]
        if callable(query):
            values = np.array(query(codes, site_mask=members, time_indices=chosen), dtype=float, copy=True)
        elif callable(factory):
            draws = np.asarray(factory(seed=seed, count=count, time_indices=chosen))
            if draws.shape != (len(chosen), count, len(cap)):
                raise ValueError("Scenario factory must return time-by-draw-by-site CF")
            energy = np.maximum(draws, 0.)*cap[None, None, :]*members[:, None, :]
            sums = np.stack([energy[:, :, codes == group].sum(axis=2) for group in (0, 1)], axis=2)
            values = np.quantile(sums, .5, axis=1)
        else:
            energy = np.maximum(point[chosen], 0.)*cap*members
            values = np.stack([energy[:, codes == group].sum(axis=1) for group in (0, 1)], axis=1)
        if values.shape != (len(chosen), 2) or not np.isfinite(values).all():
            raise ValueError("Group predictions must be finite time-by-two kWh")
        for group in (0, 1):
            values[~members[:, codes == group].any(axis=1), group] = 0.
        result[start:stop] = np.maximum(values, 0.)
    return result


def _rows(frame, bundle):
    axis, sites = _times(bundle["ts"]), pd.Index(np.asarray(bundle["site_ids"]).astype(str))
    ti, si = axis.get_indexer(_times(frame.ts)), sites.get_indexer(frame.site_id.astype(str))
    if (ti < 0).any() or (si < 0).any():
        raise ValueError("Bundle axes omit data-frame keys")
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = frame.cf.to_numpy(dtype=float)
    return chosen, actual


def score(frame, pred, groups=None):
    """실적이 있는 발전소와 같은 범위를 예측에도 사용하여 정산한다."""
    if isinstance(pred, dict):
        chosen, actual = _rows(frame, pred)
        cap = np.asarray(pred["cap_kw"], dtype=float)
        codes = np.zeros(len(cap), dtype=np.int8) if groups is None else _codes(groups, pred["site_ids"])
        mask = np.isfinite(actual)
        energy = np.stack([(np.where(mask, actual, 0.)*cap)[:, codes == group].sum(axis=1) for group in (0, 1)], axis=1)
        prediction = predict_groups(pred, codes, mask, chosen)
        axis = _times(pred["ts"])[chosen]
    else:
        cap = frame.cap.to_numpy(dtype=float)
        rows = pd.DataFrame({"ts": _times(frame.ts), "site_id": frame.site_id.astype(str).to_numpy(),
                             "energy": frame.cf.to_numpy(dtype=float)*cap, "prediction": np.asarray(pred)*cap})
        rows = rows[np.isfinite(rows.energy)]
        rows["group"] = "all" if groups is None else rows.site_id.map(groups)
        rows = rows.groupby(["group", "ts"], observed=True)[["energy", "prediction"]].sum()
        energy, prediction = rows.energy.to_numpy(), rows.prediction.to_numpy()
        axis = rows.index.get_level_values("ts")
    weight = (SMP.smp*SMP.k).reindex(axis).to_numpy(dtype=float)
    if not np.isfinite(weight).all():
        raise ValueError("Settlement price is missing for scored timestamps")
    error = prediction-energy
    weighted = weight[:, None] if error.ndim == 2 else weight
    penalty_krw = float(.1*(weighted*np.abs(error)).sum())
    actual_sum = energy.sum()
    return {"penalty_억": penalty_krw/1e8, "penalty_krw": penalty_krw,
            "nMAE_%": float(100*np.abs(error).sum()/actual_sum) if actual_sum else np.nan,
            "bias_%": float(100*error.sum()/actual_sum) if actual_sum else np.nan}


def penalty(frame, pred):
    """개별 단계의 내부 선택용: 그 행들의 마지막 시각까지 자료로 만든 배정으로 정산한다."""
    return score(frame, pred, compose(frame, None))["penalty_억"]


def write(groups, ev, ev_pred, outdir):
    """전체 발전소의 예측을 원 SMP 8,760시간 축과 두 집합의 제출 형식으로 저장한다."""
    groups = groups.reindex(SITES.index).rename("group")
    if groups.isna().any() or not groups.isin(("G1", "G2")).all():
        raise ValueError("Every provided site must belong to one of the two groups")
    capacity = SITES.capacity_kw.groupby(groups).sum()
    if len(capacity) != 2 or capacity.min() < CAP_MIN-1e-8:
        raise ValueError("Each submitted group must have at least 20MW")
    if isinstance(ev_pred, dict):
        if set(np.asarray(ev_pred["site_ids"]).astype(str)) != set(SITES.index):
            raise ValueError("Submission requires all provided sites")
        values = predict_groups(ev_pred, groups)
        frame = pd.DataFrame(values, index=_times(ev_pred["ts"]), columns=["G1", "G2"]).reindex(SMP_TEST.index)
        if frame.isna().any().any():
            raise ValueError("Submission bundle must cover every scored timestamp")
        energy = frame.to_numpy().T.reshape(-1)
    else:
        frame = pd.DataFrame({"group": ev.site_id.map(groups).to_numpy(), "ts": _times(ev.ts),
                              "kwh": np.maximum(np.asarray(ev_pred, dtype=float), 0.)*ev.cap.to_numpy(dtype=float)})
        totals = frame.groupby(["group", "ts"]).kwh.sum()
        axis = pd.MultiIndex.from_product([("G1", "G2"), SMP_TEST.index], names=["group", "ts"])
        energy = totals.reindex(axis, fill_value=0.).to_numpy(dtype=float)
    if not np.isfinite(energy).all() or np.any(energy < 0):
        raise ValueError("Submitted energy must be finite and nonnegative")
    size = len(SMP_TEST)
    forecast = pd.DataFrame({"group": np.repeat(("G1", "G2"), size),
                             "ts": np.tile(SMP_TEST.ts_str.to_numpy(), 2), "forecast_kwh": energy})
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    groups.rename_axis("site_id").reset_index().to_csv(out/"composition.csv", index=False)
    forecast.to_csv(out/"forecast.csv", index=False)
    return forecast
