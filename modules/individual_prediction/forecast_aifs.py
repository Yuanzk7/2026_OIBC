"""features_aifs 입력으로 HGB·신경망·집합 HGB를 결합해 AIFS 판 예측을 만든다.
H·G·G2의 총 일사 입력은 UM으로 학습하고 평가 기간에는 AIFS로 바꾼다. 신경망은 UM 직달을 쓴다.
총 일사 결측 행은 H의 해당 입력 없는 묶음으로 처리하고, G·G2는 결측을 유지한다.
계수·가중은 학습 구간에서 고정하며, 최종 제출에는 하루 총량만 섞는다 (make_final.py 6단계)."""

from __future__ import annotations

import copy as _nn_copy
import hashlib as _nn_hashlib
import json as _nn_json
from pathlib import Path as _nn_Path
import time as _nn_time
import numpy as _nn_np
import pandas as _nn_pd
import torch as _nn_torch
from torch import nn as _nn_nn
from torch.nn import functional as _nn_F
_nn_LEVELS = (0.05, 0.2, 0.5, 0.8, 0.95)
_nn_WIDTH = 32
_nn_SITE_WIDTH = 64
_nn_SITE_EMBEDDING = 8
_nn_REGION_WIDTH = 8
_nn_REGIONS = 4
_nn_SITE_REGULARIZATION = 0.0005

def _nn_stamp(value):
    t = _nn_pd.Timestamp(value)
    return t.tz_localize('Asia/Seoul') if t.tzinfo is None else t.tz_convert('Asia/Seoul')

def _nn_load(pack):
    if not isinstance(pack, (str, _nn_Path)):
        return pack
    path = _nn_Path(pack)
    with _nn_np.load(path, allow_pickle=False) as z:
        result = {k: z[k] for k in z.files}
    result['pack_path'] = str(path.resolve())
    if path.with_suffix('.json').is_file():
        result['manifest'] = _nn_json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    return result

def _nn_load_response(value, metadata_path=None):
    """실제 응답 묶음 또는 PRE가 지정한 배열·메타 파일만 읽는다."""
    if isinstance(value, dict):
        if not {'baseline_cf', 'global_baseline_cf', 'site_features', 'metadata'}.issubset(value):
            raise ValueError('DataFrame attrs 자체는 발전소 응답 묶음이 아니다.')
        return value
    if not isinstance(value, (str, _nn_Path)):
        raise ValueError('발전소 응답은 배열 묶음이나 response_path여야 한다.')
    path = _nn_Path(value)
    with _nn_np.load(path, allow_pickle=False) as z:
        response = {k: z[k] for k in z.files}
    meta_path = _nn_Path(metadata_path) if metadata_path is not None else path.with_suffix('.json')
    response['metadata'] = _nn_json.loads(meta_path.read_text(encoding='utf-8'))
    return response


_nn_B_CLOUD_UV = (11, 20)      # B 채널 wb_uv_idx, wb_cloud


def _nn_view_drops(view, n, a_channels, b_channels):
    """입력 가림 (날, 회차[10시, 17시], 채널). 'AB2' = B 17시 운량·자외선 + B 10시 전체."""
    a = _nn_np.zeros((n, 2, a_channels), bool)
    b = _nn_np.zeros((n, 2, b_channels), bool)
    if view == 'AB2':
        b[:, 1, list(_nn_B_CLOUD_UV)] = True
        b[:, 0, :] = True
    elif view == 'AB2D':
        b[:, 0, :] = True                       # B 17시 자외선·운량은 _bday_pack 의 하루 통계로 바뀐 값을 읽는다
    elif view != 'full':
        raise ValueError('입력 시점은 full·AB2·AB2D')
    return {'a': a if view != 'full' else None, 'b': b if view != 'full' else None}


def _nn_stats(values, mask, days):
    mean, scale = (_nn_np.zeros(values.shape[-1], _nn_np.float32), _nn_np.ones(values.shape[-1], _nn_np.float32))
    for c in range(len(mean)):
        x = _nn_np.asarray(values[days, ..., c], dtype=_nn_np.float64)
        valid = mask[days, ..., c] & _nn_np.isfinite(x)
        if valid.any():
            mean[c], scale[c] = (x[valid].mean(), max(x[valid].std(), 0.0001))
    return (mean, scale)

_sd_MEAN_TOL, _sd_SCALE_TOL = 0.2, 0.15   # 재생 허용 범위: 평균 차 ≤ 0.2 표준편차, 표준편차 비 1±0.15


def _sd_standardize(raw, days, constants=None):
    """발전소·날 원값 (pack 날, 발전소, k) → 학습 날 전 발전소 유효값으로 열별 표준화, 결측 0. constants 가 있으면 그 상수 사용(재생)."""
    with _nn_np.errstate(invalid='ignore'):
        tr = raw[days]
        mean = _nn_np.nanmean(tr, axis=(0, 1)).astype(_nn_np.float64)
        sd = _nn_np.maximum(_nn_np.nanstd(tr, axis=(0, 1)), 1e-4).astype(_nn_np.float64)
    fitted = dict(mean=mean.tolist(), sd=sd.tolist(), nan_frac=_nn_np.isnan(tr).mean(axis=(0, 1)).tolist())
    m, s_ = (mean, sd) if constants is None else (_nn_np.asarray(constants['mean'], float), _nn_np.asarray(constants['sd'], float))
    out = _nn_np.nan_to_num((raw - m) / s_, nan=0.0, posinf=0.0, neginf=0.0).astype(_nn_np.float32)
    return _nn_np.ascontiguousarray(out), fitted


class _nn_Data:

    def __init__(self, pack, response, origin, personalization):
        self.pack, self.response = (pack, response)
        self.origin, self.personalization = (_nn_stamp(origin), bool(personalization))
        self.times = _nn_np.asarray(pack['times_ns'], dtype=_nn_np.int64)
        self.cap = _nn_np.asarray(pack['capacities'], dtype=_nn_np.float64)
        self.ids = _nn_np.asarray(pack['site_ids']).astype(str)
        self.geometry = _nn_np.asarray(pack['geometry'], dtype=_nn_np.float32)
        self.target = _nn_np.asarray(pack['target_cf'])
        self.eligible = _nn_np.asarray(pack['actual_mask'], dtype=bool) & _nn_np.isfinite(self.target) & (self.times[:, None, :] <= self.origin.value)
        self.daylight_mask = self.geometry[..., 5] > 0
        self.days = _nn_np.flatnonzero(self.eligible.any(axis=(1, 2)))
        if not len(self.days):
            raise ValueError('기준 시각 이전 학습 정답이 없다.')
        meta = response.get('metadata', {})
        if 'fit_origin' not in meta or _nn_stamp(meta['fit_origin']) > self.origin:
            raise ValueError('발전소 응답 적합 시각이 학습 기준을 넘는다.')
        for name in ('label_max_ts', 'generation_label_max_ts'):
            if meta.get(name) is not None and _nn_stamp(meta[name]) > _nn_stamp(meta['fit_origin']):
                raise ValueError('발전소 응답에 적합 시각 이후 정답이 사용됐다.')
        if 'site_ids' in response and (not _nn_np.array_equal(_nn_np.asarray(response['site_ids']).astype(str), self.ids)):
            raise ValueError('발전소 응답의 발전소 축이 다르다.')
        if 'times_ns' in response and (not _nn_np.array_equal(response['times_ns'], self.times)):
            raise ValueError('발전소 응답의 시각 축이 다르다.')
        base_key = 'baseline_cf' if personalization else 'global_baseline_cf'
        if base_key not in response:
            raise ValueError('개인화 비교에는 명시적인 global_baseline_cf가 필요하다.')
        self.baseline = _nn_np.asarray(response[base_key], dtype=_nn_np.float32)
        if self.baseline.shape != self.target.shape or not _nn_np.isfinite(self.baseline).all() or (self.baseline < 0).any():
            raise ValueError('발전소 응답 baseline의 축·값이 유효하지 않다.')
        features = _nn_np.asarray(response['site_features'], dtype=_nn_np.float32)
        if features.shape[0] != len(self.cap) or not _nn_np.isfinite(features).all():
            raise ValueError('발전소 응답 특징이 유효하지 않다.')
        self.feature_mean = features.mean(axis=0)
        self.feature_scale = _nn_np.maximum(features.std(axis=0), 0.0001)
        self.features = ((features - self.feature_mean) / self.feature_scale).astype(_nn_np.float32)
        self.static_raw = _nn_np.asarray(pack['site_static'], dtype=_nn_np.float32)
        self.static_mean = _nn_np.nanmean(self.static_raw, axis=0)
        self.static_scale = _nn_np.maximum(_nn_np.nanstd(self.static_raw, axis=0), 0.0001)
        self.static = _nn_np.nan_to_num((self.static_raw - self.static_mean) / self.static_scale).astype(_nn_np.float32)
        counts = (self.eligible & self.daylight_mask).any(axis=2).sum(axis=0)
        columns = list(meta.get('feature_columns', []))
        confidence = features[:, columns.index('shrink_confidence')] if 'shrink_confidence' in columns else features[:, -1]
        self.support = (counts / (counts + 90.0) * _nn_np.clip(confidence, 0.0, 1.0)).astype(_nn_np.float32)
        if not personalization:
            self.features = _nn_np.zeros_like(self.features)
            self.support = _nn_np.zeros_like(self.support)
        lat, lon = (self.static_raw[:, 0], self.static_raw[:, 1])
        self.region = ((lat >= _nn_np.median(lat)).astype(_nn_np.int64) * 2 + (lon >= _nn_np.median(lon))).astype(_nn_np.int64)
        self.a_index = _nn_np.asarray(pack['station_a_index'], dtype=_nn_np.int64)
        self.b_index = _nn_np.asarray(pack['station_b_index'], dtype=_nn_np.int64)
        self.weather_stats = {p: _nn_stats(_nn_np.asarray(pack[p + '_forecast']), _nn_np.asarray(pack[p + '_mask']), self.days) for p in ('a', 'b')}
        w = _nn_np.asarray(pack['weight'], dtype=_nn_np.float64)[self.eligible.any(axis=1)]
        if not _nn_np.isfinite(w).all() or (w < 0).any() or w.mean() <= 0:
            raise ValueError('과거 정산 가중치가 유효하지 않다.')
        self.price_scale = float(w.mean())
        target_days = (_nn_pd.to_datetime(self.times[:, 0], utc=True).tz_convert('Asia/Seoul') - _nn_pd.Timedelta(hours=1)).tz_localize(None).to_numpy(dtype='datetime64[D]').astype(_nn_np.int64)
        phase = 2 * _nn_np.pi * target_days / 365.2425
        self.season = _nn_np.stack((_nn_np.sin(phase), _nn_np.cos(phase)), axis=1).astype(_nn_np.float32)
        hour = 2 * _nn_np.pi * _nn_np.arange(1, 25) / 24
        self.clock = _nn_np.stack((_nn_np.sin(hour), _nn_np.cos(hour)), axis=1).astype(_nn_np.float32)

    def weather(self, provider, days, drop=None):
        x = _nn_np.asarray(self.pack[provider + '_forecast'])[days].astype(_nn_np.float32)
        valid = _nn_np.asarray(self.pack[provider + '_mask'])[days] & _nn_np.isfinite(x)
        if drop is not None:
            valid = valid & ~drop[:, None, :, None, :]
        mean, scale = self.weather_stats[provider]
        x = _nn_np.where(valid, (x - mean) / scale, 0.0).transpose(0, 1, 2, 4, 3).reshape(len(days), x.shape[1], -1, 24)
        valid = valid.transpose(0, 1, 2, 4, 3).reshape(len(days), valid.shape[1], -1, 24)
        clock = _nn_np.broadcast_to(self.clock.T, (len(days), x.shape[1], 2, 24))
        return _nn_torch.from_numpy(_nn_np.ascontiguousarray(_nn_np.concatenate((x, valid, clock), axis=2), dtype=_nn_np.float32))

    def inputs(self, days, view='full'):
        drop = _nn_view_drops(view, len(days), self.pack['a_forecast'].shape[-1], self.pack['b_forecast'].shape[-1])
        return (self.weather('a', days, drop['a']), self.weather('b', days, drop['b']), _nn_torch.from_numpy(_nn_np.ascontiguousarray(self.geometry[days])), _nn_torch.from_numpy(self.static), _nn_torch.from_numpy(self.features), _nn_torch.from_numpy(_nn_np.ascontiguousarray(self.baseline[days])), _nn_torch.from_numpy(self.season[days]), _nn_torch.from_numpy(self.clock))

    def labels(self, days):
        mask = self.eligible[days]
        y = _nn_np.where(mask, self.target[days], 0.0).astype(_nn_np.float32)
        price = _nn_np.asarray(self.pack['weight'])[days] / self.price_scale
        return (_nn_torch.from_numpy(y), _nn_torch.from_numpy(mask), _nn_torch.from_numpy(_nn_np.nan_to_num(price).astype(_nn_np.float32)))

class _nn_WeatherEncoder(_nn_nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.stem = _nn_nn.Conv1d(channels, _nn_WIDTH, 1)
        self.layers = _nn_nn.ModuleList((_nn_nn.Conv1d(_nn_WIDTH, _nn_WIDTH, 3, padding=d, dilation=d) for d in (1, 2, 4, 8)))

    def forward(self, x, full_day):
        z = _nn_F.silu(self.stem(x))
        if full_day:
            for conv in self.layers:
                z = z + 0.25 * _nn_F.silu(conv(z))
            global_context = z.mean(dim=-1, keepdim=True).expand_as(z)
        else:
            for conv in self.layers[:2]:
                z = z + 0.25 * _nn_F.silu(_nn_F.conv1d(z, conv.weight, conv.bias, padding=1, dilation=1))
            global_context = _nn_torch.zeros_like(z)
        return _nn_torch.cat((z, global_context), dim=1)


_pc_D, _pc_M, _pc_HEADS, _pc_DROP, _pc_FOURIER = 64, 8, 4, 0.25, 4


def _pc_fourier(xy, n=_pc_FOURIER):
    f = 2.0 ** _nn_np.arange(n) * _nn_np.pi
    a = xy[..., None] * f
    return _nn_np.concatenate((_nn_np.sin(a), _nn_np.cos(a)), axis=-1).reshape(*xy.shape[:-1], -1).astype(_nn_np.float32)


def _pc_positions(data, na, nb):
    """지점 위치 = 그 지점을 쓰는 발전소 제공 좌표의 평균, 발전소 위치 = 제공 좌표. 발전소 범위로 [-1, 1] 정규화 후 푸리에."""
    ll = data.static_raw[:, :2].astype(_nn_np.float64)
    st = []
    for idx, n in ((data.a_index, na), (data.b_index, nb)):
        for i in range(n):
            r = ll[idx == i]
            st.append(r.mean(0) if len(r) else ll.mean(0))
    st = _nn_np.array(st)
    lo, hi = ll.min(0), ll.max(0)
    return _pc_fourier((st - lo) / (hi - lo) * 2 - 1), _pc_fourier((ll - lo) / (hi - lo) * 2 - 1)


class _pc_Perceiver(_nn_nn.Module):
    """관측지점 토큰 → 잠재 → 발전소 질의 → 0 초기화 주입. daylevel=True 면 판독을 24시각 평균 (하루 수준 성분만)."""

    def __init__(self, st_pos, site_pos, na, nb, daylevel):
        super().__init__()
        D, P = _pc_D, st_pos.shape[1]
        self.daylevel = bool(daylevel)
        self.register_buffer('st_pos', _nn_torch.from_numpy(st_pos))
        self.register_buffer('site_pos', _nn_torch.from_numpy(site_pos))
        self.register_buffer('prov', _nn_torch.cat((_nn_torch.zeros(na), _nn_torch.ones(nb))).float()[:, None])
        self.tok = _nn_nn.Linear(2 * _nn_WIDTH + P + 1, D)
        self.latents = _nn_nn.Parameter(_nn_torch.randn(_pc_M, D) * 0.1)
        self.cross = _nn_nn.MultiheadAttention(D, _pc_HEADS, batch_first=True)
        self.ln1, self.ln2, self.ln3 = _nn_nn.LayerNorm(D), _nn_nn.LayerNorm(D), _nn_nn.LayerNorm(D)
        self.self_attn = _nn_nn.MultiheadAttention(D, _pc_HEADS, batch_first=True)
        self.mlp = _nn_nn.Sequential(_nn_nn.Linear(D, 2 * D), _nn_nn.SiLU(), _nn_nn.Linear(2 * D, D))
        self.q = _nn_nn.Linear(4 * _nn_WIDTH + site_pos.shape[1], D)
        self.dec = _nn_nn.MultiheadAttention(D, _pc_HEADS, batch_first=True)
        self.inject = _nn_nn.Linear(D, _nn_SITE_WIDTH)
        _nn_nn.init.zeros_(self.inject.weight)
        _nn_nn.init.zeros_(self.inject.bias)

    def forward(self, za_full, zb_full, za, zb, drop=None):
        B = za_full.shape[0]
        tok = _nn_torch.cat((za_full, zb_full), 1).permute(0, 3, 1, 2)
        T, n = tok.shape[1], tok.shape[2]
        tok = _nn_torch.cat((tok, self.st_pos[None, None].expand(B, T, n, -1), self.prov[None, None].expand(B, T, n, 1)), -1)
        tok = self.tok(tok).reshape(B * T, n, _pc_D)
        kpm = None if drop is None else drop[:, None, :].expand(B, T, n).reshape(B * T, n)
        lat = self.latents[None].expand(B * T, _pc_M, _pc_D)
        lat = lat + self.cross(self.ln1(lat), tok, tok, key_padding_mask=kpm, need_weights=False)[0]
        y = self.ln2(lat)
        lat = lat + self.self_attn(y, y, y, need_weights=False)[0]
        lat = lat + self.mlp(self.ln3(lat))
        local = _nn_torch.cat((za, zb), -1).permute(0, 2, 1, 3)
        S = local.shape[2]
        qin = _nn_torch.cat((local, self.site_pos[None, None].expand(B, T, S, -1)), -1).reshape(B * T, S, -1)
        r = self.dec(self.q(qin), lat, lat, need_weights=False)[0].reshape(B, T, S, _pc_D).permute(0, 2, 1, 3)
        if self.daylevel:
            r = r.mean(dim=2, keepdim=True).expand_as(r)
        return self.inject(r)


class _nn_Model(_nn_nn.Module):

    def __init__(self, data, full_day=True, personalization=True, perceiver=None):
        super().__init__()
        self.full_day, self.personalization = (bool(full_day), bool(personalization))
        self.a_encoder = _nn_WeatherEncoder(4 * data.pack['a_forecast'].shape[-1] + 2)
        self.b_encoder = _nn_WeatherEncoder(4 * data.pack['b_forecast'].shape[-1] + 2)
        feature_width = 4 * _nn_WIDTH + data.static.shape[1] + data.features.shape[1] + data.geometry.shape[-1] + _nn_SITE_EMBEDDING + 1 + 2 + 2 + 1
        self.site_encoder = _nn_nn.Sequential(_nn_nn.Linear(feature_width, _nn_SITE_WIDTH), _nn_nn.SiLU(), _nn_nn.Linear(_nn_SITE_WIDTH, _nn_SITE_WIDTH), _nn_nn.SiLU())
        self.site_embedding = _nn_nn.Parameter(_nn_torch.zeros(len(data.cap), _nn_SITE_EMBEDDING))
        self.site_phase = _nn_nn.Parameter(_nn_torch.zeros(len(data.cap), 3))
        # 제출 학습과 같은 난수 순서를 유지한 뒤 미사용 출력층은 버린다.
        point_head = _nn_nn.Linear(_nn_SITE_WIDTH, 1)
        self.quantile_head = _nn_nn.Linear(_nn_SITE_WIDTH, len(_nn_LEVELS))
        region_projection = _nn_nn.Linear(_nn_SITE_WIDTH, _nn_REGION_WIDTH)
        group_features = 2 * _nn_SITE_WIDTH + 3 + _nn_REGIONS * _nn_REGION_WIDTH + 2 * _nn_REGIONS
        group_head = _nn_nn.Sequential(_nn_nn.Linear(group_features, _nn_WIDTH), _nn_nn.SiLU(), _nn_nn.Linear(_nn_WIDTH, 1))
        _nn_nn.init.constant_(point_head.bias, -0.3)
        _nn_nn.init.normal_(group_head[-1].weight, mean=0.0, std=0.001)
        _nn_nn.init.constant_(group_head[-1].bias, float(_nn_np.log(_nn_np.expm1(1.0))))
        with _nn_torch.no_grad():
            self.quantile_head.bias.copy_(_nn_torch.tensor(_nn_np.log(_nn_np.expm1([0.05, 0.15, 0.25, 0.25, 0.3])), dtype=_nn_torch.float32))
        for name in ('a_index', 'b_index', 'support', 'region'):
            self.register_buffer(name, _nn_torch.from_numpy(getattr(data, name).copy()))
        self.pc_drop = None
        self.pc = perceiver is not None
        if self.pc:
            na, nb = (data.pack['a_forecast'].shape[1], data.pack['b_forecast'].shape[1])
            st_pos, site_pos = _pc_positions(data, na, nb)
            self.perceiver = _pc_Perceiver(st_pos, site_pos, na, nb, perceiver == 'day')
        self.sd = getattr(data, 'siteday', None) is not None
        self.sd_x = None
        if self.sd:
            with _nn_torch.random.fork_rng(devices=[]):   # 전역 난수 상태 불변 → 다른 모수 초기값은 날 입력 없는 판과 같음
                self.sd_inject = _nn_nn.Linear(int(data.siteday.shape[-1]), _nn_SITE_WIDTH)
            _nn_nn.init.zeros_(self.sd_inject.weight)
            _nn_nn.init.zeros_(self.sd_inject.bias)

    def forward(self, a, b, geometry, static, response_features, baseline, season, clock):
        batch, sites, hours, _ = geometry.shape

        full = []

        def encode(values, encoder, index):
            n, stations, channels, slots = values.shape
            z = encoder(values.reshape(n * stations, channels, slots), self.full_day).reshape(n, stations, 2 * _nn_WIDTH, slots)
            full.append(z)
            return z[:, index].permute(0, 1, 3, 2)
        za, zb = (encode(a, self.a_encoder, self.a_index), encode(b, self.b_encoder, self.b_index))
        support = self.support if self.personalization else _nn_torch.zeros_like(self.support)
        embedding = _nn_torch.tanh(self.site_embedding) * support[:, None]
        phase_inputs = _nn_torch.cat((season[:, None, None, :].expand(batch, sites, hours, -1), geometry[..., 1, None]), dim=-1)
        phase = 0.15 * _nn_torch.tanh(self.site_phase) * support[:, None]
        correction = _nn_torch.exp((phase_inputs * phase[None, :, None]).sum(dim=-1))
        physical = baseline.clamp_min(0.02) * (geometry[..., 5] > 0).to(baseline.dtype) * correction
        blocks = (za, zb, static[None, :, None].expand(batch, sites, hours, -1), response_features[None, :, None].expand(batch, sites, hours, -1), geometry, embedding[None, :, None].expand(batch, sites, hours, -1), baseline[..., None], season[:, None, None].expand(batch, sites, hours, -1), clock[None, None].expand(batch, sites, hours, -1), correction[..., None])
        h = self.site_encoder[0](_nn_torch.cat(blocks, dim=-1))
        if self.pc:
            h = h + self.perceiver(full[0], full[1], za, zb, self.pc_drop if self.training else None)
        if self.sd:   # 발전소·날 스칼라 → 모든 시각의 발전소 은닉에 같은 값
            h = h + self.sd_inject(self.sd_x)[:, :, None]
        z = self.site_encoder[3](self.site_encoder[2](self.site_encoder[1](h)))
        context = _nn_torch.cat((za[..., _nn_WIDTH:], zb[..., _nn_WIDTH:]), dim=-1).mean(dim=1)
        return (z, physical, context)

    def quantiles(self, z, physical):
        return physical[..., None] * _nn_F.softplus(self.quantile_head(z)).cumsum(dim=-1)

def _nn_pinball(q, target, mask, cap):
    error = target[..., None] - q
    p = _nn_torch.tensor(_nn_LEVELS, dtype=q.dtype)
    w = mask.to(q.dtype) * cap[None, :, None]
    return (_nn_torch.maximum(p * error, (p - 1) * error) * w[..., None]).sum() / (len(_nn_LEVELS) * w.sum().clamp_min(1e-08))


def _nn_extended_quantiles(values, levels):
    """SET과 같은 비음수 선형 0/1 꼬리로 주변 분포를 정의한다."""
    values = _nn_np.sort(_nn_np.maximum(_nn_np.asarray(values, dtype=float), 0.0), axis=-1)
    lower = _nn_np.maximum(0.0, values[..., 0] - levels[0] * (values[..., 1] - values[..., 0]) / (levels[1] - levels[0]))
    upper = values[..., -1] + (1 - levels[-1]) * (values[..., -1] - values[..., -2]) / (levels[-1] - levels[-2])
    return (_nn_np.concatenate((lower[..., None], values, upper[..., None]), axis=-1), _nn_np.r_[0.0, levels, 1.0])

def _nn_inverse_quantiles(nodes, probabilities, uniform):
    output = _nn_np.zeros(uniform.shape, dtype=_nn_np.float64)
    for k in range(len(probabilities) - 1):
        chosen = (uniform >= probabilities[k]) & (uniform <= probabilities[k + 1])
        value = nodes[:, k] + (nodes[:, k + 1] - nodes[:, k]) * (uniform - probabilities[k]) / (probabilities[k + 1] - probabilities[k])
        output = _nn_np.where(chosen, value, output)
    return output

class _nn_Query:
    def __init__(self, quantiles):
        self.quantiles = quantiles

    def generate_scenarios(self, seed, count, time_indices=None):
        ix = _nn_np.arange(len(self.quantiles)) if time_indices is None else _nn_np.asarray(time_indices, dtype=int)
        output = _nn_np.empty((len(ix), count, self.quantiles.shape[1]), _nn_np.float32)
        for j, i in enumerate(ix):
            u = _nn_np.random.default_rng(_nn_np.random.SeedSequence([int(seed), int(i)])).uniform(size=(count, self.quantiles.shape[1]))
            nodes, probabilities = _nn_extended_quantiles(self.quantiles[i], _nn_np.asarray(_nn_LEVELS))
            output[j] = _nn_inverse_quantiles(nodes, probabilities, u)
        return output

def _nn_predict(model, data, start, end, meta, batch_days, view='full'):
    select = (data.times >= _nn_stamp(start).value) & (data.times <= _nn_stamp(end).value)
    days = _nn_np.flatnonzero(select.any(axis=1))
    arrays = {key: [] for key in ('point', 'daylight', 'times', 'q', 'context')}
    began = _nn_time.perf_counter()
    model.eval()
    with _nn_torch.inference_mode():
        for pos in range(0, len(days), batch_days):
            take = days[pos:pos + batch_days]
            inputs = data.inputs(take, view)
            if getattr(model, 'sd', False):
                model.sd_x = _nn_torch.from_numpy(data.siteday[take])
            z, physical, context = model(*inputs)
            keep = select[take].reshape(-1)

            def flatten(x):
                return x.permute(0, 2, 1, *range(3, x.ndim)).reshape(-1, len(data.cap), *x.shape[3:]).numpy()[keep].copy()
            q = flatten(model.quantiles(z, physical))
            arrays['q'].append(q)
            arrays['point'].append(q[..., 2].copy())
            arrays['daylight'].append(flatten(inputs[2][..., 5]))
            arrays['times'].append(data.times[take].reshape(-1)[keep])
            arrays['context'].append(context.reshape(-1, 2 * _nn_WIDTH).numpy()[keep].copy())
    if not arrays['point']:
        raise ValueError('평가 예보 시각이 없다.')
    point, daylight = (_nn_np.concatenate(arrays['point']), _nn_np.concatenate(arrays['daylight']))
    q = _nn_np.concatenate(arrays['q'])
    query = _nn_Query(q)
    times = _nn_pd.to_datetime(_nn_np.concatenate(arrays['times']), utc=True).tz_convert('Asia/Seoul')
    metadata = dict(meta, predict_seconds=_nn_time.perf_counter() - began, point_cf_role='marginal_median', group_query_role='sum_or_scenario_median', scenario_kind='independent_piecewise_quantile', quantile_tails='linear_extrapolation_to_0_1', joint_dependence_fitted=False, context_features_role='diagnostic_latent_model_features_not_for_dependence_policy', prediction_start=times.min().isoformat(), prediction_end=times.max().isoformat())
    bundle = dict(ts=times, site_ids=data.ids.copy(), cap_kw=data.cap.copy(), point_cf=point, night_mask=daylight <= 0, context_features=_nn_np.concatenate(arrays['context']), generate_scenarios=query.generate_scenarios, group_query=None, metadata=metadata)
    bundle.update(quantiles_cf=q, quantile_cf=q, quantile_levels=_nn_np.asarray(_nn_LEVELS))
    return bundle

def _nn_save(path, model, data, bundle):
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle['metadata']['checkpoint_path'] = str(path.resolve())
    _nn_torch.save(dict(format_version=1, model_state_dict=model.state_dict(), metadata=bundle['metadata'], architecture=dict(weather_width=_nn_WIDTH, site_width=_nn_SITE_WIDTH, site_embedding=_nn_SITE_EMBEDDING, region_width=_nn_REGION_WIDTH, regions=_nn_REGIONS, levels=list(_nn_LEVELS), a_channels=int(data.pack['a_forecast'].shape[-1]), b_channels=int(data.pack['b_forecast'].shape[-1]), static_width=int(data.static.shape[-1]), response_width=int(data.features.shape[-1]), geometry_width=int(data.geometry.shape[-1])), normalization=dict(weather={p: dict(mean=_nn_torch.from_numpy(m.copy()), scale=_nn_torch.from_numpy(s.copy())) for p, (m, s) in data.weather_stats.items()}, static_mean=_nn_torch.from_numpy(data.static_mean.copy()), static_scale=_nn_torch.from_numpy(data.static_scale.copy()), static=_nn_torch.from_numpy(data.static.copy()), feature_mean=_nn_torch.from_numpy(data.feature_mean.copy()), feature_scale=_nn_torch.from_numpy(data.feature_scale.copy()), response_features=_nn_torch.from_numpy(data.features.copy()), support=_nn_torch.from_numpy(data.support.copy()), price_scale=data.price_scale), axes=dict(site_ids=data.ids.tolist(), cap_kw=_nn_torch.from_numpy(data.cap.copy()), a_index=_nn_torch.from_numpy(data.a_index.copy()), b_index=_nn_torch.from_numpy(data.b_index.copy()), region=_nn_torch.from_numpy(data.region.copy())), response_parameters=_nn_torch.from_numpy(_nn_np.asarray(data.response.get('parameters', _nn_np.empty((len(data.cap), 0))), dtype=_nn_np.float32)), response_parameters_shared=_nn_torch.from_numpy(_nn_np.asarray(data.response.get('parameters_shared', _nn_np.empty(0)), dtype=_nn_np.float32)), response_metadata=data.response.get('metadata', {})), path)

def _nn_fit_predict(pack, fit_origin, eval_start, eval_end, response, epochs=20, checkpoint_epochs=(20,), seed=0, threads=4, batch_days=8, learning_rate=0.002, output_dir=None, enable_full_day=True, enable_personalization=True, schedule='constant', view='full', perceiver=None, siteday_raw=None):
    if _nn_stamp(eval_start) <= _nn_stamp(fit_origin):
        raise ValueError('학습·평가 경계가 유효하지 않다.')
    _nn_torch.set_num_threads(int(threads))
    _nn_torch.manual_seed(int(seed))
    data = _nn_Data(_nn_load(pack), response, fit_origin, enable_personalization)
    data.siteday, siteday_info = None, None
    if siteday_raw is not None:
        data.siteday, fitted = _sd_standardize(siteday_raw, data.days)
        siteday_info = dict(columns=list(SITEDAY_COLUMNS), mean=fitted['mean'], sd=fitted['sd'], nan_frac=fitted['nan_frac'], fit_origin=data.origin.isoformat())
    model = _nn_Model(data, enable_full_day, enable_personalization, perceiver)
    optimizer = _nn_torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    if schedule not in ('constant', 'cosine_warm'):
        raise ValueError('학습률 일정은 constant 또는 cosine_warm')
    steps_per_epoch = int(_nn_np.ceil(len(data.days) / int(batch_days)))
    drop_rng = _nn_np.random.default_rng(int(seed) + 7919)
    total_steps, step_count = (int(epochs) * steps_per_epoch, 0)
    cap = _nn_torch.from_numpy(data.cap.astype(_nn_np.float32))
    checkpoints = sorted({int(e) for e in checkpoint_epochs if 0 < int(e) <= epochs} | {int(epochs)})
    rng = _nn_np.random.default_rng(seed)
    used_ts = _nn_np.broadcast_to(data.times[:, None, :], data.target.shape)[data.eligible]
    metadata = dict(siteday_info=siteday_info, candidate='day_regime_quantile', mode='quantile', schedule=schedule, input_view=view, perceiver=perceiver, fit_origin=data.origin.isoformat(), label_max_ts=_nn_pd.Timestamp(int(used_ts.max()), tz='UTC').tz_convert('Asia/Seoul').isoformat(), seed=int(seed), threads=int(threads), batch_days=int(batch_days), learning_rate=float(learning_rate), enable_full_day=bool(enable_full_day), enable_personalization=bool(enable_personalization), temporal_receptive_field=31 if enable_full_day else 5, temporal_global_pool=bool(enable_full_day), available_forecast_rounds=[10, 17], future_actuals_or_price_input=False, autoregressive_generation_input=False, source_hash=_nn_hashlib.sha256(_nn_Path(__file__).read_bytes()).hexdigest(), source_sha256=_nn_hashlib.sha256(_nn_Path(__file__).read_bytes()).hexdigest(), pack_sha256=data.pack.get('manifest', {}).get('pack_sha256'), pack_path=str(data.pack.get('pack_path', 'in_memory')), pack_manifest=data.pack.get('manifest', {}), response_metadata=_nn_copy.deepcopy(response.get('metadata', {})), baseline_kind='site_response' if enable_personalization else 'global_response_applied_to_each_site_geometry', normalization_fit_origin=data.origin.isoformat(), price_scale=data.price_scale, train_days=len(data.days), observed_labels=int(data.eligible.sum()), individual_training_mask='observed_actual_daylight_at_or_before_origin', loss='capacity_weighted_cf_pinball', site_regularization=_nn_SITE_REGULARIZATION, selection_end=data.origin.isoformat(), epoch_selected_on_prediction_target=False, quantile_policy_frozen=True, policy_fit_origin=data.origin.isoformat(), joint_model=False)
    bundles, trace, elapsed_fit = ({}, [], 0.0)
    for epoch in range(1, int(epochs) + 1):
        model.train()
        began = _nn_time.perf_counter()
        total, individual_total, steps = (0.0, 0.0, 0)
        order = rng.permutation(data.days)
        for pos in range(0, len(order), int(batch_days)):
            days = order[pos:pos + int(batch_days)]
            if schedule == 'cosine_warm':
                factor = 0.5 * (1 + _nn_np.cos(_nn_np.pi * step_count / total_steps)) * min(1.0, (step_count + 1) / steps_per_epoch)
                for group in optimizer.param_groups:
                    group['lr'] = learning_rate * factor
            if model.pc:
                model.pc_drop = _nn_torch.from_numpy(drop_rng.random((len(days), model.perceiver.prov.shape[0])) < _pc_DROP)
            if model.sd:
                model.sd_x = _nn_torch.from_numpy(data.siteday[days])
            step_count += 1
            inputs = data.inputs(days, view)
            target, mask, price = data.labels(days)
            daylight = mask & (inputs[2][..., 5] > 0)
            optimizer.zero_grad(set_to_none=True)
            z, physical, _ = model(*inputs)
            individual = _nn_pinball(model.quantiles(z, physical), target, daylight, cap)
            loss = individual
            loss = loss + _nn_SITE_REGULARIZATION * (model.site_embedding.square().mean() + model.site_phase.square().mean())
            loss.backward()
            _nn_nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach())
            individual_total += float(individual.detach())
            steps += 1
        duration = _nn_time.perf_counter() - began
        elapsed_fit += duration
        trace.append(dict(epoch=epoch, steps=steps, seconds=duration, training_loss=total / steps, individual_loss=individual_total / steps))
        print(f'[day_regime] quantile epoch={epoch}/{epochs} loss={total / steps:.6f} seconds={duration:.2f}', flush=True)
        if epoch in checkpoints:
            info = dict(metadata, epochs=epoch, quantile_epochs=epoch, fit_seconds=elapsed_fit, trace=_nn_copy.deepcopy(trace))
            bundles[epoch] = _nn_predict(model, data, eval_start, eval_end, info, int(batch_days), view)
            if output_dir is not None:
                _nn_save(_nn_Path(output_dir) / f'checkpoint_{epoch}.pt', model, data, bundles[epoch])
    return dict(bundles[int(epochs)], checkpoints=bundles)


import gc as _boost_gc
import os as _boost_os
import time as _boost_time
_boost_os.environ.setdefault('OMP_NUM_THREADS', '4')
_boost_os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
_boost_os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as _boost_np
import pandas as _boost_pd
from sklearn.ensemble import HistGradientBoostingRegressor as _boost_HistGradientBoostingRegressor
from sklearn.ensemble._hist_gradient_boosting import binning as _boost_binning
from sklearn.utils.parallel import Parallel as _boost_SklearnParallel
from threadpoolctl import threadpool_limits as _boost_threadpool_limits
_boost_FAMILY = 'hgb'
_boost_USE_META = False
_boost_REPRESENTATION = 'raw'
_boost_USE_ARRAY = False
_boost_SEED = 0
_boost_THREADS = 4
_boost_BOOST_STEPS = (25, 50, 75, 100, 150, 200, 300, 400, 600)
_boost_LAST_RUN = None

class _boost_SerialBinning(_boost_SklearnParallel):
    """윈도우의 작업 프로세스 통신 문제를 피하면서 각 입력 열의 구간 경계를 동일하게 계산한다."""

    def __init__(self, *args, **kwargs):
        kwargs['n_jobs'] = 1
        super().__init__(*args, **kwargs)
_boost_binning.Parallel = _boost_SerialBinning

def _boost_stamp(value):
    t = _boost_pd.Timestamp(value)
    return t.tz_localize('Asia/Seoul') if t.tzinfo is None else t.tz_convert('Asia/Seoul')

def _boost_settings():
    return {'family': _boost_FAMILY, 'use_meta': bool(_boost_USE_META), 'representation': _boost_REPRESENTATION, 'use_array': bool(_boost_USE_ARRAY), 'steps': _boost_BOOST_STEPS}

def _boost_contract(tr):
    return tr.attrs['strict_context']

def _boost_feature_frame(rows, contract, settings, inner):
    columns = list(contract['base_numeric_columns']) + list(contract['context_columns'])
    categories = []
    if settings['use_meta']:
        columns += list(contract['metadata_columns'])
        categories = list(contract['categorical_columns'])
    if settings['use_array']:
        names = contract.get('array_columns', [c for c in rows if c.startswith('arr_')])
        columns += list(names)
    replacements = set(contract['physical_columns'] + contract['metadata_columns'])
    source = ['inner_' + c if inner and c in replacements else c for c in columns]
    x = rows[source].copy()
    x.columns = columns
    if settings['representation'] == 'direction':
        beta, gamma = (_boost_np.deg2rad(x.tilt.to_numpy(dtype=float)), _boost_np.deg2rad(x.paz.to_numpy(dtype=float)))
        x['panel_south'] = _boost_np.sin(beta) * _boost_np.cos(gamma)
        x['panel_west'] = _boost_np.sin(beta) * _boost_np.sin(gamma)
        columns = [c for c in columns if c not in ('tilt', 'paz')] + ['panel_south', 'panel_west']
        x = x[columns]
    for name in categories:
        x[name] = _boost_pd.Categorical(x[name])
    return (x, columns, categories)

def _boost_norm(rows, inner):
    name = 'inner_cs_cf' if inner else 'cs_cf'
    value = rows[name].to_numpy(dtype=float).clip(min=0.02)
    return value

def _boost_params(trees):
    return dict(loss='squared_error', learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=20, early_stopping=False, max_iter=trees, random_state=_boost_SEED)

def _boost_fit(rows, contract, settings, inner, trees):
    rows = rows.sort_values(['ts', 'site_id'], kind='stable', ignore_index=True)
    x, columns, categories = _boost_feature_frame(rows, contract, settings, inner)
    n = _boost_norm(rows, inner)
    y = rows.cf.to_numpy(dtype=float) / n
    params = _boost_params(trees)
    cst = _mono_cst(columns)
    if any(cst):
        params = dict(params, monotonic_cst=cst)
    model = _boost_HistGradientBoostingRegressor(**params)
    started = _boost_time.perf_counter()
    with _boost_threadpool_limits(limits=_boost_THREADS, user_api='openmp'), _boost_threadpool_limits(limits=1, user_api='blas'):
        model.fit(x, y, sample_weight=n)
    info = {'rows': len(rows), 'features': len(columns), 'trees': trees, 'fit_seconds': _boost_time.perf_counter() - started, 'max_training_ts': rows.ts.max().isoformat(), 'normalized_target_min': float(y.min()), 'normalized_target_max': float(y.max()), 'target_clipping': False, 'estimator_params': params}
    return (model, info)

def _boost_predict(model, x):
    return model.predict(x)

def _boost_staged(model, x, steps):
    for iteration, pred in enumerate(model.staged_predict(x), 1):
        if iteration in steps:
            yield (iteration, pred)

def _boost_decode(raw, normalization):
    prediction = _boost_np.maximum(_boost_np.asarray(raw, dtype=float) * normalization, 0)
    return prediction

def _boost_run(tr, ev, vcut, score, settings):
    global _boost_LAST_RUN
    contract = _boost_contract(tr)
    inner_origin, outer_origin = (_boost_stamp(contract['inner_origin']), _boost_stamp(contract['outer_origin']))
    fit_d = tr.loc[tr.ts <= inner_origin]
    val = tr.loc[tr.ts >= _boost_stamp(vcut)]
    select = (val.ts > _boost_stamp(vcut)) & (val.ts <= outer_origin)
    selected_rows, select_mask = (val.loc[select], select.to_numpy(dtype=bool))
    model, inner_info = _boost_fit(fit_d, contract, settings, True, max(settings['steps']))
    x, _, _ = _boost_feature_frame(val, contract, settings, True)
    normalization = _boost_norm(val, True)
    scores, best, best_prediction = ({}, None, None)
    with _boost_threadpool_limits(limits=_boost_THREADS, user_api='openmp'), _boost_threadpool_limits(limits=1, user_api='blas'):
        for trees, raw in _boost_staged(model, x, settings['steps']):
            prediction = _boost_decode(raw, normalization)
            loss = float(score(selected_rows, prediction[select_mask]))
            scores[trees] = loss
            if best is None or loss < scores[best]:
                best, best_prediction = (trees, prediction.copy())
    del model, x
    _boost_gc.collect()
    full = tr.loc[tr.ts <= outer_origin]
    model, outer_info = _boost_fit(full, contract, settings, False, best)
    x, _, _ = _boost_feature_frame(ev, contract, settings, False)
    started = _boost_time.perf_counter()
    with _boost_threadpool_limits(limits=_boost_THREADS, user_api='openmp'), _boost_threadpool_limits(limits=1, user_api='blas'):
        prediction = _boost_decode(_boost_predict(model, x), _boost_norm(ev, False))
    _boost_LAST_RUN = {'settings': settings, 'chosen_trees': best, 'inner_scores': scores, 'inner_selection_rows': len(selected_rows), 'inner_selection_label_max_ts': selected_rows.ts.max().isoformat(), 'inner_fit': inner_info, 'outer_fit': outer_info, 'prediction_seconds': _boost_time.perf_counter() - started, 'validation_rows_returned': len(val), 'evaluation_rows': len(ev), 'stage_selected_at_maximum': best == max(settings['steps'])}
    print(f"[strict_boost] {settings['family']} meta={settings['use_meta']} {settings['representation']}: trees={best}, inner two-group scores={scores}", flush=True)
    return (best_prediction, prediction)


import hashlib as _joint_hashlib
from pathlib import Path as _joint_Path
import warnings as _joint_warnings
import numpy as _joint_np
import pandas as _joint_pd
from scipy.optimize import nnls as _joint_nnls
from scipy.special import ndtr as _joint_ndtr, ndtri as _joint_ndtri, softmax as _joint_softmax
from sklearn.cluster import KMeans as _joint_KMeans
from threadpoolctl import threadpool_limits as _joint_threadpool_limits
_joint_ROOT = _joint_Path(__file__).resolve().parents[2]
_joint_DATA = _joint_ROOT / 'OIBC_2026_DATA' / 'handover 2' / '01_participant_dataset'
_joint_CAP_MIN = 20000.0
_joint_SCENARIO_COUNT = 129
_joint_SCENARIO_SEED = 20261009
_joint_TIME_CHUNK = 48
_joint_MIN_PAIR_OVERLAP = 200
_joint_PRIOR_EFFECTIVE_HOURS = 800.0
_joint_LEVELS = _joint_np.array([0.05, 0.2, 0.5, 0.8, 0.95])
_joint_QUANTILE_TAILS = 'linear_extrapolation_to_0_1'
_joint_CONTEXT_COLUMNS = ('a_cloud17_mean', 'a_cloud17_spatial_std', 'b_cloud17_mean', 'b_cloud17_spatial_std', 'provider_cloud17_abs_difference', 'a_cloud_revision17_minus10', 'b_cloud_revision17_minus10', 'a_targetday_cloud17_mean', 'b_targetday_cloud17_mean')
_joint_COMPONENT_NAMES = ('global', 'station_a', 'station_b', 'distance100km_rbf')

def _joint_stamp(value):
    value = _joint_pd.Timestamp(value)
    return value.tz_localize('Asia/Seoul') if value.tzinfo is None else value.tz_convert('Asia/Seoul')

def _joint_times(values):
    return _joint_pd.DatetimeIndex(_joint_pd.to_datetime(values, utc=True)).tz_convert('Asia/Seoul')

def _joint_ns(values):
    values = _joint_np.asarray(values)
    if _joint_np.issubdtype(values.dtype, _joint_np.integer):
        return values.astype(_joint_np.int64, copy=False)
    return _joint_times(values).as_unit('ns').asi8

def _joint_smp(path):
    frame = _joint_pd.read_csv(path)
    frame['ts_str'] = frame.ts
    frame['ts'] = _joint_times(frame.ts)
    if 'k' not in frame:
        frame['k'] = _joint_np.where(frame.ts.dt.hour.between(11, 15), 3.0, 1.0)
    return frame.set_index('ts')
def _joint_axis(path):
    """시각 축만 읽는다 (평가 기간 smp.csv 의 값 열은 읽지 않는다)."""
    frame = _joint_pd.read_csv(path, usecols=['ts'])
    frame['ts_str'] = frame.ts
    frame['ts'] = _joint_times(frame.ts)
    return frame.set_index('ts')
_joint_SMP_TEST = _joint_axis(_joint_DATA / 'smp.csv')          # 평가 기간: 시각 축만
_joint_SMP = _joint_smp(_joint_DATA / 'train' / 'smp.csv')      # 정산 가격은 학습 기간 값만
_joint_SITES = _joint_pd.read_csv(_joint_DATA / 'sites.csv').set_index('site_id')

def _joint_balance_cost(sign, cap, station):
    total = cap.sum()
    cost = 4 * (_joint_np.dot(sign, cap) / total) ** 2
    for codes in station:
        totals = _joint_np.bincount(codes, weights=cap)
        difference = _joint_np.bincount(codes, weights=sign * cap, minlength=len(totals))
        cost += _joint_np.sum(difference ** 2 / totals) / total
    return float(cost)

def _joint_compose(val, val_pred):
    """발전소 정보로 고정 배정을 만들고 두 집합의 용량을 각각 20MW 이상으로 맞춘다."""
    frame = _joint_SITES.sort_index()
    cap = frame.capacity_kw.to_numpy(dtype=float)
    station = []
    for column in ('wa_station', 'wb_station'):
        values = frame[column].astype(object).where(frame[column].notna(), 'missing_' + frame.index.astype(str))
        station.append(_joint_pd.factorize(values, sort=True)[0])
    sign = _joint_np.zeros(len(frame), dtype=_joint_np.int8)
    for i in _joint_np.argsort(-cap, kind='stable'):
        sign[i] = 1
        positive = _joint_balance_cost(sign, cap, station)
        sign[i] = -1
        negative = _joint_balance_cost(sign, cap, station)
        sign[i] = 1 if positive <= negative else -1
    for _ in range(len(frame)):
        first = cap[sign == 1].sum()
        second = cap.sum() - first
        if min(first, second) >= _joint_CAP_MIN - 1e-08:
            break
        small = 1 if first < second else -1
        donors = _joint_np.flatnonzero((sign != small) & (cap <= max(first, second) - _joint_CAP_MIN + 1e-08))
        moved = donors[_joint_np.argmin(_joint_np.abs(cap[donors] - abs(first - second) / 2))]
        sign[moved] *= -1
    return _joint_pd.Series(_joint_np.where(sign == 1, 'G1', 'G2'), index=frame.index, name='group')
_joint_FIXED_GROUPS = _joint_compose(None, None)

def _joint_codes(groups, site_ids):
    if isinstance(groups, _joint_pd.Series):
        values = groups.reindex(_joint_np.asarray(site_ids).astype(str)).to_numpy()
    elif isinstance(groups, dict):
        values = _joint_np.asarray([groups[str(site)] for site in site_ids])
    else:
        values = _joint_np.asarray(groups)
    return _joint_np.where(values == 'G1', 0, _joint_np.where(values == 'G2', 1, values)).astype(_joint_np.int8)

def _joint_lookup(pack, times):
    axis = _joint_np.asarray(pack['times_ns'], dtype=_joint_np.int64).reshape(-1)
    times = _joint_ns(times)
    indices = _joint_np.searchsorted(axis, times)
    if _joint_np.any(indices >= len(axis)) or not _joint_np.array_equal(axis[_joint_np.minimum(indices, len(axis) - 1)], times):
        raise ValueError('Requested timestamps are absent from the pack')
    return (indices // 24, indices % 24)

def _joint_weighted_mean(values, cap):
    mask = _joint_np.isfinite(values)
    weights = mask * cap[None, :, None]
    numerator = (_joint_np.where(mask, values, 0.0) * cap[None, :, None]).sum(axis=1)
    denominator = weights.sum(axis=1)
    return _joint_np.divide(numerator, denominator, out=_joint_np.full_like(numerator, _joint_np.nan), where=denominator > 0)

def _joint_weather_context(pack, times):
    """같은 대상일의 10·17시 예보를 설비용량 가중 집계해 아홉 상태 변수를 만든다. 실적·실측은 쓰지 않는다."""
    day, slot = _joint_lookup(pack, times)
    chosen, inverse = _joint_np.unique(day, return_inverse=True)
    cap = _joint_np.asarray(pack['capacities'], dtype=float)
    manifest = pack.get('manifest', {})
    a_column = list(manifest.get('a_channels', ['wa_cloud'])).index('wa_cloud')
    b_column = list(manifest.get('b_channels', ['unused'] * 20 + ['wb_cloud'])).index('wb_cloud')
    rounds = list(manifest.get('rounds', [10, 17]))
    morning, evening = (rounds.index(10), rounds.index(17))
    cloud = {}
    for provider, column in (('a', a_column), ('b', b_column)):
        stations = _joint_np.asarray(pack['station_' + provider + '_index'], dtype=int)
        raw = _joint_np.asarray(pack[provider + '_forecast'])
        cloud[provider] = (raw[chosen, :, morning, :, column][:, stations, :], raw[chosen, :, evening, :, column][:, stations, :])
    means, deviations, revisions, day_mean = ({}, {}, {}, {})
    for provider in ('a', 'b'):
        earlier, later = cloud[provider]
        means[provider] = _joint_weighted_mean(later, cap)
        deviations[provider] = _joint_np.sqrt(_joint_np.maximum(_joint_weighted_mean((later - means[provider][:, None, :]) ** 2, cap), 0.0))
        revisions[provider] = _joint_weighted_mean(later - earlier, cap)
        with _joint_warnings.catch_warnings():
            _joint_warnings.simplefilter('ignore', RuntimeWarning)
            day_mean[provider] = _joint_np.nanmean(means[provider], axis=1)
    disagreement = _joint_weighted_mean(_joint_np.abs(cloud['a'][1] - cloud['b'][1]), cap)
    fields = (means['a'], deviations['a'], means['b'], deviations['b'], disagreement, revisions['a'], revisions['b'], _joint_np.broadcast_to(day_mean['a'][:, None], means['a'].shape), _joint_np.broadcast_to(day_mean['b'][:, None], means['b'].shape))
    return _joint_np.stack(fields, axis=-1)[inverse, slot].astype(_joint_np.float64)

def _joint_gate(context, law):
    context = _joint_np.asarray(context, dtype=float)
    context = _joint_np.where(_joint_np.isfinite(context), context, _joint_np.asarray(law['context_fill']))
    standardized = (context - _joint_np.asarray(law['context_mean'])) / _joint_np.asarray(law['context_scale'])
    distances = ((standardized[:, None, :] - _joint_np.asarray(law['context_centers'])[None, :, :]) ** 2).sum(axis=2)
    return _joint_softmax(-distances / (2 * float(law['gate_temperature'])), axis=1)

def _joint_membership(pack, times, law, context=None, context_columns=None):
    """적합 때와 같은 예보 열로 상태별 확률을 계산한다."""
    if list(law['context_columns']) != list(_joint_CONTEXT_COLUMNS):
        raise ValueError('The law uses a different forecast context definition')
    if context is None:
        context = _joint_weather_context(pack, times)
    elif list(context_columns or ()) != list(_joint_CONTEXT_COLUMNS):
        raise ValueError('Context overrides must name the exact fitted forecast columns')
    if _joint_np.asarray(context).shape != (len(times), len(_joint_CONTEXT_COLUMNS)):
        raise ValueError('Forecast context shape does not match the timestamp axis')
    return _joint_gate(context, law)

def _joint_quantile_policy(metadata):
    """분위수 학습량이 해당 예측 구간의 정답으로 선택되지 않았는지 확인한다."""
    if metadata.get('quantile_tails', _joint_QUANTILE_TAILS) != _joint_QUANTILE_TAILS:
        raise ValueError('Quantile tails must use the same fixed linear extrapolation')
    source_origin = _joint_stamp(metadata['fit_origin'])
    if metadata.get('quantile_policy_frozen') is True:
        policy_origin = _joint_stamp(metadata['policy_fit_origin'])
        epochs = metadata.get('quantile_epochs')
        if metadata.get('epoch_selected_on_prediction_target') is not False or not isinstance(epochs, (int, _joint_np.integer)) or epochs < 1 or (policy_origin > source_origin):
            raise ValueError('Quantile epochs must be fixed before the source prediction origin')
        return {'kind': 'fixed_epochs', 'epochs': int(epochs)}
    iterations = metadata.get('quantile_iterations', metadata.get('iterations'))
    if iterations == 250 and metadata.get('quantile_iteration_selection') is False:
        return {'kind': 'legacy_fixed_iterations', 'iterations': 250}
    raise ValueError('OOF dependence requires an explicit frozen quantile policy')

def _joint_extended_quantiles(values, levels):
    values = _joint_np.sort(_joint_np.maximum(_joint_np.asarray(values, dtype=float), 0.0), axis=-1)
    lower = _joint_np.maximum(0.0, values[..., 0] - levels[0] * (values[..., 1] - values[..., 0]) / (levels[1] - levels[0]))
    upper = values[..., -1] + (1 - levels[-1]) * (values[..., -1] - values[..., -2]) / (levels[-1] - levels[-2])
    return (_joint_np.concatenate((lower[..., None], values, upper[..., None]), axis=-1), _joint_np.r_[0.0, levels, 1.0])

def _joint_pit(actual, quantiles, levels):
    nodes, probabilities = _joint_extended_quantiles(quantiles, levels)
    result = _joint_np.zeros(actual.shape, dtype=float)
    for index in range(len(probabilities) - 1):
        lower, upper = (nodes[..., index], nodes[..., index + 1])
        chosen = (actual >= lower) & (actual < upper)
        fraction = _joint_np.divide(actual - lower, upper - lower, out=_joint_np.zeros_like(actual), where=upper > lower)
        result[chosen] = (probabilities[index] + (probabilities[index + 1] - probabilities[index]) * fraction)[chosen]
    result[actual >= nodes[..., -1]] = 1.0
    tied = (nodes == actual[..., None]).sum(axis=-1) > 1
    if tied.any():
        matching = nodes == actual[..., None]
        lower = _joint_np.min(_joint_np.where(matching, probabilities, _joint_np.inf), axis=-1)
        upper = _joint_np.max(_joint_np.where(matching, probabilities, -_joint_np.inf), axis=-1)
        random = _joint_np.random.default_rng(_joint_SCENARIO_SEED).uniform(size=int(tied.sum()))
        result[tied] = lower[tied] + random * (upper[tied] - lower[tied])
    return _joint_np.clip(result, 0.01, 0.99)

def _joint_masked_correlation(normal, mask, weight):
    """쌍별 유효 관측으로 평균·분산을 구한다. 미관측 실적은 표본에 포함하지 않는다."""
    valid = mask.astype(float)
    observed = _joint_np.where(mask, normal, 0.0)
    weighted = valid * _joint_np.asarray(weight)[:, None]
    overlap = weighted.T @ valid
    squared_weight = (valid * (_joint_np.asarray(weight) ** 2)[:, None]).T @ valid
    effective = _joint_np.divide(overlap ** 2, squared_weight, out=_joint_np.zeros_like(overlap), where=squared_weight > 0)
    pair_sum = weighted.T @ observed
    pair_square = weighted.T @ (observed * observed)
    mean = _joint_np.divide(pair_sum, overlap, out=_joint_np.zeros_like(overlap), where=overlap > 0)
    second = _joint_np.divide(pair_square, overlap, out=_joint_np.zeros_like(overlap), where=overlap > 0)
    variance = _joint_np.maximum(second - mean * mean, 0.0)
    product = (observed * _joint_np.asarray(weight)[:, None]).T @ observed
    covariance = _joint_np.divide(product, overlap, out=_joint_np.zeros_like(overlap), where=overlap > 0) - mean * mean.T
    scale = _joint_np.sqrt(variance * variance.T)
    correlation = _joint_np.divide(covariance, scale, out=_joint_np.zeros_like(overlap), where=scale > 1e-10)
    return (_joint_np.clip(correlation, -1.0, 1.0), effective)

def _joint_components(pack):
    a, b = (_joint_np.asarray(pack['station_a_index']), _joint_np.asarray(pack['station_b_index']))
    latitude, longitude = _joint_np.deg2rad(_joint_np.asarray(pack['site_static'])[:, :2].astype(float)).T
    xyz = 6371 * _joint_np.column_stack((_joint_np.cos(latitude) * _joint_np.cos(longitude), _joint_np.cos(latitude) * _joint_np.sin(longitude), _joint_np.sin(latitude)))
    distance_square = ((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(axis=2)
    return _joint_np.stack((_joint_np.ones_like(distance_square), (a[:, None] == a[None, :]).astype(float), (b[:, None] == b[None, :]).astype(float), _joint_np.exp(-distance_square / (2 * 100.0 ** 2))), axis=-1)

def _joint_coefficients(components, correlation, effective, prior):
    first, second = _joint_np.triu_indices(len(correlation), 1)
    reliable = effective[first, second] >= _joint_MIN_PAIR_OVERLAP
    design = components[first[reliable], second[reliable]]
    target = correlation[first[reliable], second[reliable]]
    weight = _joint_np.sqrt(effective[first[reliable], second[reliable]] / max(float(effective.max()), 1.0))
    coefficients, _ = _joint_nnls(_joint_np.vstack((design * weight[:, None], _joint_np.eye(4))), _joint_np.r_[target * weight, _joint_np.asarray(prior)])
    if coefficients.sum() > 0.98:
        coefficients *= 0.98 / coefficients.sum()
    error = float(_joint_np.sqrt(_joint_np.mean((design @ coefficients - target) ** 2))) if len(target) else None
    return (coefficients, int(reliable.sum()), error)

def _joint_factor(components, coefficients, rank):
    matrix = _joint_np.einsum('ijk,k->ij', components, coefficients)
    values, vectors = _joint_np.linalg.eigh(matrix)
    selected = _joint_np.argsort(values)[-rank:]
    loading = vectors[:, selected] * _joint_np.sqrt(_joint_np.maximum(values[selected], 0.0))
    noise = _joint_np.sqrt(_joint_np.maximum(1.0 - (loading * loading).sum(axis=1), 0.02))
    scale = _joint_np.sqrt((loading * loading).sum(axis=1) + noise * noise)
    return (loading / scale[:, None], noise / scale)

def _joint_fit_dependence(pack, oof_bundle, fit_origin, rank=8, regimes=3):
    """과거 OOF 확률 잔차에서 예보 상태별 양의 분산 성분을 적합한다.
    유효 관측 200시간 이상인 쌍을 쓰고, 작은 상태는 전체 과거 성분으로 축소해 발전소별 분산을 1로 맞춘다."""
    origin = _joint_stamp(fit_origin)
    metadata = oof_bundle.get('metadata', oof_bundle.get('meta', {}))
    source_origin = _joint_stamp(metadata['fit_origin'])
    policy = _joint_quantile_policy(metadata)
    for key in ('generation_label_max_ts', 'label_max_ts', 'selection_end'):
        if metadata.get(key) is not None and _joint_stamp(metadata[key]) > source_origin:
            raise ValueError('Source predictions used labels after their fit origin')
    sites = _joint_np.asarray(pack['site_ids']).astype(str)
    if not _joint_np.array_equal(sites, _joint_np.asarray(oof_bundle['site_ids']).astype(str)):
        raise ValueError('OOF predictions must use the exact pack site axis')
    if not _joint_np.array_equal(_joint_np.asarray(pack['capacities'], dtype=float), _joint_np.asarray(oof_bundle['cap_kw'], dtype=float)):
        raise ValueError('OOF predictions must use the provided capacities')
    pack_hash = pack.get('manifest', {}).get('pack_sha256')
    source_pack_hash = metadata.get('pack_sha256', metadata.get('manifest', {}).get('pack_sha256'))
    if pack_hash is not None and source_pack_hash != pack_hash:
        raise ValueError('OOF prediction and pack provenance differ')
    all_times = _joint_ns(oof_bundle['ts'])
    if len(_joint_np.unique(all_times)) != len(all_times):
        raise ValueError('OOF timestamps must be unique')
    keep = (all_times > source_origin.value) & (all_times <= origin.value)
    times = all_times[keep]
    if not len(times):
        raise ValueError('No pure OOF timestamps precede the calibration origin')
    day, slot = _joint_lookup(pack, times)
    actual = _joint_np.asarray(pack['target_cf'])[day, :, slot]
    quantiles = _joint_np.asarray(oof_bundle.get('quantile_cf', oof_bundle.get('quantiles_cf')))[keep]
    levels = _joint_np.asarray(oof_bundle['quantile_levels'], dtype=float)
    if quantiles.shape != actual.shape + (5,) or not _joint_np.array_equal(levels, _joint_LEVELS) or (not _joint_np.isfinite(quantiles).all()):
        raise ValueError('Dependence requires finite five-node quantiles on matching axes')
    mask = _joint_np.isfinite(actual) & (_joint_np.asarray(pack['geometry'])[day, :, slot, 5] > 0)
    if not mask.any():
        raise ValueError('OOF calibration has no observed daylight labels')
    context = _joint_weather_context(pack, times)
    with _joint_warnings.catch_warnings():
        _joint_warnings.simplefilter('ignore', RuntimeWarning)
        fill = _joint_np.nanmedian(context, axis=0)
    fill = _joint_np.where(_joint_np.isfinite(fill), fill, 0.0)
    filled = _joint_np.where(_joint_np.isfinite(context), context, fill)
    mean, scale = (filled.mean(axis=0), filled.std(axis=0))
    scale = _joint_np.where(scale > 1e-06, scale, 1.0)
    standardized = (filled - mean) / scale
    regime_count = min(int(regimes), len(_joint_np.unique(standardized, axis=0)))
    if regime_count < 1 or rank < 1:
        raise ValueError('Regimes and rank must be positive')
    with _joint_threadpool_limits(limits=1):
        clustering = _joint_KMeans(n_clusters=regime_count, n_init=10, random_state=_joint_SCENARIO_SEED).fit(standardized)
        centers = clustering.cluster_centers_
        distances = ((standardized[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        temperature = max(float(_joint_np.median(distances.min(axis=1))), 0.25)
        law = {'context_columns': list(_joint_CONTEXT_COLUMNS), 'context_fill': fill.tolist(), 'context_mean': mean.tolist(), 'context_scale': scale.tolist(), 'context_centers': centers.tolist(), 'gate_temperature': temperature}
        gate = _joint_gate(context, law)
        normal = _joint_ndtri(_joint_pit(actual, quantiles, levels))
        components = _joint_components(pack)
        shared_correlation, shared_effective = _joint_masked_correlation(normal, mask, _joint_np.ones(len(times)))
        shared_coefficients, shared_pairs, shared_error = _joint_coefficients(components, shared_correlation, shared_effective, _joint_np.array([0.08, 0.12, 0.12, 0.3]))
        shared_loading, shared_noise = _joint_factor(components, shared_coefficients, min(int(rank), len(sites)))
        loading, noise, coefficients, diagnostics = ([], [], [], [])
        observed_time = mask.any(axis=1)
        for regime in range(regime_count):
            weight = gate[:, regime]
            correlation, effective = _joint_masked_correlation(normal, mask, weight)
            fitted, pairs, error = _joint_coefficients(components, correlation, effective, shared_coefficients)
            observed_weight = weight[observed_time]
            effective_hours = float(observed_weight.sum() ** 2 / max(float((observed_weight ** 2).sum()), 1e-12))
            shrink = effective_hours / (effective_hours + _joint_PRIOR_EFFECTIVE_HOURS) if pairs else 0.0
            coefficient = shrink * fitted + (1 - shrink) * shared_coefficients
            factor, independent = _joint_factor(components, coefficient, min(int(rank), len(sites)))
            loading.append(factor)
            noise.append(independent)
            coefficients.append(coefficient.tolist())
            diagnostics.append({'regime': regime, 'gate_mass_hours': float(weight.sum()), 'effective_observed_hours': effective_hours, 'reliable_pairs': pairs, 'regime_retention': shrink, 'pair_fit_rmse': error})
    label_max = _joint_times(times[mask.any(axis=1)]).max()
    law.update({'loading': _joint_np.stack(loading), 'noise': _joint_np.stack(noise), 'shared_loading': shared_loading, 'shared_noise': shared_noise, 'site_ids': sites.tolist(), 'fit_origin': origin.isoformat(), 'generation_label_max_ts': label_max.isoformat(), 'oof_prediction_fit_origin': source_origin.isoformat(), 'oof_first_ts': _joint_times(times).min().isoformat(), 'oof_last_ts': _joint_times(times).max().isoformat(), 'oof_rows': len(times), 'oof_observed_labels': int(mask.sum()), 'context_fit_last_ts': _joint_times(times).max().isoformat(), 'source_quantile_policy': policy, 'quantile_levels': levels.tolist(), 'quantile_tails': _joint_QUANTILE_TAILS, 'rank': min(int(rank), len(sites)), 'regimes': regime_count, 'requested_regimes': int(regimes), 'variance_components': shared_coefficients.tolist(), 'regime_variance_components': coefficients, 'component_names': list(_joint_COMPONENT_NAMES), 'observed_pair_min_overlap': _joint_MIN_PAIR_OVERLAP, 'prior_effective_hours': _joint_PRIOR_EFFECTIVE_HOURS, 'shared_reliable_pairs': shared_pairs, 'shared_pair_fit_rmse': shared_error, 'regime_diagnostics': diagnostics, 'forecast_conditional_correlation': True, 'margins_are_forecast_conditional': True, 'marginal_normal_variance': 1.0, 'unobserved_targets_imputed': False, 'negative_covariance_components': False, 'source_sha256': _joint_hashlib.sha256(_joint_Path(__file__).read_bytes()).hexdigest(), 'oof_source_sha256': metadata.get('source_sha256', metadata.get('source_hash')), 'pack_sha256': pack_hash})
    return law

def _joint_scenario_generator(quantiles, times, law, gate, levels=_joint_LEVELS):
    """상태를 시나리오별로 공유하고 대칭 난수를 사용하여 같은 주변 분위수를 유지한다."""
    nodes, probabilities = _joint_extended_quantiles(quantiles, _joint_np.asarray(levels, dtype=float))
    times = _joint_ns(times)
    loading, noise = (_joint_np.asarray(law['loading']), _joint_np.asarray(law['noise']))
    gate = _joint_np.asarray(gate, dtype=float)
    sites, rank = (nodes.shape[1], loading.shape[2])
    if gate.shape != (len(times), len(loading)) or loading.shape[1] != sites:
        raise ValueError('Regime factors and gate must match the quantile axes')
    scale = _joint_np.sqrt((loading * loading).sum(axis=2) + noise * noise)

    def generate(seed, count, time_indices=None):
        indices = _joint_np.arange(len(times)) if time_indices is None else _joint_np.asarray(time_indices, dtype=int)
        output = _joint_np.empty((len(indices), count, sites), dtype=_joint_np.float32)
        for j, index in enumerate(indices):
            hour = int(times[index] // 3600000000000)
            random = _joint_np.random.default_rng(_joint_np.random.SeedSequence([int(seed), hour % 2 ** 32, hour // 2 ** 32]))
            half = count // 2
            selected = random.choice(len(loading), size=half, p=gate[index])
            standard = random.standard_normal((half, rank + sites))
            normal = _joint_np.empty((half, sites), dtype=float)
            for regime in _joint_np.unique(selected):
                choose = selected == regime
                normal[choose] = (standard[choose, :rank] @ loading[regime].T + standard[choose, rank:] * noise[regime]) / scale[regime]
            paired = _joint_np.concatenate((normal, -normal), axis=0)
            if count % 2:
                paired = _joint_np.concatenate((paired, _joint_np.zeros((1, sites))), axis=0)
            uniform = _joint_ndtr(paired)
            interval = _joint_np.clip(_joint_np.searchsorted(probabilities, uniform, side='right') - 1, 0, len(probabilities) - 2)
            site_axis = _joint_np.arange(sites)[None, :]
            lower = nodes[index][site_axis, interval]
            upper = nodes[index][site_axis, interval + 1]
            fraction = (uniform - probabilities[interval]) / (probabilities[interval + 1] - probabilities[interval])
            output[j] = _joint_np.maximum(lower + (upper - lower) * fraction, 0.0)
        return output
    return generate

def _joint_attach_dependence(bundle, pack, law, conditional=True):
    """동일한 분위수에 상태별 상관 또는 전체 과거의 고정 상관을 연결한다."""
    metadata = dict(bundle.get('metadata', bundle.get('meta', {})))
    policy = _joint_quantile_policy(metadata)
    if law['quantile_tails'] != _joint_QUANTILE_TAILS:
        raise ValueError('Applied quantile tails differ from the fitted law')
    if policy != law['source_quantile_policy'] or _joint_stamp(law['fit_origin']) > _joint_stamp(metadata['fit_origin']):
        raise ValueError('Applied quantile policy or forecast origin differs from calibration')
    if not _joint_np.array_equal(_joint_np.asarray(bundle['site_ids']).astype(str), _joint_np.asarray(law['site_ids'])):
        raise ValueError('Applied site axis differs from the fitted law')
    quantiles = bundle.get('quantile_cf', bundle.get('quantiles_cf'))
    if quantiles is None or not _joint_np.isfinite(quantiles).all():
        raise ValueError('Applied quantiles must be finite')
    if conditional:
        gate = _joint_membership(pack, bundle['ts'], law)
        scenario_law = law
    else:
        gate = _joint_np.ones((len(bundle['ts']), 1))
        scenario_law = {**law, 'loading': _joint_np.asarray(law['shared_loading'])[None, :, :], 'noise': _joint_np.asarray(law['shared_noise'])[None, :]}
    attached = dict(bundle)
    for key in ('group_prediction_kwh', 'group_prediction_mask', 'group_codes', 'score_mask'):
        attached.pop(key, None)
    attached['group_query'] = None
    attached['generate_scenarios'] = _joint_scenario_generator(quantiles, bundle['ts'], scenario_law, gate, bundle['quantile_levels'])
    attached['regime_membership'] = gate
    metadata.update({'dependence_fit_origin': law['fit_origin'], 'dependence_generation_label_max_ts': law['generation_label_max_ts'], 'forecast_conditional_correlation': bool(conditional), 'dependence_mode': 'forecast_regime' if conditional else 'shared_static', 'scenario_kind': 'forecast_regime_gaussian_copula' if conditional else 'shared_static_gaussian_copula', 'quantile_tails': _joint_QUANTILE_TAILS, 'regime_set_source_sha256': law['source_sha256'], 'dependence_context_columns': law['context_columns'], 'dependence_context_used': bool(conditional), 'dependence_source_quantile_policy': law['source_quantile_policy']})
    attached['metadata'] = metadata
    return attached

def _joint_predict_groups(bundle, groups, site_mask=None, time_indices=None, count=_joint_SCENARIO_COUNT, seed=_joint_SCENARIO_SEED):
    """관측 대상과 같은 발전소만 시나리오에서 합산하여 집합 중앙값을 반환한다."""
    point = _joint_np.asarray(bundle['point_cf'])
    cap = _joint_np.asarray(bundle['cap_kw'], dtype=float)
    codes = _joint_codes(groups, bundle['site_ids'])
    indices = _joint_np.arange(len(point)) if time_indices is None else _joint_np.asarray(time_indices, dtype=int)
    mask = _joint_np.ones((len(indices), len(cap)), dtype=bool) if site_mask is None else _joint_np.asarray(site_mask, dtype=bool)
    if mask.shape != (len(indices), len(cap)):
        raise ValueError('Subset membership must match requested time/site axes')
    frozen = bundle.get('group_prediction_kwh')
    if frozen is not None:
        saved_codes = _joint_codes(bundle['group_codes'], bundle['site_ids'])
        saved_mask = bundle.get('group_prediction_mask', bundle.get('score_mask'))
        same_mask = mask.all() if saved_mask is None else _joint_np.array_equal(_joint_np.asarray(saved_mask)[indices], mask)
        if _joint_np.array_equal(codes, saved_codes) and same_mask:
            return _joint_np.asarray(frozen, dtype=float)[indices]
        if not callable(bundle.get('group_query')) and (not callable(bundle.get('generate_scenarios'))):
            raise ValueError('Frozen predictions cannot score a different subset or partition')
    query, factory = (bundle.get('group_query'), bundle.get('generate_scenarios'))
    result = _joint_np.zeros((len(indices), 2), dtype=float)
    for start in range(0, len(indices), _joint_TIME_CHUNK):
        stop = min(start + _joint_TIME_CHUNK, len(indices))
        chosen, members = (indices[start:stop], mask[start:stop])
        if callable(query):
            values = _joint_np.array(query(codes, site_mask=members, time_indices=chosen), dtype=float, copy=True)
        elif callable(factory):
            draws = _joint_np.asarray(factory(seed=seed, count=count, time_indices=chosen))
            if draws.shape != (len(chosen), count, len(cap)):
                raise ValueError('Scenario factory must return time-by-draw-by-site CF')
            energy = _joint_np.maximum(draws, 0.0) * cap[None, None, :] * members[:, None, :]
            sums = _joint_np.stack([energy[:, :, codes == group].sum(axis=2) for group in (0, 1)], axis=2)
            values = _joint_np.quantile(sums, 0.5, axis=1)
        else:
            energy = _joint_np.maximum(point[chosen], 0.0) * cap * members
            values = _joint_np.stack([energy[:, codes == group].sum(axis=1) for group in (0, 1)], axis=1)
        if values.shape != (len(chosen), 2) or not _joint_np.isfinite(values).all():
            raise ValueError('Group predictions must be finite time-by-two kWh')
        for group in (0, 1):
            values[~members[:, codes == group].any(axis=1), group] = 0.0
        result[start:stop] = _joint_np.maximum(values, 0.0)
    return result


import hashlib
import json
from pathlib import Path
import gc
import itertools
import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT/'modules/individual_prediction/cache/forecast_aifs'
REUSE = CACHE
HGB_SHARED = ()
SNOW_COLUMNS = ('snc_wa', 'snc_wa_nn8', 'snc_wb', 'snc_wb_nn8')   # 전처리 계약에 snow_columns 가 없을 때의 눈 덮임 열
SNOW_GATE = 0.01            # 눈 덮임 지수 최댓값이 이보다 큰 행만 눈 덮임 HGB
ALT_TREES = 600             # ens600 계열 H 구성원 트리 수 (고정)
CLOUD2_LAMBDA = 0.5         # 결합 뒤 2차 구름 고도 보정 줄임
PLAIN_TREES = None         # E1·E3 의 H 구성원 트리 수 (None = 운영 선택)
FIXED_TREES = None          # _hgb 가 읽는 고정 트리 수 (None = 내부 검증 해 선택)
NEURAL_SHARED = ()
SEEDS = (0, 1, 2, 3)        # seed 평균 판의 신경망 seed (seed 0 판은 seed 0)
SHAPE_MU = 0.3              # 최종 시간 모양에서 모양 HGB 몫
SHAPE_TREES = 600
SHAPE_CS_MIN = 0.02         # 청천 칸 기준 (청천 정규화 값)
SHAPE_DAY_MIN = 0.05        # 학습에 쓰는 하루 맑음 Σcf/Σcs 하한
SHAPE_KEYS = ('cloud', 'uv', 'precip', 'rain', 'humid', 'rel_hum', 'temp', 'ceiling', 'vis')
SITEDAY_COLUMNS = ('am_wb_tamp_nn8', 'ta_wa_nn8', 'ta_wb_nn8', 'sh_wa_rise_sd_nn8')   # 신경망 날 입력 (순서 = 체크포인트 입력 순서)
SITEDAY_INNER = ('ta_wa_nn8', 'ta_wb_nn8', 'sh_wa_rise_sd_nn8')                       # 내부·보정 적합에는 inner_ 판 (am_* 은 적합 상수 없음 → 한 판)
NEURAL_EPOCHS = 48
NEURAL_SCHEDULE = 'cosine_warm'
NEURAL_VIEW = 'AB2'
FULL_EPOCHS = 20
# 신경망 구성원: 이름 → (캐시 폴더, Perceiver 판독[None=없음·'hour'·'day'], 날 입력 여부). 모두 이력 있는 발전소용 장기판, 새 발전소는 neural_full.
MEMBERS = {'A': ('neural_ab2', None, False), 'P': ('neural_p2', 'hour', False), 'D': ('neural_pday', 'day', False),
           'As': ('neural_ab2sd', None, True), 'Ps': ('neural_p2sd', 'hour', True), 'Ds': ('neural_pdaysd', 'day', True)}
ORDER = ('A', 'P', 'D', 'As', 'Ps', 'Ds', 'H', 'G', 'G2')   # G·G2는 집합 HGB이며 G2는 제공사 A 열을 제외한다

G_ENABLED = True
G_PARAMS = dict(loss='squared_error', max_iter=1200, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=1.0)
G_STATE = {}             # 행 집합 열쇠 → 조회 함수
G_ACTIVE = None
G2_PARAMS = dict(loss='squared_error', max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)   # 두 번째 G 의 HGB 설정 (제곱오차; 제공사 A 열은 G2_DROP 으로 뺀다)
G2_DROP = ('wa_', 'ctx_a', 'rk_a', 'ta_wa', 'ph_wa', 'sh_wa', '_cA', 'dcloud_A')
G2_STATE = {}
G2_ACTIVE = None


def _gm_key(rows):
    return (len(rows), int(pd.DatetimeIndex(rows.ts).min().value), int(pd.DatetimeIndex(rows.ts).max().value))


def _gm_prepare(tr, ev, val, vcut):
    """G 학습 (안쪽: ts<vcut 행 → val, 바깥: tr 전체 → ev) 과 조회 함수 등록. 모델은 origin 캐시에 저장."""
    import importlib
    import joblib
    gm = importlib.import_module('modules.individual_prediction.group_member')
    contract = tr.attrs['strict_context']
    var = contract.get('gfs_variant_columns') or {}
    extra = [c for g in _GM_SETS for k in g for c in var.get(k, ())]
    sub = dict(contract, base_numeric_columns=list(contract['base_numeric_columns']) + [c for c in dict.fromkeys(extra) if c not in contract['base_numeric_columns']])
    settings = _boost_settings()
    sites_meta = pd.read_csv(ROOT / 'OIBC_2026_DATA' / 'handover 2' / '01_participant_dataset' / 'sites.csv').set_index('site_id')
    smp = (_joint_SMP.smp * _joint_SMP.k)

    def price_k(ts_ns):
        v = smp.reindex(pd.to_datetime(np.asarray(ts_ns), utc=True)).to_numpy(dtype=float)
        return np.where(np.isfinite(v), v, np.nanmedian(v))

    def frame_of(rows, inner, drop=()):
        x, _, _ = _boost_feature_frame(rows, sub, settings, inner)
        x = x.select_dtypes(include=[np.number])
        if drop:
            x = x.loc[:, [c for c in x.columns if not any(t in c for t in drop)]]
        return gm.Frame(rows, x, inner, sites_meta)

    for fold, rows_fit, rows_pred, inner in (('inner', tr.loc[tr.ts < _nn_stamp(vcut)], val, True), ('outer', tr, ev, False)):
        site_cap = rows_fit.groupby('site_id').cap.max()
        site_ids = site_cap.index.astype(str).to_numpy()
        cap = site_cap.to_numpy(dtype=float)
        for tag, params, drop, state in (('G', G_PARAMS, (), G_STATE), ('G2', G2_PARAMS, G2_DROP, G2_STATE)):
            fr_fit = frame_of(rows_fit, inner, drop)
            d = gm.digest(fr_fit, params)
            path = _origin_dir(tr.attrs['origin']) / 'gmodel' / f'{fold}_{d}.joblib'
            reuse = REUSE / path.parent.parent.name / 'gmodel' / path.name           # 읽기 전용 캐시 재사용
            if not path.exists() and reuse.exists():
                path = reuse
            if path.exists():
                fitted = joblib.load(path)
                print(f'[gmember] {tag} {fold} 재생 {d}', flush=True)
            else:
                fitted = gm.fit(fr_fit, price_k, site_ids, cap, params=params)
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(fitted, path)
                print(f'[gmember] {tag} {fold} 학습 {fitted["n_rows"]:,} 행 × {fitted["n_feat"]} 열 → {d}', flush=True)
            del fr_fit
            state[_gm_key(rows_pred)] = _gm_query_fn(gm, fitted, frame_of(rows_pred, inner, drop))
    print(f'[gmember] 조회 등록 G {len(G_STATE)} · G2 {len(G2_STATE)}', flush=True)


FSM_A = 0.15            # 최종 날 합 보존 평활 이웃 가중


def _fsm_smooth(P, C, ts_ns, a, top=None):
    """집합 예측 P (칸, 2) 를 맑음 공간에서 같은 정산 날 (KST − 1시간) 1시간 이웃끼리 (a, 1−2a, a) 로 섞고 집합·날 합을 원래대로. C = 집합 청천, ts_ns = 시각 (오름차순).
    청천이 그 집합의 그날 최대의 2 % 이하인 칸은 그대로 두고 이웃으로도 쓰지 않는다. top = 칸마다의 그날 최대 (칸, 2); 없으면 넘어온 칸들에서 날마다 구한다."""
    P = np.asarray(P, float); C = np.asarray(C, float); ts_ns = np.asarray(ts_ns, dtype=np.int64)
    hour = 3_600_000_000_000
    day = (ts_ns + 8 * hour) // (24 * hour)
    if top is None:
        _, dinv = np.unique(day, return_inverse=True)
        dtop = np.zeros((dinv.max() + 1, C.shape[1])); np.maximum.at(dtop, dinv, np.nan_to_num(C))
        top = dtop[dinv]
    top = np.asarray(top, float)
    n = np.clip(C, 1e-6, None); lit = C > 0.02 * top
    link = ((ts_ns[1:] - ts_ns[:-1]) == hour)[:, None] & (day[1:] == day[:-1])[:, None] & lit[1:] & lit[:-1]
    k = P / n
    wu = np.vstack([np.zeros((1, 2), bool), link]) * a; wd = np.vstack([link, np.zeros((1, 2), bool)]) * a
    s = wu * np.vstack([k[:1], k[:-1]]) + wd * np.vstack([k[1:], k[-1:]]) + (1 - wu - wd) * k
    out = np.where(lit, s * n, P)
    _, inv = np.unique(day, return_inverse=True)
    for g in range(P.shape[1]):
        ratio = np.bincount(inv, P[:, g]) / np.maximum(np.bincount(inv, out[:, g]), 1e-9)
        out[:, g] = out[:, g] * ratio[inv]
    return out


def _fsm_apply(bundle, clear, a=None):
    """최종 집합 예측을 같은 정산일 안에서 평활하고 날 합을 보존한다.
    해 뜰·질 녘 제외 기준은 그날 전체 청천 에너지 최대로 정해 조회 묶음에 영향을 받지 않는다."""
    a = FSM_A if a is None else a
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).as_unit('ns').asi8
    cap = np.asarray(bundle['cap_kw'], float)
    base = bundle['group_query']
    clear0 = np.nan_to_num(clear) * cap
    _hour = 3_600_000_000_000
    _, axis_day = np.unique((axis + 8 * _hour) // (24 * _hour), return_inverse=True)     # 축의 칸마다 정산 날 번호

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = np.arange(len(axis)) if time_indices is None else np.asarray(time_indices, dtype=int)
        mask = np.ones((len(sel), len(cap)), bool) if site_mask is None else np.asarray(site_mask, bool)
        g = np.asarray(base(codes, site_mask=mask, time_indices=sel), float)
        if len(sel) == 0:
            return g
        e = np.where(mask, np.nan_to_num(clear[sel]), 0.) * cap
        c = np.stack([e[:, codes == q].sum(1) for q in (0, 1)], 1)
        cg = np.stack([clear0[:, codes == q].sum(1) for q in (0, 1)], 1)                 # 축 전체의 집합 청천 (칸, 2)
        dtop = np.zeros((axis_day.max() + 1, 2)); np.maximum.at(dtop, axis_day, cg)       # 날마다 집합 청천 최대
        top = dtop[axis_day[sel]]                                                         # 조회한 칸마다 그날의 최대
        order = np.argsort(sel, kind='stable')
        out = np.empty_like(g)
        out[order] = _fsm_smooth(g[order], c[order], axis[sel[order]], a, top[order])
        return out
    out = dict(bundle)
    out['group_query'] = group_query
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    return out


def _gm_query_smooth(fitted, frame, codes_of_site, row_site_index, mask_rows, selected_ts_ns):
    """집합 맑음 예측을 같은 정산일의 1시간 이웃끼리 (a, 1−2a, a)로 평활한다.
    청천이 조회에 든 그날 최댓값의 2% 이하인 칸은 제외한다."""
    gr = codes_of_site[row_site_index]
    T = frame.aggregate(gr, mask_rows)
    out = np.zeros((len(selected_ts_ns), 2))
    if len(T['X']) == 0:
        return out
    r = np.clip(fitted['model'].predict(T['X']), 0, 1.5)
    e, ts, g = np.asarray(T['csE'], float), np.asarray(T['ts'], dtype=np.int64), np.asarray(T['g'], dtype=int)
    order = np.lexsort((ts, g))
    sg, st, sr, se = g[order], ts[order], r[order], e[order]
    day = (st + 8 * 3_600_000_000_000) // (24 * 3_600_000_000_000)     # 정산 날 = (KST − 1시간) 의 날짜
    _, kinv = np.unique(sg.astype(np.int64) * 10_000_000 + (day - day.min()), return_inverse=True)     # (집합, 정산 날) 번호
    dtop = np.zeros(kinv.max() + 1); np.maximum.at(dtop, kinv, se)
    lit = se > 0.02 * dtop[kinv]
    link = (sg[1:] == sg[:-1]) & (st[1:] - st[:-1] == 3_600_000_000_000) & (day[1:] == day[:-1]) & lit[1:] & lit[:-1]
    a = SMOOTH_A
    wu = np.r_[False, link] * a; wd = np.r_[link, False] * a
    sm = wu * np.r_[sr[:1], sr[:-1]] + wd * np.r_[sr[1:], sr[-1:]] + (1 - wu - wd) * sr
    r2 = r.copy(); r2[order] = np.where(lit, sm, sr)
    pos = pd.Series(np.arange(len(selected_ts_ns)), index=selected_ts_ns)
    p = pos.reindex(ts).to_numpy()
    okp = np.isfinite(p)
    out[p[okp].astype(int), g[okp]] = (r2 * e)[okp]
    return out


def _gm_query_fn(gm, fitted, frame):
    memo = {}

    def q(ref, codes, mask, selected):
        key = id(ref)
        if key not in memo:
            axis = pd.DatetimeIndex(ref['ts']).as_unit('ns').asi8
            memo[key] = (pd.Index(ref['site_ids']).get_indexer(frame.site), np.searchsorted(axis, frame.ts_ns), axis)
        si, hi, axis = memo[key]
        selected = np.asarray(selected, dtype=int)
        pos = np.full(len(axis), -1)
        pos[selected] = np.arange(len(selected))
        hic = np.minimum(hi, len(axis) - 1)
        okr = (si >= 0) & (hi < len(axis)) & (axis[hic] == frame.ts_ns)
        p = np.where(okr, pos[hic], -1)
        use = p >= 0
        use[use] &= np.asarray(mask, dtype=bool)[p[use], si[use]]
        return _gm_query_smooth(fitted, frame, np.asarray(codes, dtype=int), si, use, axis[selected])
    return q

PROV_MEMBERS = ('full', 'A', 'B', 'AB2')
PROV_GRID = .1
THREADS = 3
LAST_RUN = None
SMOOTH_A = 0.3          # HGB 시간 평활 이웃 가중
# HGB 단조 제약 열 (이름이 입력 계약에 없으면 무시)
_MONO_CLOUD = ('r17_wa_cloud', 'r17_wb_cloud', 'r10_wa_cloud', 'r10_wb_cloud',
               'ctx_a_cloud_day_mean', 'ctx_b_cloud_day_mean', 'ctx_a_cloud_peak_mean', 'ctx_b_cloud_peak_mean',
               'ctx_a_neighbor_cloud_mean', 'ctx_b_neighbor_cloud_mean', 'ctx_a_global_cloud_mean', 'ctx_b_global_cloud_mean')
_MONO_PHYS = ('ghi_cA', 'poa_cA', 'phys_cA', 'ghi_cB', 'poa_cB', 'phys_cB', 'ghi_cAB', 'poa_cAB', 'phys_cAB',
              'ta_wa_nn8', 'ta_wb_nn8')
HGB_MODES = {'plain': ((), ()), 'mono': (_MONO_CLOUD, _MONO_PHYS),
             'monoNPh': (_MONO_CLOUD, tuple(c for c in _MONO_PHYS if not c.startswith('phys_')))}   # 모드: (감소 제약 열, 증가 제약 열)
MONO_DECREASING, MONO_INCREASING = (), ()   # 지금 학습·재생하는 모드의 제약 (_hgb_committee 가 바꾼다)


def _mono_cst(columns):
    return [(-1 if c in MONO_DECREASING else 1 if c in MONO_INCREASING else 0) for c in columns]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')


def _key(rows):
    return hashlib.sha256(pd.util.hash_pandas_object(rows[['site_id','ts']],index=False).to_numpy().tobytes()).hexdigest()


def _origin_dir(origin):
    return CACHE/_nn_stamp(origin).strftime('%Y%m%d')


def _load_response(attrs,prefix=''):
    return _nn_load_response(attrs[prefix+'response_path'],attrs[prefix+'response_metadata_path'])


def _siteday_tables(tr,ev,pack):
    """프레임의 날 단위 열을 {'': 외부, 'inner_': 내부}별 (pack 날, 발전소, 4) float32로 접는다.
    날은 (ts − 1시간)의 KST 날짜이며, 행 없는 칸은 NaN으로 둔다."""
    need={''+c for c in SITEDAY_COLUMNS}|{'inner_'+c for c in SITEDAY_INNER}
    missing=sorted(c for c in need if c not in tr.columns or c not in ev.columns)
    if missing:
        raise ValueError(f'hybrid_forecast_levelshape_sd: 전처리 프레임에 신경망 날 입력 열이 없다 {missing} — '
                         'hybrid_context_amp (또는 같은 열을 주는 전처리)와 함께 써야 한다.')
    pdays=np.asarray(pack['days']).astype('datetime64[D]')
    ids=pd.Index(np.asarray(pack['site_ids']).astype(str))
    cols=['site_id','ts']+sorted(need)
    rows=pd.concat([tr[cols],ev[cols]],ignore_index=True)
    local=(rows.ts-pd.Timedelta(hours=1)).dt.tz_convert('Asia/Seoul').dt.tz_localize(None)
    day=np.searchsorted(pdays,local.dt.normalize().to_numpy().astype('datetime64[D]'))
    site=ids.get_indexer(rows.site_id.astype(str))
    ok=(site>=0)&(day<len(pdays))
    ok[ok]&=pdays[day[ok]]==local[ok].dt.normalize().to_numpy().astype('datetime64[D]')
    out={}
    for prefix in ('','inner_'):
        table=np.full((len(pdays),len(ids),len(SITEDAY_COLUMNS)),np.nan,np.float32)
        for k,c in enumerate(SITEDAY_COLUMNS):
            name=(prefix+c) if (prefix=='' or c in SITEDAY_INNER) else c
            v=rows[name].to_numpy(dtype=np.float32)
            table[day[ok],site[ok],k]=v[ok]
            # 같은 발전소·날 안에서 값이 하나인지 (날 단위 열) 검사
            g=pd.Series(v[ok]).groupby(day[ok].astype(np.int64)*4096+site[ok])
            spread=(g.max()-g.min()).to_numpy()
            if spread.size and float(np.nanmax(np.nan_to_num(spread))) > 1e-5:
                raise ValueError(f'{name} 가 발전소·날 안에서 일정하지 않다 (날 단위 열이 아님)')
        out[prefix]=table
    return out


def _replay(path,pack,response,origin,start,end,view='full',perceiver=None,siteday_raw=None):
    """저장 가중치와 표준화 상수로 전체 시간축을 재생한다.
    날 입력의 열 이름과 다시 계산한 표준화 상수가 저장값의 허용 범위 안인지 검사한다."""
    saved=torch.load(path,map_location='cpu',weights_only=False)
    torch.set_num_threads(THREADS)
    data=_nn_Data(pack,response,origin,True)
    data.siteday=None
    has_sd=any(k.startswith('sd_inject.') for k in saved['model_state_dict'])
    sd_check=None
    if has_sd:
        info=saved['metadata'].get('siteday_info') or saved['metadata'].get('w1_siteday_info')
        if info is None or siteday_raw is None:
            raise ValueError(f'{path}: 날 입력 체크포인트인데 저장 상수 또는 날 입력 표가 없다')
        cols=list(info.get('columns') or info.get('cols'))
        if cols!=list(SITEDAY_COLUMNS):
            raise ValueError(f'{path}: 날 입력 열 {cols} != 모듈 {list(SITEDAY_COLUMNS)}')
        data.siteday,fitted=_sd_standardize(siteday_raw,data.days,info)
        dm=np.abs(np.asarray(fitted['mean'])-np.asarray(info['mean']))/np.asarray(info['sd'])
        rs=np.asarray(fitted['sd'])/np.asarray(info['sd'])
        sd_check=dict(saved_mean=info['mean'],saved_sd=info['sd'],frame_mean=fitted['mean'],frame_sd=fitted['sd'],mean_diff_in_sd=dm.tolist(),sd_ratio=rs.tolist())
        if (dm>_sd_MEAN_TOL).any() or (np.abs(rs-1)>_sd_SCALE_TOL).any():
            raise ValueError(f'{path}: 프레임 날 입력의 표준화 상수가 저장 상수와 다르다 {sd_check}')
        print(f'[hybrid_sd] replay siteday check ok mean_diff_in_sd={np.round(dm,4).tolist()} sd_ratio={np.round(rs,4).tolist()}',flush=True)
    norm=saved['normalization']
    data.weather_stats={p:(v['mean'].numpy().copy(),v['scale'].numpy().copy()) for p,v in norm['weather'].items()}
    for field,key in [('static','static'),('features','response_features'),('support','support'),
                      ('static_mean','static_mean'),('static_scale','static_scale'),
                      ('feature_mean','feature_mean'),('feature_scale','feature_scale')]:
        setattr(data,field,norm[key].numpy().copy())
    data.price_scale=norm['price_scale']
    model=_nn_Model(data,True,True,perceiver)
    state={key:value for key,value in saved['model_state_dict'].items()
           if not key.startswith(('point_head.','region_projection.','group_head.'))}
    model.load_state_dict(state,strict=True)
    meta=dict(saved['metadata'],siteday_replay_check=sd_check)
    meta['training_pack_sha256']=meta.get('pack_sha256')
    meta['pack_sha256']=pack['manifest']['pack_sha256']
    meta['pack_path']=str(pack['pack_path'])
    meta['execution_source_sha256']=_sha(__file__)
    meta['checkpoint_path']=str(path)
    result=_nn_predict(model,data,start,end,meta,8,view)
    del model,data
    gc.collect()
    return result


def _neural_one(pack,response,origin,start,end,name,epochs,schedule,view,perceiver=None,siteday_raw=None,seed=0):
    folder=name if seed==0 else f'{name}_s{seed}'
    checkpoint=_origin_dir(origin)/folder/f'checkpoint_{epochs}.pt'
    day=_nn_stamp(origin).strftime('%Y%m%d')
    for path in (checkpoint,*(c/day/folder/f'checkpoint_{epochs}.pt' for c in NEURAL_SHARED)):
        if path.exists():
            print(f'[hybrid] neural replay {folder} origin={origin} from {path.parent.parent.parent.name}',flush=True)
            return _replay(path,pack,response,origin,start,end,view,perceiver,siteday_raw)
    print(f'[hybrid] neural train {folder} origin={origin}',flush=True)
    return _nn_fit_predict(pack,origin,start,end,response,epochs=epochs,
        checkpoint_epochs=(epochs,),seed=int(seed),threads=THREADS,batch_days=8,learning_rate=.002,
        output_dir=checkpoint.parent,
        enable_full_day=True,enable_personalization=True,schedule=schedule,view=view,perceiver=perceiver,siteday_raw=siteday_raw)


def _route(pack,origin,long,full,name):
    """기준 시각 전 실적이 있는 발전소 = long, 없는 발전소 = full."""
    assert np.array_equal(np.asarray(full['ts']),np.asarray(long['ts'])) and np.array_equal(full['site_ids'],long['site_ids'])
    order=pd.Index(np.asarray(pack['site_ids']).astype(str)).get_indexer(np.asarray(long['site_ids']).astype(str))
    seen=(np.isfinite(np.asarray(pack['target_cf']))&(np.asarray(pack['times_ns'])[:,None,:]<=_nn_stamp(origin).value)).any(axis=(0,2))
    known=seen[order]
    q=np.where(known[None,:,None],long['quantile_cf'],full['quantile_cf']).astype(np.float32)
    meta=dict(long['metadata'],member=name,routing='history_before_origin',known_sites=int(known.sum()))
    return dict(ts=long['ts'],site_ids=long['site_ids'],cap_kw=long['cap_kw'],point_cf=q[...,2].copy(),quantile_cf=q,quantiles_cf=q,
                quantile_levels=np.asarray(_nn_LEVELS),metadata=meta)


def _slim(bundle):
    """분배·평균에 쓰는 칸만 남긴다 (시각, 발전소, 용량, 분위수 CF (시각, 발전소, 분위수), 메타)."""
    return dict(ts=bundle['ts'],site_ids=bundle['site_ids'],cap_kw=bundle['cap_kw'],
                quantile_cf=np.asarray(bundle['quantile_cf'],dtype=np.float32),metadata=bundle['metadata'])


# ---------------------------------------------------------------- 신경망 외부 요약 입력 (UM·CAMS·GFS·GEFS, 모든 발전소 같은 값)
UM_EXT_SWAP = {'neural_ab2sd': 'neural_ab2su'}   # 원 신경망 이름 → 외부 요약 입력판 이름
EXT_COLUMNS = ('x_gfs_kday', 'x_gefs_kday', 'x_lag18_kday', 'x_gefs_spread', 'x_gfs_k3_0', 'x_gfs_k3_1', 'x_gfs_k3_2', 'x_gfs_k3_3', 'x_gfs_k3_4', 'x_gfs_k3_5',
               'x_cams_kday') + tuple(f'x_cams_k1_{h}' for h in range(4, 21)) + ('x_um_kday', 'x_um_k3_0', 'x_um_k3_1', 'x_um_k3_2', 'x_um_k3_3')
_EXT_MEMO = {}


def _ext_day(ds):
    """KST 날짜 → 외부 예보 요약 33열. 없는 값은 NaN이며 신경망 표준화에서 0으로 채운다.
    GFS·GEFS는 공개 시각을 확인한 캐시, CAMS는 D−2 12Z, UM은 D−1 00Z를 쓴다."""
    from analysis import gfs_feat as GF, cams_feat as CF, um_feat as UF
    v = np.full(len(EXT_COLUMNS), np.nan)
    r = GF.day_table(ds)
    if r is not None:
        sw, toa = np.asarray(r[0], float), np.asarray(r[1], float)
        v[0] = sw.sum() / max(toa.sum(), 1e-9)
        v[4:10] = np.clip(np.where(toa > 1, sw / np.maximum(toa, 1e-9), 0.), 0, 1.5)
    ext, gm, toa6 = GF.day_table2(ds)
    if np.isfinite(gm[0]).all():
        v[1] = gm[0].sum() / max(np.nansum(toa6), 1e-9)
        v[3] = gm[2].sum() / max(gm[0].sum(), 1.0)
    lag_sw = GF.lag18_sw6(ds)
    if np.isfinite(lag_sw).all():
        v[2] = lag_sw.sum() / max(np.nansum(toa6), 1e-9)
    m = CF.day_table(ds, 0)
    if m is not None:
        v[10] = m[1]
        v[11:28] = m[0]
    u = UF.day_table(ds, 0)
    if u is not None:
        v[28] = u[1]
        v[29:33] = [u[0][3], u[0][6], u[0][9], u[0][12]]
    return v


def _ext_table(pack):
    """pack 날 × 발전소 × 33 (float32). 날 표는 캐시 폴더에 저장해 재사용."""
    days = np.asarray(pack['days']).astype('datetime64[D]')
    key = (len(days), str(days[0]), str(days[-1]))
    if key not in _EXT_MEMO:
        f = CACHE / f'ext_{key[1]}_{key[2]}_{key[0]}.npy'
        if f.exists():
            day_v = np.load(f)
        else:
            day_v = np.stack([_ext_day(str(d)) for d in days]).astype(np.float32)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(f, day_v)
        n = len(np.asarray(pack['site_ids']))
        _EXT_MEMO[key] = np.ascontiguousarray(np.broadcast_to(day_v[:, None, :], (len(days), n, len(EXT_COLUMNS)))).astype(np.float32)
    return _EXT_MEMO[key]


_neural_one_base = _neural_one


def _neural_one(pack,response,origin,start,end,name,epochs,schedule,view,perceiver=None,siteday_raw=None,seed=0):
    """UM_EXT_SWAP에 지정한 구성원은 날 입력에 외부 요약 33열을 붙여 학습·재생한다."""
    if name in UM_EXT_SWAP and siteday_raw is not None:
        sd = np.concatenate([np.asarray(siteday_raw, np.float32), _ext_table(pack)], axis=2)
        return _neural_one_base(pack,response,origin,start,end,UM_EXT_SWAP[name],epochs,schedule,view,perceiver,sd,seed=seed)
    return _neural_one_base(pack,response,origin,start,end,name,epochs,schedule,view,perceiver,siteday_raw,seed=seed)


def _seed_mean(bundles):
    ref=bundles[0]
    for b in bundles[1:]:
        assert np.array_equal(np.asarray(b['ts']),np.asarray(ref['ts'])) and np.array_equal(b['site_ids'],ref['site_ids'])
    q=np.mean([b['quantile_cf'] for b in bundles],axis=0).astype(np.float32)
    meta=dict(ref['metadata'],seeds=list(SEEDS),seed_checkpoints=[b['metadata'].get('checkpoint_path') for b in bundles])
    return dict(ref,quantile_cf=q,metadata=meta)


def _neural(pack,response,origin,start,end,siteday_raw):
    """구성원 6개 (날 입력 없는 A·P·D + 날 입력 As·Ps·Ds): 기준 시각 전 실적이 있는 발전소 = 장기판(AB2·코사인 48), 없는 발전소 = neural_full (고정 20).
    (seed 0 판, SEEDS 분위수 평균 판) 두 사전을 반환한다."""
    def runs(name,epochs,schedule,view,perceiver=None,sd=None):
        out=[]
        for seed in SEEDS:
            out.append(_slim(_neural_one(pack,response,origin,start,end,name,epochs,schedule,view,perceiver,sd,seed=seed)))
            gc.collect()
        return out
    full=runs('neural_full',FULL_EPOCHS,'constant','full')
    full_mean=_seed_mean(full)
    out0,out_mean={},{}
    for m,(name,kind,sd) in MEMBERS.items():
        long=runs(name,NEURAL_EPOCHS,NEURAL_SCHEDULE,NEURAL_VIEW,kind,siteday_raw if sd else None)
        out0[m]=_route(pack,origin,long[0],full[0],m)
        out_mean[m]=_route(pack,origin,_seed_mean(long),full_mean,m)
        del long
        gc.collect()
    return out0,out_mean


def _hgb_penalty(frame,prediction):
    rows=frame[['site_id','ts','cf','cap']].copy()
    rows['error']=(np.asarray(prediction)-rows.cf)*rows.cap
    rows['group']=rows.site_id.map(_joint_FIXED_GROUPS)
    errors=rows.groupby(['ts','group'],observed=True).error.sum().unstack(fill_value=0.).abs().sum(axis=1)
    prices=_joint_SMP.reindex(errors.index)
    return float(.1*np.dot(errors.to_numpy(),(prices.smp*prices.k).to_numpy()))


def _is_a(c):
    return 'wa_' in c or c.endswith('_cA') or c.startswith(('ctx_a_', 'rk_a_')) or c == 'dcloud_A'


def _is_b(c):
    return 'wb_' in c or c.endswith('_cB') or c.startswith(('ctx_b_', 'rk_b_')) or c == 'dpd_b'


def _is_b_cloudtime(c):
    return (c.startswith('r10_wb_') or c in ('r17_wb_cloud', 'r17_wb_uv_idx')
            or (c.startswith('ctx_b_') and ('cloud' in c or 'uv' in c)) or c.endswith('_cB'))


def _keep(member, c):
    if member == 'full':
        return True
    if c.endswith('_cAB') or c == 'dcloud_AB':
        return False
    if member == 'A':
        return not _is_b(c)
    if member == 'B':
        return not _is_a(c)
    return not (_is_b(c) and _is_b_cloudtime(c))     # AB2


def _member_contract(contract, member):
    return {**contract, 'base_numeric_columns': [c for c in contract['base_numeric_columns'] if _keep(member, c)],
            'context_columns': [c for c in contract['context_columns'] if _keep(member, c)]}


def _hgb_one(tr,ev,vcut):
    """제공사별 HGB 네 구성원을 학습하거나 저장 모델로 예측한다.
    캐시는 기준 시각·입력 열·단조 제약·고정 트리 수로 구분한다."""
    import itertools
    val=tr.loc[tr.ts>=_nn_stamp(vcut)]
    contract=tr.attrs['strict_context']
    spec=[list(contract['base_numeric_columns']),list(contract['context_columns']),
          sorted(set(contract['physical_columns'])|set(contract['metadata_columns']))]
    if MONO_DECREASING or MONO_INCREASING:      # 제약 없는 모드는 pool 의 H 와 같은 해시
        spec.append({'monotone_decreasing':list(MONO_DECREASING),'monotone_increasing':list(MONO_INCREASING)})
    fixed=FIXED_TREES if not (MONO_DECREASING or MONO_INCREASING) else None   # 고정 트리 수는 제약 없는 모드에만
    if fixed is not None:                       # 고정 트리 수는 따로 캐시
        spec.append({'fixed_trees':int(fixed)})
    digest=hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:12]
    day=_nn_stamp(tr.attrs['origin']).strftime('%Y%m%d')
    directory=_origin_dir(tr.attrs['origin'])/'hgb'/digest
    settings=_boost_settings()
    if fixed is not None:
        settings=dict(settings,steps=(int(fixed),))
    for found in (directory,*(c/day/'hgb'/digest for c in HGB_SHARED)):
        info_path=found/'info.json'
        val_path=found/'validation.npy'
        model_paths={m:found/f'model_{m}.joblib' for m in PROV_MEMBERS}
        if info_path.exists() and val_path.exists() and all(p.exists() for p in model_paths.values()):
            info=json.loads(info_path.read_text(encoding='utf8'))
            if info['validation_key_sha256']==_key(val):
                print(f'[hybrid_c3] HGB 재생 {digest} from {found.parent.parent.parent.name}',flush=True)
                weights=np.array([info['prov_weights'][m] for m in PROV_MEMBERS])
                pred=np.zeros(len(ev))
                for m,w in zip(PROV_MEMBERS,weights):
                    if w==0:
                        continue
                    x,_,_=_boost_feature_frame(ev,_member_contract(contract,m),settings,False)
                    with _boost_threadpool_limits(limits=_boost_THREADS,user_api='openmp'),_boost_threadpool_limits(limits=1,user_api='blas'):
                        pred+=w*_boost_decode(_boost_predict(joblib.load(model_paths[m]),x),_boost_norm(ev,False))
                return np.load(val_path),pred,info
    info_path=directory/'info.json'
    val_path=directory/'validation.npy'
    model_paths={m:directory/f'model_{m}.joblib' for m in PROV_MEMBERS}
    directory.mkdir(parents=True,exist_ok=True)
    original_fit=_boost_fit
    preds,runs={},{}
    try:
        for member in PROV_MEMBERS:
            def fit_and_save(*args,_path=model_paths[member],**kwargs):
                model,fit_info=original_fit(*args,**kwargs)
                inner=kwargs.get('inner',args[3] if len(args)>3 else False)
                if not inner:
                    joblib.dump(model,_path)
                return model,fit_info
            globals()['_boost_fit']=fit_and_save
            sub=_member_contract(contract,member)
            tr.attrs['strict_context']=sub
            ev.attrs['strict_context']=sub
            preds[member]=_boost_run(tr,ev,vcut,_hgb_penalty,settings)
            runs[member]=_boost_LAST_RUN
            gc.collect()
    finally:
        globals()['_boost_fit']=original_fit
        tr.attrs['strict_context']=contract
        ev.attrs['strict_context']=contract
    outer_origin=_boost_stamp(contract['outer_origin'])
    mask=((val.ts>_boost_stamp(vcut))&(val.ts<=outer_origin)).to_numpy(dtype=bool)
    rows=val.loc[mask]
    k=int(round(1/PROV_GRID))
    V=np.stack([np.asarray(preds[m][0],float) for m in PROV_MEMBERS]); E=np.stack([np.asarray(preds[m][1],float) for m in PROV_MEMBERS])
    scores={tuple(x/k for x in w):_hgb_penalty(rows,(np.array(w,float)/k)@V[:,mask])
            for w in itertools.product(range(k+1),repeat=len(PROV_MEMBERS)) if sum(w)==k}
    best=min(scores,key=lambda w:(scores[w],-w[0]))
    weights=np.array(best)
    print(f'[hybrid_prov] HGB 구성원 가중 {dict(zip(PROV_MEMBERS,best))}',flush=True)
    vp,ep=weights@V,weights@E
    info=dict(runs['full'],prov_weights=dict(zip(PROV_MEMBERS,best)),prov_score=scores[best],
              member_trees={m:runs[m]['chosen_trees'] for m in PROV_MEMBERS},
              validation_key_sha256=_key(val),execution_source_sha256=_sha(__file__))
    np.save(val_path,vp)
    _json(info_path,info)
    return vp,ep,info


H_WEIGHTS = None    # H_SETS 평균 비중 (None = 같은 비중)
_GM_SETS = (('tile6', 'umttile6'), ('lag', 'umttile6'), ('gefstile6', 'umttile6'), ('camstile6', 'umttile6'), ('tile6',), ('lag',), ('gefstile6',), ('camstile6',))    # G·G2 추가 입력 열 묶음 (umttile6 = 총 일사 6×6 타일: 학습 UM 총 일사, 평가 기간 AIFS)
H_FALLBACK_KEYS = ('umttile6',)   # 이 변형 열이 행 전부 NaN 이면 (UM 생산 종료 2026-04 이후·미수집 날) 그 묶음을 그 행의 평균에서 빼고 나머지로 정규화
H_SETS = (('tile6',), ('lag',), ('gefstile6',), ('umtile6',))   # H 입력 묶음: 기본 입력에 지정한 외부 열을 붙인다


def _hgb(tr,ev,vcut):
    """기본 H (단조 제약 없음·트리 수 고정 없음) 는 열 구성 H_SETS 벌로 학습·재생해 CF 를 같은 비중 평균한다.
    그 밖 (단조 제약 모드·600트리) 은 계약 그대로 한 벌. 전처리에 변형용 열이 없으면 한 벌."""
    contract=tr.attrs['strict_context']
    var=contract.get('gfs_variant_columns') or {}
    if MONO_DECREASING or MONO_INCREASING or FIXED_TREES is not None or not all(k in var for g in H_SETS for k in g):
        return _hgb_one(tr,ev,vcut)
    vps,eps,infos,head=[],[],{},None
    try:
        val_rows=tr.loc[tr.ts>=_nn_stamp(vcut)]
        fbcols=[c for k in H_FALLBACK_KEYS if k in var for c in var[k] if c in tr.columns]
        fb_v=np.isfinite(val_rows[fbcols].to_numpy(dtype=float)).any(axis=1) if fbcols else np.ones(len(val_rows),bool)   # 행마다 UM 있음?
        fb_e=np.isfinite(ev[fbcols].to_numpy(dtype=float)).any(axis=1) if fbcols else np.ones(len(ev),bool)
        okv,oke=[],[]
        for g in H_SETS:
            sub=dict(contract,base_numeric_columns=list(contract['base_numeric_columns'])+[c for k in g for c in var[k]])
            tr.attrs['strict_context']=sub
            ev.attrs['strict_context']=sub
            v,e,i=_hgb_one(tr,ev,vcut)
            vps.append(np.asarray(v,dtype=float)); eps.append(np.asarray(e,dtype=float))
            has_fb=any(k in H_FALLBACK_KEYS for k in g)      # UM 묶음은 UM 있는 행에만, UM 없는 묶음은 UM 없는 행에만 (짝 구성)
            okv.append(fb_v if has_fb else ~fb_v); oke.append(fb_e if has_fb else ~fb_e)
            head=i if head is None else head
            infos['+'.join(g) or 'contract']={key:i[key] for key in ('prov_weights','member_trees','prov_score') if key in i}
    finally:
        tr.attrs['strict_context']=contract
        ev.attrs['strict_context']=contract
    print(f'[hgb_var] 기본 H 열 구성 {len(H_SETS)}벌 평균 ({" · ".join("+".join(g) or "계약 그대로" for g in H_SETS)})',flush=True)
    hw=np.asarray(H_WEIGHTS if H_WEIGHTS else [1.]*len(H_SETS),float); hw=hw/hw.sum()
    def _avg(preds,oks):
        P=np.asarray(preds); W=hw[:,None]*np.asarray(oks,dtype=float)        # (묶음, 행): 변형 열이 전부 NaN 인 행은 그 묶음 비중 0
        W=np.where(W.sum(0,keepdims=True)>0,W,hw[:,None]); W=W/W.sum(0,keepdims=True)
        return (W*P).sum(0)
    nfb=int((~np.asarray(okv)).any(0).sum()); nfe=int((~np.asarray(oke)).any(0).sum())
    if nfb or nfe:
        print(f'[hgb_var] 대체 평균 (변형 열 없는 행): 검증 {nfb:,} 행 · 평가 {nfe:,} 행',flush=True)
    return _avg(vps,okv),_avg(eps,oke),dict(head,h_variants=infos,h_weights=hw.tolist())


def _hgb_committee(tr,ev,vcut):
    """HGB_MODES 마다 4구성원 HGB 를 학습·재생하고 검증·평가 예측(CF)을 같은 가중으로 평균한다."""
    global MONO_DECREASING, MONO_INCREASING
    vps, eps, infos = [], [], {}
    try:
        for mode, (dec, inc) in HGB_MODES.items():
            MONO_DECREASING, MONO_INCREASING = tuple(dec), tuple(inc)
            vp, ep, info = _hgb(tr, ev, vcut)
            vps.append(np.asarray(vp, dtype=float))
            eps.append(np.asarray(ep, dtype=float))
            infos[mode] = info
            print(f'[committee] HGB 모드 {mode} 완료', flush=True)
    finally:
        MONO_DECREASING, MONO_INCREASING = (), ()
    return np.mean(vps, axis=0), np.mean(eps, axis=0), infos


def _hgb_smooth(frame, prediction, column, a=SMOOTH_A):
    """HGB 발전소별 CF를 정규화 청천값 max(column, 0.02)로 나눠, 같은 발전소·같은 대상일 안의 1시간 이웃끼리
    (a, 1−2a, a)로 평활한 뒤 다시 곱한다. 청천값이 하한 이하인 행은 그대로 두고 이웃으로도 쓰지 않는다.
    대상일 = (ts − 1시간)의 날짜이므로 같은 날 예보만 섞인다."""
    cs = frame[column].to_numpy(dtype=float)
    n = np.clip(cs, .02, None)
    lit = cs > .02
    pred = np.asarray(prediction, dtype=float)
    stamps = pd.DatetimeIndex(frame.ts)
    ts = stamps.as_unit('ns').asi8
    day = (stamps.tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)).normalize().as_unit('ns').asi8
    site = pd.factorize(frame.site_id.astype(str).to_numpy())[0]
    order = np.lexsort((ts, site))
    s, t, d, L = site[order], ts[order], day[order], lit[order]
    k = pred[order] / n[order]
    link = (s[1:] == s[:-1]) & (t[1:] - t[:-1] == 3_600_000_000_000) & (d[1:] == d[:-1]) & L[1:] & L[:-1]
    wu = np.where(np.r_[False, link], a, 0.)
    wd = np.where(np.r_[link, False], a, 0.)
    smooth = wu * np.r_[k[:1], k[:-1]] + wd * np.r_[k[1:], k[-1:]] + (1 - wu - wd) * k
    out = pred.copy()
    out[order] = np.where(L, smooth * n[order], pred[order])
    return out


def _hgb_grid(bundle,rows,prediction):
    axis=pd.DatetimeIndex(bundle['ts']).as_unit('ns').asi8
    stamps=pd.DatetimeIndex(rows.ts).as_unit('ns').asi8
    indices=np.searchsorted(axis,stamps)
    valid=(indices<len(axis))
    valid &= axis[np.minimum(indices,len(axis)-1)]==stamps
    sites=pd.Index(bundle['site_ids']).get_indexer(rows.site_id)
    result=np.zeros_like(bundle['point_cf'],dtype=np.float64)
    result[indices[valid],sites[valid]]=np.asarray(prediction)[valid]
    return result


def _days(ts):
    """정산 날: KST 시각 − 1시간의 날짜 (24시 = 그날 마지막 시각)."""
    t=pd.DatetimeIndex(ts).tz_convert('Asia/Seoul')-pd.Timedelta(hours=1)
    return np.unique(t.normalize().asi8,return_inverse=True)[1]


def _member_values(nns,src,grid,cap,codes,mask,selected):
    bundles,laws,pack=src
    out={m:_memo_groups(nns[m],bundles[m],laws[m],pack,codes,mask,selected) for m in MEMBERS}
    energy=np.where(mask,grid[selected],0.)*cap
    out['H']=np.stack([energy[:,codes==g].sum(axis=1) for g in (0,1)],axis=1)
    if 'G' in ORDER:
        if G_ACTIVE is None:
            raise RuntimeError('G 조회 함수가 등록되지 않은 행 집합')
        out['G']=G_ACTIVE(nns['P'],codes,mask,selected)
    if 'G2' in ORDER:
        if G2_ACTIVE is None:
            raise RuntimeError('G2 조회 함수가 등록되지 않은 행 집합')
        out['G2']=G2_ACTIVE(nns['P'],codes,mask,selected)
    return out


_SELECT_CALL=[0]
_SELECT_ORDER=(('selection','E1'),('selection','E2'),('selection','E3'),('selection','E4'),('ens600','selection','F1'),('ens600','selection','F2'),
               ('ens600','selection','F3'),('ens600','selection','F4'),('pool_selection',),('pool01_selection',),('c3_selection',),('bday_selection',))


def _select(bundles,pack,laws,val,hgb,score):
    """제출에 포함한 결합 가중을 호출 순서대로 읽고 G·G2 조회를 설정한다."""
    global G_ACTIVE, G2_ACTIVE
    i=_SELECT_CALL[0]; _SELECT_CALL[0]+=1
    if i>=len(_SELECT_ORDER):
        raise RuntimeError('고정 결합 가중의 호출 횟수를 초과했다')
    day=(pd.to_datetime(val.ts,utc=True).max().tz_convert('Asia/Seoul')-pd.Timedelta(hours=1)).strftime('%Y%m%d')
    path=ROOT/'modules/individual_prediction/fixed_weights/ensemble_weights.json'
    node=json.loads(path.read_text(encoding='utf8'))
    if _nn_stamp(node['origin']).strftime('%Y%m%d')!=day:
        raise ValueError(f'{path}: 고정 결합 가중의 기준일이 검증 구간 {day}와 다르다')
    for key in _SELECT_ORDER[i]:
        node=node[key]
    if any(set(node[key])!=set(ORDER) for key in ('level_weights','shape_weights')):
        raise ValueError(f'{path}: 결합 가중의 구성원 목록이 다르다')
    G_ACTIVE=G_STATE.get(_gm_key(val)) if G_ENABLED else None
    G2_ACTIVE=G2_STATE.get(_gm_key(val)) if G_ENABLED else None
    print(f'[levelshape_pool] 고정 결합 가중 {"/".join(_SELECT_ORDER[i])} L {dict((k,v) for k,v in node["level_weights"].items() if v)} '
          f'S {dict((k,v) for k,v in node["shape_weights"].items() if v)}',flush=True)
    return node


def _mix(bundles,pack,laws,rows,hgb,level_w,shape_w):
    global G_ACTIVE, G2_ACTIVE
    G_ACTIVE=G_STATE.get(_gm_key(rows)) if G_ENABLED else None
    G2_ACTIVE=G2_STATE.get(_gm_key(rows)) if G_ENABLED else None
    g_fn,g2_fn=G_ACTIVE,G2_ACTIVE        # 이 판 (행 집합) 의 G·G2 조회 함수를 묶어 둔다. 전역 G_ACTIVE 는 뒤에 만든 다른 행 집합 판 (평가 기간) 이 바꾸므로,
                                         # 사후 보정이 이 판을 다시 불러도 이 판의 조회 함수를 쓴다 (다른 행 집합의 조회 함수로는 G·G2 가 0 이 된다)
    nns={m:_attach_shared(bundles[m],pack,laws[m]) for m in MEMBERS}
    ref=nns['P']
    grid=_hgb_grid(ref,rows,hgb)
    avail=_hgb_grid(ref,rows,np.ones(len(rows)))>0     # 행이 있는 발전소·시각 (HGB 예측이 있는 칸)
    cap=np.asarray(ref['cap_kw'],dtype=float)
    day=_days(ref['ts'])
    nd=day.max()+1
    ratios={}
    used=[m for m in MEMBERS if level_w.get(m,0.)>0 or shape_w.get(m,0.)>0]

    def members(codes,mask,selected):
        out={m:_memo_groups(nns[m],bundles[m],laws[m],pack,codes,mask,selected) for m in used}
        energy=np.where(mask,grid[selected],0.)*cap
        out['H']=np.stack([energy[:,codes==g].sum(axis=1) for g in (0,1)],axis=1)
        if 'G' in ORDER and (level_w.get('G',0.)>0 or shape_w.get('G',0.)>0):
            if g_fn is None:
                raise RuntimeError('G 조회 함수가 등록되지 않은 행 집합')
            out['G']=g_fn(ref,codes,mask,selected)
        if 'G2' in ORDER and (level_w.get('G2',0.)>0 or shape_w.get('G2',0.)>0):
            if g2_fn is None:
                raise RuntimeError('G2 조회 함수가 등록되지 않은 행 집합')
            out['G2']=g2_fn(ref,codes,mask,selected)
        return out

    def ratio(codes):
        """하루 배율 (날, 집합) = 하루 총량 성분 / 시간 모양 성분의 날 합. 신경망·HGB 모두 행이 있는 발전소·시각만으로 (같은 범위)."""
        key=codes.tobytes()
        if key not in ratios:
            allt=np.arange(len(ref['ts']))
            v=members(codes,avail,allt)
            level=sum(level_w.get(k,0.)*v[k] for k in v)
            shape=sum(shape_w.get(k,0.)*v[k] for k in v)
            dl=np.stack([np.bincount(day,weights=level[:,g],minlength=nd) for g in (0,1)],axis=1)
            ds=np.stack([np.bincount(day,weights=shape[:,g],minlength=nd) for g in (0,1)],axis=1)
            ratios[key]=np.where(ds>1e-6,dl/np.maximum(ds,1e-9),1.)
        return ratios[key]

    def group_query(codes,site_mask=None,time_indices=None):
        codes=np.asarray(codes,dtype=np.int8)
        selected=np.arange(len(ref['ts'])) if time_indices is None else np.asarray(time_indices,dtype=int)
        mask=np.ones((len(selected),len(cap)),dtype=bool) if site_mask is None else np.asarray(site_mask,dtype=bool)
        v=members(codes,mask,selected)
        shape=sum(shape_w.get(k,0.)*v[k] for k in v)
        return shape*ratio(codes)[day[selected]]

    # 발전소 점 예측: 같은 성분별 혼합을 발전소·날 단위로
    pts={m:np.where(avail,nns[m]['point_cf'],0.) for m in used}
    pts['H']=grid
    _lw={k:level_w.get(k,0.) for k in pts}; _sw={k:shape_w.get(k,0.) for k in pts}      # 발전소 점 예측에는 G 가 없으므로 남은 가중을 다시 정규화
    _ls=sum(_lw.values()) or 1.; _ss=sum(_sw.values()) or 1.
    level=sum(_lw[k]/_ls*pts[k] for k in pts)
    shape=sum(_sw[k]/_ss*pts[k] for k in pts)
    dl=np.stack([np.bincount(day,weights=level[:,s],minlength=nd) for s in range(level.shape[1])],axis=1)
    ds=np.stack([np.bincount(day,weights=shape[:,s],minlength=nd) for s in range(shape.shape[1])],axis=1)
    point=np.where(avail,shape*np.where(ds>1e-6,dl/np.maximum(ds,1e-9),1.)[day],nns['P']['point_cf'])
    meta=dict(ref['metadata'],candidate='hybrid_forecast_levelshape_pool_c3',hgb_modes=list(HGB_MODES),hgb_smooth_a=SMOOTH_A,siteday_columns=list(SITEDAY_COLUMNS),level_weights=level_w,shape_weights=shape_w,
              neural_epochs=NEURAL_EPOCHS,neural_schedule=NEURAL_SCHEDULE,neural_view=NEURAL_VIEW,execution_source_sha256=_sha(__file__),
              group_query_role='level_shape_split_mix over pooled members: day total from level weights, intraday shape from shape weights (weights selected on validation)')
    return dict(ref,point_cf=point,hgb_point_cf=grid,group_query=group_query,metadata=meta)


def _shape_rows(rows,contract,settings,inner,*,with_target=False):
    """청천 칸 행렬 (HGB 입력 열 + 발전소×날 접은 열), 상대 맑음 목표·가중, 청천 칸 위치·발전소×날 번호·cs."""
    x,columns,_=_boost_feature_frame(rows,contract,settings,inner)
    x=x.apply(pd.to_numeric,errors='coerce').astype(np.float32)
    cs=rows['inner_cs_cf' if inner else 'cs_cf'].to_numpy(dtype=float)
    lit=np.flatnonzero(np.nan_to_num(cs)>SHAPE_CS_MIN)
    local=rows.ts.iloc[lit].dt.tz_convert('Asia/Seoul')-pd.Timedelta(hours=1)
    key=pd.MultiIndex.from_arrays([rows.site_id.astype(str).to_numpy()[lit],local.dt.normalize().dt.tz_localize(None).to_numpy()])
    code,uniq=pd.factorize(key)
    n=len(uniq)
    c=cs[lit]
    wsum=np.bincount(code,weights=c,minlength=n)
    xv=x.to_numpy()[lit]
    folded=[]
    for j in range(xv.shape[1]):
        v=xv[:,j].astype(float)
        ok=np.isfinite(v)
        num=np.bincount(code[ok],weights=(v*c)[ok],minlength=n)
        den=np.bincount(code[ok],weights=c[ok],minlength=n)
        with np.errstate(all='ignore'):
            folded.append((num/den).astype(np.float32))
    shape_cols=[j for j,name in enumerate(columns) if str(name).startswith(('r17_','r10_')) and any(k in str(name) for k in SHAPE_KEYS)]
    g=pd.DataFrame(xv[:,shape_cols],columns=range(len(shape_cols)))
    g['_k']=code
    agg=g.groupby('_k')
    for stat in ('min','max','std'):
        t=getattr(agg,stat)().reindex(range(n))
        folded+= [t[k].to_numpy(np.float32) for k in range(len(shape_cols))]
    am=local.dt.hour.to_numpy()+1<=12
    for sel in (am,~am):
        t=g[sel].groupby('_k').mean().reindex(range(n))
        folded+= [t[k].to_numpy(np.float32) for k in range(len(shape_cols))]
    folded+= [wsum.astype(np.float32),np.bincount(code,minlength=n).astype(np.float32)]
    day=np.stack(folded,1)
    matrix=np.hstack([xv,day[code]])
    out=dict(lit=lit,code=code,cs=c,n=n)
    if with_target:
        cf=np.nan_to_num(rows.cf.to_numpy(dtype=float)[lit])
        level=np.bincount(code,weights=cf,minlength=n)/np.maximum(wsum,1e-9)
        out['s']=np.where(level[code]>SHAPE_DAY_MIN,(cf/c)/np.maximum(level[code],1e-9),np.nan)
        out['w']=c*level[code]
    return matrix,out


def _shape_cf(train,target,hgb,contract,inner):
    """target 행의 모양 성분 CF (청천 칸 = ŝ·cs·H 발전소×날 비, 그 밖 0). train 행으로 학습."""
    settings=_boost_settings()
    x,r=_shape_rows(train,contract,settings,inner,with_target=True)
    ok=np.isfinite(r['s'])
    params=dict(_boost_params(SHAPE_TREES))
    model=_boost_HistGradientBoostingRegressor(**params)
    started=_boost_time.perf_counter()
    with _boost_threadpool_limits(limits=_boost_THREADS,user_api='openmp'),_boost_threadpool_limits(limits=1,user_api='blas'):
        model.fit(x[ok],r['s'][ok],sample_weight=r['w'][ok])
    del x,r
    gc.collect()
    xe,re=_shape_rows(target,contract,settings,inner)
    with _boost_threadpool_limits(limits=_boost_THREADS,user_api='openmp'),_boost_threadpool_limits(limits=1,user_api='blas'):
        shat=np.maximum(model.predict(xe),0.)
    del xe
    h=np.maximum(np.asarray(hgb,dtype=float),0.)[re['lit']]
    hd=np.bincount(re['code'],weights=h,minlength=re['n'])/np.maximum(np.bincount(re['code'],weights=re['cs'],minlength=re['n']),1e-9)
    out=np.zeros(len(target))
    out[re['lit']]=shat*re['cs']*hd[re['code']]
    print(f'[shape] 모양 HGB 학습 {int(len(train)):,}행 → 예측 {len(target):,}행, {_boost_time.perf_counter()-started:.0f}초',flush=True)
    return out


def _ens_bundle(bundles,rows,shape_cf,mu,info):
    """세 판 집합 예측 평균 + 시간 모양에 모양 HGB 를 mu 만큼 (날 총량은 세 판 평균)."""
    ref=bundles[0]
    grid=_hgb_grid(ref,rows,shape_cf)
    avail=_hgb_grid(ref,rows,np.ones(len(rows)))>0
    cap=np.asarray(ref['cap_kw'],dtype=float)
    day=_days(ref['ts'])
    nd=day.max()+1
    allt=np.arange(len(ref['ts']))
    cache={}

    def shape_sums(codes,mask,selected):
        e=np.where(mask,grid[selected],0.)*cap
        return np.stack([e[:,codes==g].sum(axis=1) for g in (0,1)],axis=1)

    def scale(codes):
        key=codes.tobytes()
        if key not in cache:
            g=np.mean([b['group_query'](codes,avail,allt) for b in bundles],axis=0)
            s_=shape_sums(codes,avail,allt)
            dl=np.stack([np.bincount(day,weights=g[:,k],minlength=nd) for k in (0,1)],axis=1)
            ds=np.stack([np.bincount(day,weights=s_[:,k],minlength=nd) for k in (0,1)],axis=1)
            cache[key]=np.where(ds>1e-6,dl/np.maximum(ds,1e-9),0.)
        return cache[key]

    def group_query(codes,site_mask=None,time_indices=None):
        codes=np.asarray(codes,dtype=np.int8)
        selected=allt if time_indices is None else np.asarray(time_indices,dtype=int)
        mask=np.ones((len(selected),len(cap)),dtype=bool) if site_mask is None else np.asarray(site_mask,dtype=bool)
        g=np.mean([b['group_query'](codes,mask,selected) for b in bundles],axis=0)
        return (1-mu)*g+mu*shape_sums(codes,mask,selected)*scale(codes)[day[selected]]

    point=np.mean([np.asarray(b['point_cf'],dtype=float) for b in bundles],axis=0)
    hgb_point=np.mean([np.asarray(b['hgb_point_cf'],dtype=float) for b in bundles],axis=0)
    meta=dict(ref['metadata'],candidate='hybrid_forecast_levelshape_pool_enspost14gc17',ensemble=info,shape_mu=mu,execution_source_sha256=_sha(__file__),
              group_query_role='mean of three level/shape pool mixes, intraday shape blended with a relative-clearness HGB')
    return dict(ref,point_cf=point,hgb_point_cf=hgb_point,group_query=group_query,metadata=meta)


def run(tr,ev,vcut,score):
    """신경망·HGB 조합별 집합 예측을 결합하고 시간 모양 HGB·사후 보정을 적용한다."""
    global LAST_RUN
    attrs=tr.attrs
    pack=_nn_load(attrs['pack_path'])
    origin=_nn_stamp(attrs['origin']); inner_origin=_nn_stamp(attrs['inner_origin'])
    calibration_origin=_nn_stamp(attrs['calibration_origin'])
    val=tr.loc[tr.ts>=_nn_stamp(vcut)]
    if G_ENABLED and 'G' in ORDER:
        _gm_prepare(tr,ev,val,vcut)
    inner_response=_load_response(attrs,'inner_')
    calibration_response=_load_response(attrs,'calibration_')
    outer_response=_load_response(attrs)
    calibration_start=(calibration_origin.normalize()+pd.Timedelta(days=1,hours=1))
    sd_tables=_siteday_tables(tr,ev,pack)   # 외부 = '' 판, 내부·보정 = 'inner_' 판
    global MONO_DECREASING, MONO_INCREASING
    MONO_DECREASING, MONO_INCREASING = (), ()
    contract_full=dict(tr.attrs['strict_context'])
    snow_cols=list(contract_full.get('snow_columns',SNOW_COLUMNS))
    contract_base=dict(contract_full,base_numeric_columns=[c for c in contract_full['base_numeric_columns'] if c not in snow_cols])
    tr.attrs['strict_context']=contract_base                       # 눈 덮임 열을 제외한 HGB 입력
    global FIXED_TREES
    FIXED_TREES=PLAIN_TREES
    try:
        vp1,ep1,info1=_hgb(tr,ev,vcut)                              # E1·E3 의 H (제약 없음·평활 없음, 트리 수 고정)
    finally:
        FIXED_TREES=None
    contract=_boost_contract(tr)
    shape_val=_shape_cf(tr.loc[tr.ts<_nn_stamp(vcut)],val,vp1,contract,True)   # 모양 성분: 내부 해 (vcut 전 행으로 학습)
    shape_ev=_shape_cf(tr,ev,ep1,contract,False)                                 # 모양 성분: 평가 (전 학습 행)
    gc.collect()
    FIXED_TREES=PLAIN_TREES                                         # 위원회 제약 없음 모드 = 위 H 캐시 재생 (단조 제약 모드는 그대로 선택)
    try:
        vp2,ep2,info2=_hgb_committee(tr,ev,vcut)                    # E2 의 H (3모드 위원회 + 시간 평활)
    finally:
        FIXED_TREES=None
    vp2=_hgb_smooth(val,vp2,'inner_cs_cf')
    ep2=_hgb_smooth(ev,ep2,'cs_cf')
    vp2_plain,ep2_plain=np.asarray(vp2,dtype=float).copy(),np.asarray(ep2,dtype=float).copy()   # c3 판 H (위원회·평활, 눈 칸 대체 없음)
    tr.attrs['strict_context']=contract_full                       # 눈 덮임 4열을 넣은 4구성원 HGB
    vps,eps,info_snow=_hgb(tr,ev,vcut)
    tr.attrs['strict_context']=contract_base
    gate_v=val[snow_cols].max(axis=1).to_numpy(dtype=float)>SNOW_GATE
    gate_e=ev[snow_cols].max(axis=1).to_numpy(dtype=float)>SNOW_GATE
    vp_plain,ep_plain=np.asarray(vp1,dtype=float).copy(),np.asarray(ep1,dtype=float).copy()   # pool 판 H (눈 칸 대체 없음)
    vp1=np.where(gate_v,vps,vp1)
    ep1=np.where(gate_e,eps,ep1)
    tr.attrs['strict_context']=contract_full                       # 눈 덮임 4열을 넣은 3모드 위원회
    vp2s,ep2s,info2s=_hgb_committee(tr,ev,vcut)
    tr.attrs['strict_context']=contract_base
    vp2=np.where(gate_v,_hgb_smooth(val,vp2s,'inner_cs_cf'),vp2)
    ep2=np.where(gate_e,_hgb_smooth(ev,ep2s,'cs_cf'),ep2)
    print(f'[snow] 눈 덮임 HGB 칸: 내부 {gate_v.mean():.2%}, 평가 {gate_e.mean():.2%}',flush=True)
    calibration=_neural(pack,calibration_response,calibration_origin,calibration_start,inner_origin,sd_tables['inner_'])
    inner=_neural(pack,inner_response,inner_origin,_nn_stamp(vcut)+pd.Timedelta(hours=1),origin,sd_tables['inner_'])
    with _joint_threadpool_limits(limits=1):
        inner_laws=[{m:_joint_fit_dependence(pack,c[m],inner_origin,rank=8,regimes=3) for m in MEMBERS} for c in calibration]
        outer_laws=[{m:_joint_fit_dependence(pack,i[m],origin,rank=8,regimes=3) for m in MEMBERS} for i in inner]
    del calibration
    gc.collect()
    if ev.split.eq('test').all():
        eval_start,eval_end=_joint_SMP_TEST.index.min(),_joint_SMP_TEST.index.max()
    else:
        eval_start=origin.normalize()+pd.Timedelta(days=1,hours=1)
        eval_end=(_nn_stamp(ev.ts.max())-pd.Timedelta(hours=1)).normalize()+pd.Timedelta(days=1)
    outer=_neural(pack,outer_response,origin,eval_start,eval_end,sd_tables[''])
    pack_b=_bday_pack(pack)                                         # bday 계열 장기 구성원 입력
    cal_b=_neural_bday(pack,pack_b,calibration_response,calibration_origin,calibration_start,inner_origin,sd_tables['inner_'])
    inn_b=_neural_bday(pack,pack_b,inner_response,inner_origin,_nn_stamp(vcut)+pd.Timedelta(hours=1),origin,sd_tables['inner_'])
    out_b=_neural_bday(pack,pack_b,outer_response,origin,eval_start,eval_end,sd_tables[''])
    with _joint_threadpool_limits(limits=1):
        inner_laws_b={m:_joint_fit_dependence(pack,cal_b[m],inner_origin,rank=8,regimes=3) for m in MEMBERS}
        outer_laws_b={m:_joint_fit_dependence(pack,inn_b[m],origin,rank=8,regimes=3) for m in MEMBERS}
    del cal_b,pack_b
    gc.collect()
    del calibration_response,inner_response,outer_response,sd_tables
    fixed=_nnfix_all(inner,outer,inn_b,out_b,val,ev)                 # 신경망 구성원 외부 GEFS 하루·GFS 시간 모양 의견 차 보정 (내부 해 맞춤)
    inner,outer,inn_b,out_b,nnfix_info=fixed['inner'],fixed['outer'],fixed['inn_b'],fixed['out_b'],fixed['info']
    del fixed
    gc.collect()
    plans={'E1':(0,vp1,ep1),'E2':(0,vp2,ep2),'E3':(1,vp1,ep1),'E4':(1,vp2,ep2)}
    vbs,ebs,selections={},{},{}
    for name,(k,vp,ep) in plans.items():
        selection=_select(inner[k],pack,inner_laws[k],val,vp,score)
        selections[name]=selection
        level_w,shape_w=selection['level_weights'],selection['shape_weights']
        vbs[name]=_mix(inner[k],pack,inner_laws[k],val,vp,level_w,shape_w)
        ebs[name]=_mix(outer[k],pack,outer_laws[k],ev,ep,level_w,shape_w)
        gc.collect()
    info=dict(plans={k:dict(neural_seeds=[0] if v[0]==0 else list(SEEDS),hgb='plain+snow gate' if k in ('E1','E3') else 'committee+smooth+snow gate') for k,v in plans.items()},
              snow_gate=SNOW_GATE,snow_columns=snow_cols,snow_rows=dict(inner=float(gate_v.mean()),outer=float(gate_e.mean())),hgb_snow=info_snow,hgb_committee_snow=info2s)
    vb=_ens_bundle(list(vbs.values()),val,shape_val,SHAPE_MU,info)
    eb=_ens_bundle(list(ebs.values()),ev,shape_ev,SHAPE_MU,info)
    LAST_RUN={'ensemble':info,'shape_mu':SHAPE_MU,'shape_trees':SHAPE_TREES,'seeds':list(SEEDS),'hgb_modes':list(HGB_MODES),'hgb_smooth_a':SMOOTH_A,
              'siteday_columns':list(SITEDAY_COLUMNS),'neural_epochs':NEURAL_EPOCHS,'neural_schedule':NEURAL_SCHEDULE,'neural_view':NEURAL_VIEW,
              'routing':'history_before_origin','selection':selections,'origin':origin.isoformat(),'inner_origin':inner_origin.isoformat(),
              'hgb':info1,'hgb_committee':info2,'source_sha256':_sha(__file__)}
    LAST_RUN['nnfix']=nnfix_info
    FIXED_TREES=ALT_TREES                                           # ens600 계열 H: 제약 없음 H·위원회 제약 없음 모드만 트리 고정
    try:
        vp1a,ep1a,info1a=_hgb(tr,ev,vcut)
        vp2a,ep2a,info2a=_hgb_committee(tr,ev,vcut)
    finally:
        FIXED_TREES=None
    shape_val_a=_shape_cf(tr.loc[tr.ts<_nn_stamp(vcut)],val,vp1a,contract,True)
    shape_ev_a=_shape_cf(tr,ev,ep1a,contract,False)
    vp2a=np.where(gate_v,_hgb_smooth(val,vp2s,'inner_cs_cf'),_hgb_smooth(val,vp2a,'inner_cs_cf'))
    ep2a=np.where(gate_e,_hgb_smooth(ev,ep2s,'cs_cf'),_hgb_smooth(ev,ep2a,'cs_cf'))
    vp1a=np.where(gate_v,vps,vp1a)
    ep1a=np.where(gate_e,eps,ep1a)
    vbs_a,ebs_a,sel_a={},{},{}
    for name,(k,vp,ep) in {'F1':(0,vp1a,ep1a),'F2':(0,vp2a,ep2a),'F3':(1,vp1a,ep1a),'F4':(1,vp2a,ep2a)}.items():
        sel=_select(inner[k],pack,inner_laws[k],val,vp,score)
        sel_a[name]=sel
        vbs_a[name]=_mix(inner[k],pack,inner_laws[k],val,vp,sel['level_weights'],sel['shape_weights'])
        ebs_a[name]=_mix(outer[k],pack,outer_laws[k],ev,ep,sel['level_weights'],sel['shape_weights'])
        gc.collect()
    vb_a=_ens_bundle(list(vbs_a.values()),val,shape_val_a,SHAPE_MU,info)
    eb_a=_ens_bundle(list(ebs_a.values()),ev,shape_ev_a,SHAPE_MU,info)
    LAST_RUN['ens600']=dict(trees=ALT_TREES,selection=sel_a,hgb=info1a,hgb_committee=info2a)
    def _post_chain(vb,eb,tag):
        """눈 손실 → 저고도 모양 → 띠 → 마른 날 → 구름 고도 → 이슬 (계수는 이 판의 내부 해 예측으로 맞춤)."""
        LR={}
        memo_v,memo_e={},{}
        cv,ce=_snow_cover(vb),_snow_cover(eb)
        snow_scores={float(a):float(score(val,_snow_apply(vb,cv,a,memo_v))) for a in SNOW_ALPHAS}
        alpha=min(snow_scores,key=snow_scores.get)
        print(f'[levelshape_{tag}_post] 눈 손실 α={alpha} 내부 {snow_scores[0.0]:.5f} → {snow_scores[alpha]:.5f}',flush=True)
        vb,eb=_snow_apply(vb,cv,alpha,memo_v),_snow_apply(eb,ce,alpha,memo_e)
        LR['snow_loss']=dict(alpha=alpha,scores=snow_scores,threshold_cm=SNOW_THR,tilt_deg=SNOW_TILT,months=list(SNOW_MONTHS),
                                   eval_covered_share=float((ce>0).mean()))
        table=_edge_table(vb,val)
        before=float(score(val,vb))
        vb,eb=_edge_apply(vb,table),_edge_apply(eb,table)
        after=float(score(val,vb))
        print(f'[levelshape_{tag}_post] 저고도 모양 계수 {len(table)}칸 (λ {EDGE_LAMBDA}), 내부 {before:.5f} → {after:.5f} (같은 해 적합)',flush=True)
        LR['edge']=dict(lam=EDGE_LAMBDA,max_elevation=EDGE_MAX_ELEV,cells={f'{m}-{h}':float(v) for (m,h),v in table.items()},inner_before=before,inner_after=after)
        clear_v,clear_e=_hgb_grid(vb,val,val['inner_cs_cf'].to_numpy(dtype=float)),_hgb_grid(eb,ev,ev['cs_cf'].to_numpy(dtype=float))
        ratio=_band_table(vb,val,clear_v)
        vb,eb=_band_apply(vb,ratio,clear_v),_band_apply(eb,ratio,clear_e)
        band_after=float(score(val,vb))
        print(f'[levelshape_{tag}_band] 예측 맑음 {BAND_K} 띠 계수 r={ratio:.4f} (λ {BAND_LAMBDA}), 내부 {after:.5f} → {band_after:.5f} (같은 해 적합)',flush=True)
        LR['band']=dict(k_band=list(BAND_K),lam=BAND_LAMBDA,ratio=ratio,inner_before=after,inner_after=band_after)
        dry_v,dry_e=_dry_cover(vb),_dry_cover(eb)
        dry_table=_dry_table(vb,val,clear_v,dry_v)
        vb,eb=_dry_apply(vb,dry_table,clear_v,dry_v),_dry_apply(eb,dry_table,clear_e,dry_e)
        dry_after=float(score(val,vb))
        print(f'[levelshape_{tag}_dry] 마른 날 구간 {DRY_EDGES} 계수 '+' '.join(f'{dry_table[j]:.4f}' for j in sorted(dry_table))+f' (λ {DRY_LAMBDA}), 내부 {band_after:.5f} → {dry_after:.5f} (같은 해 적합)',flush=True)
        LR['dry']=dict(rain_mm=DRY_RAIN_MM,edges=list(DRY_EDGES),lam=DRY_LAMBDA,fit_cells=list(DRY_FIT),ratios={str(j):float(v) for j,v in dry_table.items()},
                             inner_before=band_after,inner_after=dry_after,eval_mean_dry_days=float(np.nanmean(dry_e)))
        cloud_table=_cloud_table(vb,val,clear_v)
        vb,eb=_cloud_apply(vb,cloud_table,clear_v),_cloud_apply(eb,cloud_table,clear_e)
        cloud_after=float(score(val,vb))
        print(f'[levelshape_{tag}_cloud] 구름 k {CLOUD_K} × 고도대 {CLOUD_ELEV} 계수 '+' '.join(f'{cloud_table[j]:.4f}' for j in sorted(cloud_table))+f' (λ {CLOUD_LAMBDA}), 내부 {dry_after:.5f} → {cloud_after:.5f} (같은 해 적합)',flush=True)
        LR['cloud']=dict(k_window=list(CLOUD_K),elevation_edges=list(CLOUD_ELEV),lam=CLOUD_LAMBDA,ratios={str(j):float(v) for j,v in cloud_table.items()},
                               inner_before=dry_after,inner_after=cloud_after)
        dew_v,dew_e=_dew_cover(vb),_dew_cover(eb)
        dew_ratio=_dew_table(vb,val,clear_v,dew_v)
        vb,eb=_dew_apply(vb,dew_ratio,clear_v,dew_v),_dew_apply(eb,dew_ratio,clear_e,dew_e)
        dew_after=float(score(val,vb))
        print(f'[levelshape_{tag}_dew] 이슬 아침(밤 습도 > {DEW_RH}%) 계수 r={dew_ratio:.4f} (λ {DEW_LAMBDA}), 내부 {cloud_after:.5f} → {dew_after:.5f} (같은 해 적합)',flush=True)
        LR['dew']=dict(rh=DEW_RH,max_elevation=DEW_ELEV,k_min=DEW_K,lam=DEW_LAMBDA,ratio=float(dew_ratio),inner_before=cloud_after,inner_after=dew_after)
        return vb,eb,LR

    vb,eb,LAST_RUN['post_ens']=_post_chain(vb,eb,'ens')
    vb_a,eb_a,LAST_RUN['post_ens600']=_post_chain(vb_a,eb_a,'ens600')
    pools={}
    for k,tag in ((0,'pool'),(1,'pool01')):                          # pool 판: seed 0 / seed 0·1 평균 신경망
        sel=_select(inner[k],pack,inner_laws[k],val,vp_plain,score)
        v=_mix(inner[k],pack,inner_laws[k],val,vp_plain,sel['level_weights'],sel['shape_weights'])
        e=_mix(outer[k],pack,outer_laws[k],ev,ep_plain,sel['level_weights'],sel['shape_weights'])
        gc.collect()
        LAST_RUN[f'{tag}_selection']=sel
        v,e,LAST_RUN[f'post_{tag}']=_post_chain(v,e,tag)
        pools[tag]=(v,e)
    for tag,(nn_i,nn_o,law_i,law_o,vp,ep) in {'c3':(inner[0],outer[0],inner_laws[0],outer_laws[0],vp2_plain,ep2_plain),
                                              'bday':(inn_b,out_b,inner_laws_b,outer_laws_b,vp_plain,ep_plain)}.items():
        sel=_select(nn_i,pack,law_i,val,vp,score)
        v=_mix(nn_i,pack,law_i,val,vp,sel['level_weights'],sel['shape_weights'])
        e=_mix(nn_o,pack,law_o,ev,ep,sel['level_weights'],sel['shape_weights'])
        gc.collect()
        LAST_RUN[f'{tag}_selection']=sel
        v,e,LAST_RUN[f'post_{tag}']=_post_chain(v,e,tag)
        pools[tag]=(v,e)
    LAST_RUN['pool_inner']={t:float(score(val,p[0])) for t,p in pools.items()}
    ens_inner,ens600_inner=float(score(val,vb)),float(score(val,vb_a))
    _dump_families(dict(ens=vb,ens600=vb_a,**{t:pools[t][0] for t in ('pool','pool01','c3','bday')}),
                   dict(ens=eb,ens600=eb_a,**{t:pools[t][1] for t in ('pool','pool01','c3','bday')}),val,ev,score,origin)   # 계열별 예측 저장 (예측 값은 바뀌지 않음)
    vb=_level_multi([vb,vb_a],[vb,vb_a]+[pools[t][0] for t in ('pool','pool01','c3','bday')],val)
    eb=_level_multi([eb,eb_a],[eb,eb_a]+[pools[t][1] for t in ('pool','pool01','c3','bday')],ev)
    pair_inner=float(score(val,vb))
    clear_v,clear_e=_hgb_grid(vb,val,val['inner_cs_cf'].to_numpy(dtype=float)),_hgb_grid(eb,ev,ev['cs_cf'].to_numpy(dtype=float))
    cloud2=_cloud_table(vb,val,clear_v)
    vb,eb=_cloud_apply(vb,cloud2,clear_v,CLOUD2_LAMBDA),_cloud_apply(eb,cloud2,clear_e,CLOUD2_LAMBDA)
    cloud2_inner=float(score(val,vb))
    weekend=_weekend_table(vb,val,clear_v)                          # 주말 출력 제어 보정 (결합 예측의 내부 해로 맞춤)
    vb,eb=_weekend_apply(vb,weekend,clear_v),_weekend_apply(eb,weekend,clear_e)
    snow_v,snow_e=_snow_cover(vb),_snow_cover(eb)
    snow2=_snow2_table(vb,val,clear_v,snow_v)                       # 옅은 눈 덮임·흐린 칸 보정
    vb,eb=_snow2_apply(vb,snow2,clear_v,snow_v),_snow2_apply(eb,snow2,clear_e,snow_e)
    snow2_inner=float(score(val,vb))
    tfield=_tilt_field(pack)                                        # 시간 모양 기울이기 (내부 해 맞춤)
    tilt=_tilt_fit(vb,val,pack,tfield)
    vb,eb=_tilt_apply(vb,tilt,pack,tfield),_tilt_apply(eb,tilt,pack,tfield)
    del tfield
    tilt_inner=float(score(val,vb))
    eve=_eve_table(vb,val)                                          # 저녁 17~20시 배율 (내부 해 맞춤)
    vb,eb=_eve_apply(vb,eve),_eve_apply(eb,eve)
    eve_inner=float(score(val,vb))
    final_inner=float(score(val,vb))
    wx_before=final_inner
    wx=_wx_fit(vb,val)                                              # 외부 예보 사후 보정 여섯 개 (내부 해 맞춤)
    if wx is not None:
        vb,eb=_wx_apply(vb,val,wx),_wx_apply(eb,ev,wx)
        final_inner=float(score(val,vb))
        print(f'[levelshape_wx] 겨울 연무 (a {wx["aod"][0]:+.3f}, b {wx["aod"][1]:+.2f}) · 겨울 하층운 (a {wx["lowc"][0]:+.2f}, b {wx["lowc"][1]:+.2f}) · '
              f'건조한 날 {wx["dry"]:.3f} · 맑아지는 추세 {wx["trend"]:.3f} (λ {WX_LAMBDA}) 내부 {wx_before:.5f} → {final_inner:.5f} (같은 해 적합)',flush=True)
    print(f'[levelshape_small] 옅은 눈 뒤 {snow2_inner:.5f} → 모양 기울이기 (α {tilt["alpha"]}) {tilt_inner:.5f} → 저녁 '+' '.join(f'{h}시{"여름" if m else "겨울"} {a:.4f}' for (h,m),a in eve.items())+f' {final_inner:.5f} (같은 해 적합)',flush=True)
    print(f'[levelshape_pair] ens {ens_inner:.5f}, ens600 {ens600_inner:.5f}, pool {LAST_RUN["pool_inner"]} → 총량 6계열·모양 2계열 {pair_inner:.5f} '
          f'→ 2차 구름 ' + ' '.join(f'{cloud2[j]:.4f}' for j in sorted(cloud2)) + f' (λ {CLOUD2_LAMBDA}) {cloud2_inner:.5f} → 주말 {weekend:.4f} → 옅은 눈 {snow2:.4f} {final_inner:.5f}',flush=True)
    LAST_RUN['pair']=dict(ens_inner=ens_inner,ens600_inner=ens600_inner,pair_inner=pair_inner,cloud2={str(j):float(v) for j,v in cloud2.items()},cloud2_inner=cloud2_inner,weekend=float(weekend),snow2=float(snow2),final_inner=final_inner)
    LAST_RUN['small']=dict(snow2_inner=snow2_inner,tilt_inner=tilt_inner,tilt_alpha=tilt['alpha'],tilt_lambda=TILT_LAMBDA,eve={f'{h}-{"summer" if m else "winter"}':float(a) for (h,m),a in eve.items()},eve_lambda=EVE_LAMBDA,eve_inner=eve_inner,wx=wx,final_inner=final_inner)
    vb,eb=_fsm_apply(vb,clear_v),_fsm_apply(eb,clear_e)
    fsm_inner=float(score(val,vb))
    print(f'[levelshape_fsm] 날 합 보존 평활 a {FSM_A} 내부 {final_inner:.5f} → {fsm_inner:.5f} (맞춘 계수 없음)',flush=True)
    LAST_RUN['fsm']=dict(a=FSM_A,before_inner=final_inner,after_inner=fsm_inner)
    _dump_families(dict(ens=vb),dict(ens=eb),val,ev,score,origin,'final.npz')   # 내부 해·평가 기간 최종 예측 저장
    _json(_origin_dir(origin)/'run.json',LAST_RUN)
    return vb,eb


# ---------------------------------------------------------------- 눈 손실 (모듈 위 눈 덮임, Marion 2013 / pvlib.snow 방식)
_snow_T0 = pd.Timestamp('2021-01-01 01:00', tz='Asia/Seoul')
SNOW_THR = 1.0          # 직전 3시간 B 예보 강설합(cm) 이 이 값 이상이면 덮임 1
SNOW_TILT = 25.0        # 미끄러짐 속도 0.197·sin(tilt) /시간 (Marion 2013)
SNOW_MONTHS = (12, 1, 2, 3)  # 국내 눈 기간 (월)
SNOW_ALPHAS = tuple(np.round(np.arange(0, 0.46, 0.05), 2))
_snow_memo = {}


def _snow_station_cover():
    """B 지점별 시각 덮임 [지점, 시각] — 17시 회차 예보(각 대상일)를 2021-01-01 부터 이어 적분 (D 값은 D-1 17시 발행분까지만 사용)."""
    key = (SNOW_THR, SNOW_TILT)
    if key in _snow_memo:
        return _snow_memo[key]
    data = ROOT / 'OIBC_2026_DATA' / 'handover 2' / '01_participant_dataset'
    cols = ['wb_station', 'round', 'ts', 'wb_snow', 'wb_temp', 'wb_cloud']
    d = pd.concat([pd.read_parquet(data / s / 'forecast_wb.parquet', columns=cols) for s in ('train', 'test') if (data / s / 'forecast_wb.parquet').exists()])
    d = d[d['round'] == 17].drop_duplicates(['wb_station', 'ts'])
    names = sorted(d.wb_station.unique())
    nt = int((d.ts.max() - _snow_T0) // pd.Timedelta(hours=1)) + 1
    si = pd.Index(names).get_indexer(d.wb_station); ti = ((d.ts - _snow_T0) // pd.Timedelta(hours=1)).to_numpy()
    ok = ti >= 0
    cube = {}
    for v in ('snow', 'temp', 'cloud'):
        a = np.full((len(names), nt), np.nan, np.float32); a[si[ok], ti[ok]] = d[f'wb_{v}'].to_numpy()[ok]; cube[v] = a
    sites = pd.read_csv(data / 'sites.csv')
    m = sites.groupby('wb_station')[['lat', 'lon']].mean().reindex(names)
    lat = np.deg2rad(m.lat.fillna(sites.lat.mean()).to_numpy())[:, None]; lon = m.lon.fillna(sites.lon.mean()).to_numpy()[:, None]
    axis = (_snow_T0 + pd.to_timedelta(np.arange(nt), unit='h') - pd.Timedelta(minutes=30)).tz_convert('UTC')
    doy = axis.dayofyear.to_numpy(); hr = (axis.hour + axis.minute / 60).to_numpy()
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.deg2rad((hr * 60 + eqt)[None] / 4 + lon - 180)
    se = np.clip(np.sin(lat) * np.sin(decl)[None] + np.cos(lat) * np.cos(decl)[None] * np.cos(ha), 0, None)
    poa = 1000 * se * (1 - 0.75 * (np.nan_to_num(cube['cloud'], nan=50) / 100) ** 3.4)
    sn = np.nan_to_num(cube['snow']); z = np.zeros((sn.shape[0], 1), sn.dtype)
    s3 = sn + np.concatenate([z, sn[:, :-1]], 1) + np.concatenate([z, z, sn[:, :-2]], 1)   # 직전 3시간 합 (앞은 0 채움, 순환 없음)
    melt = (np.nan_to_num(cube['temp'], nan=0) + poa / 80) > 0
    slide = 0.197 * np.sin(np.deg2rad(SNOW_TILT))
    cov = np.zeros((len(names), nt), np.float32); c = np.zeros(len(names), np.float32)
    for t in range(nt):
        c = np.where(s3[:, t] >= SNOW_THR, 1.0, np.where(melt[:, t], np.maximum(c - slide, 0), c))
        cov[:, t] = c
    # 발전소 = 자기 지점과 인근 8지점(자기 제외, 발전소 좌표 haversine) 평균의 평균
    la, lo = np.deg2rad(sites.lat.to_numpy(float)), np.deg2rad(sites.lon.to_numpy(float))
    h = np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2
    dist = 2 * 6371 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    code = pd.Index(names).get_indexer(sites.wb_station)
    plant = np.zeros((len(sites), nt), np.float32)
    for s in range(len(sites)):
        near = np.array([dist[s, code == j].min() if (code == j).any() else np.inf for j in range(len(names))])
        near[code[s]] = np.inf
        plant[s] = (cov[code[s]] + cov[np.argsort(near, kind='stable')[:8]].mean(0)) / 2
    out = (pd.Index(sites.site_id.astype(str)), plant)
    _snow_memo[key] = out
    return out


def _snow_cover(bundle):
    """묶음 축(시각 × 발전소)의 덮임, 눈 기간 밖 0."""
    ids, plant = _snow_station_cover()
    ts = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    ti = ((ts - _snow_T0) // pd.Timedelta(hours=1)).to_numpy()
    si = ids.get_indexer(pd.Index(np.asarray(bundle['site_ids']).astype(str)))
    if (si < 0).any() or (ti < 0).any() or (ti >= plant.shape[1]).any():
        raise ValueError('Snow cover table does not cover the bundle axes')
    month = (ts - pd.Timedelta(hours=1)).month.to_numpy()
    return plant[si[None, :], ti[:, None]] * np.isin(month, SNOW_MONTHS)[:, None]


def _snow_apply(bundle, cover, alpha, memo):
    """집합 g·시각 t 예측 × (1 − α · Σ_s cov·point·cap / Σ_s point·cap), 발전소 점 예측 × (1 − α·cov)."""
    point = np.asarray(bundle['point_cf'], float)
    cap = np.asarray(bundle['cap_kw'], float)
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = np.arange(len(point)) if time_indices is None else np.asarray(time_indices, dtype=int)
        mask = np.ones((len(sel), len(cap)), bool) if site_mask is None else np.asarray(site_mask, bool)
        key = (codes.tobytes(), sel.tobytes(), np.packbits(mask).tobytes())
        if key not in memo:
            memo[key] = np.asarray(base(codes, site_mask=mask, time_indices=sel), float)
        w = np.maximum(point[sel], 0) * cap * mask
        cb = np.stack([(w[:, codes == g] * cover[sel][:, codes == g]).sum(1) / np.maximum(w[:, codes == g].sum(1), 1e-9) for g in (0, 1)], 1)
        return memo[key] * (1 - alpha * cb)
    out = dict(bundle)
    out['group_query'] = group_query
    out['point_cf'] = point * (1 - alpha * cover)
    for k in ('quantile_cf', 'quantiles_cf'):
        if k in bundle:
            out[k] = np.asarray(bundle[k], float) * (1 - alpha * cover)[..., None]
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)     # 보정 전 시나리오를 다른 소비자가 쓰지 않게
    out['snow_alpha'] = alpha
    return out


# ---------------------------------------------------------------- 해 뜰/질 녘 모양 (전체 합 기준, 고도 < 15° 시각만)
EDGE_LAMBDA = 0.5         # 계수 줄임 (고정값)
EDGE_MAX_ELEV = 20.0      # 발전소 중심(36°N, 127.8°E) 태양 고도가 이 값 미만인 시각에만 적용
EDGE_CLIP = (0.5, 1.5)    # 보정 계수의 고정 허용 범위
_edge_LAT, _edge_LON = 36.0, 127.8


def _edge_elev(ts_kst):
    mid = pd.DatetimeIndex(ts_kst).tz_convert('UTC') - pd.Timedelta(minutes=30)
    doy = mid.dayofyear.to_numpy(); hr = (mid.hour + mid.minute / 60).to_numpy()
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.deg2rad((hr * 60 + eqt + 4 * _edge_LON) / 4 - 180); la = np.deg2rad(_edge_LAT)
    return np.rad2deg(np.arcsin(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)))


def _edge_weights_k(ts_kst):
    """평가 구간 가중은 학습 구간 평균 SMP × (11~15시 3, 그 밖 1)로 만든다. 평가 기간 가격은 읽지 않는다."""
    data = ROOT / 'OIBC_2026_DATA' / 'handover 2' / '01_participant_dataset'
    mean = float(pd.read_csv(data / 'train' / 'smp.csv').smp.astype(float).mean())
    return mean * np.where((ts_kst.hour >= 11) & (ts_kst.hour <= 15), 3., 1.)


def _edge_weights(ts_kst):
    """정산 가격 가중 = SMP × (11~15시 3, 그 밖 1) — 집합 단계 정산과 같은 규칙 (가중 중앙값용)."""
    data = ROOT / 'OIBC_2026_DATA' / 'handover 2' / '01_participant_dataset'
    smp = pd.read_csv(data / 'train' / 'smp.csv')   # 학습 기간 값만 (평가 기간 시각은 빈 값)
    t = pd.DatetimeIndex(pd.to_datetime(smp.ts, utc=True)).tz_convert('Asia/Seoul')
    w = pd.Series(smp.smp.to_numpy(float) * np.where((t.hour >= 11) & (t.hour <= 15), 3., 1.), index=t)
    w = w[~w.index.duplicated()]
    return w.reindex(ts_kst).to_numpy(float)


def _edge_wmed(r, w):
    o = np.argsort(r); c = np.cumsum(w[o])
    return float(r[o][np.searchsorted(c, c[-1] / 2)])


def _edge_table(bundle, rows):
    """내부 해 전체 합(실적 있는 칸) 실적/예측 의 (월, 시각 칸) 가중 중앙값 ÷ 월 가중 중앙값. 표본 5 미만 칸 제외."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = rows.cf.to_numpy(float)
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](np.zeros(len(sites), np.int8), site_mask=mask, time_indices=chosen), float)[:, 0]
    t = axis[chosen]; slot = t - pd.Timedelta(hours=1)
    d = pd.DataFrame({'m': slot.month, 'h': slot.hour, 'A': A, 'P': P, 'w': _edge_weights(t) * P})
    d = d[(d.P > 1) & np.isfinite(d.w)]
    d['r'] = d.A / d.P
    fm = {m: _edge_wmed(g.r.to_numpy(), g.w.to_numpy()) for m, g in d.groupby('m')}
    return {(m, h): _edge_wmed(g.r.to_numpy(), g.w.to_numpy()) / fm[m] for (m, h), g in d.groupby(['m', 'h']) if len(g) >= 5}


def _edge_apply(bundle, table):
    """시각 계수 = 1 + λ(표 값 − 1) (고도 < 15° 이고 표에 있는 칸), 그 밖 1 — 두 집합·모든 발전소에 같은 계수."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    slot = axis - pd.Timedelta(hours=1)
    raw = np.array([table.get((m, h), 1.0) for m, h in zip(slot.month, slot.hour)])
    fac = np.where(_edge_elev(axis) < EDGE_MAX_ELEV, np.clip(1 + EDGE_LAMBDA * (raw - 1), EDGE_CLIP[0], EDGE_CLIP[1]), 1.0)
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        sel = np.arange(len(fac)) if time_indices is None else np.asarray(time_indices, dtype=int)
        return np.asarray(base(codes, site_mask=site_mask, time_indices=time_indices), float) * fac[sel][:, None]
    out = dict(bundle)
    out['group_query'] = group_query
    out['point_cf'] = np.asarray(bundle['point_cf'], float) * fac[:, None]
    for k in ('quantile_cf', 'quantiles_cf'):
        if k in bundle:
            out[k] = np.asarray(bundle[k], float) * fac[:, None, None]
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['edge_factor'] = fac
    return out


# ---------------------------------------------------------------- 예측 맑음 띠 수준 보정
BAND_K = (0.1, 0.2)       # 집합 예측 / 집합 청천값 띠 (미리 정함)
BAND_LAMBDA = 1.0


def _band_table(bundle, rows, clear):
    """내부 해 전체 합(실적 있는 칸): 띠 칸 실적/예측 가중 중앙값 ÷ 고도 > 0 전 칸 가중 중앙값 (가중 = 정산 가격 × 예측)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = rows.cf.to_numpy(float)
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](np.zeros(len(sites), np.int8), site_mask=mask, time_indices=chosen), float)[:, 0]
    C = (np.where(mask, np.nan_to_num(clear[chosen]), 0.) * cap).sum(1)
    t = axis[chosen]
    w = _edge_weights(t) * P
    k = np.where(C > 1e-6, P / np.maximum(C, 1e-9), np.nan)
    ok = (P > 1) & np.isfinite(w) & (_edge_elev(t) > 0) & np.isfinite(k)
    band = ok & (k >= BAND_K[0]) & (k < BAND_K[1])
    return _edge_wmed(A[band] / P[band], w[band]) / _edge_wmed(A[ok] / P[ok], w[ok])


def _band_apply(bundle, ratio, clear):
    """집합·시각 예측 맑음이 띠 안이고 고도 > 0 인 칸에 1 + λ(r − 1)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    up = _edge_elev(axis) > 0
    cap = np.asarray(bundle['cap_kw'], float)
    factor = 1 + BAND_LAMBDA * (ratio - 1)
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = np.arange(len(axis)) if time_indices is None else np.asarray(time_indices, dtype=int)
        mask = np.ones((len(sel), len(cap)), bool) if site_mask is None else np.asarray(site_mask, bool)
        g = np.asarray(base(codes, site_mask=mask, time_indices=sel), float)
        e = np.where(mask, np.nan_to_num(clear[sel]), 0.) * cap
        c = np.stack([e[:, codes == q].sum(1) for q in (0, 1)], 1)
        k = np.where(c > 1e-6, g / np.maximum(c, 1e-9), np.nan)
        hit = up[sel][:, None] & (k >= BAND_K[0]) & (k < BAND_K[1])
        return np.where(hit, g * factor, g)
    out = dict(bundle)
    out['group_query'] = group_query
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['band_ratio'] = ratio
    return out


# ---------------------------------------------------------------- 비 뒤 마른 날 수 수준 보정
DRY_RAIN_MM = 5.0         # B 17시 회차 대상일 강수 합(mm) 이 이 값 이상이면 젖은 날 (고정값)
DRY_EDGES = (2, 5, 10)    # 연속 마른 날 수 구간 경계 (고정값)
DRY_LAMBDA = 0.5          # 계수 줄임 (고정값)
DRY_FIT = (15.0, 0.4)     # 맞춤·적용 칸: 중심 태양 고도 > 15° 이고 집합 예측 맑음 k > 0.4
_dry_memo = {}


def _dry_site_days():
    """(발전소 id, 날 축, [발전소, 날] 연속 마른 날 수). 날 d 의 강수 합 = d 의 17시 회차(d-1 17시 발행) B 예보 ts−1시간이 d 인 칸 합.
    날 d 의 값은 d 이전 날들의 젖음만 센다 (d 자신 제외). 예보가 없는 날은 젖지 않은 날로 센다."""
    if 'dry' in _dry_memo:
        return _dry_memo['dry']
    data = ROOT / 'OIBC_2026_DATA' / 'handover 2' / '01_participant_dataset'
    d = pd.concat([pd.read_parquet(data / s / 'forecast_wb.parquet', columns=['wb_station', 'round', 'ts', 'wb_rain'])
                   for s in ('train', 'test') if (data / s / 'forecast_wb.parquet').exists()])
    d = d[d['round'] == 17].drop_duplicates(['wb_station', 'ts'])
    day = (pd.DatetimeIndex(d.ts).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)).normalize().tz_localize(None)
    rain = d.assign(day=day).groupby(['wb_station', 'day']).wb_rain.sum(min_count=1).unstack('day')
    days = pd.date_range(rain.columns.min(), rain.columns.max(), freq='D')
    wet = rain.reindex(columns=days).to_numpy(dtype=float) >= DRY_RAIN_MM
    dry = np.zeros(wet.shape, np.float32)
    run = np.zeros(wet.shape[0], np.float32)
    for j in range(wet.shape[1]):
        dry[:, j] = run
        run = np.where(wet[:, j], 0, run + 1)
    sites = pd.read_csv(data / 'sites.csv')
    code = rain.index.get_indexer(sites.wb_station)
    plant = np.where(code[:, None] >= 0, dry[np.maximum(code, 0)], np.nan)
    out = (pd.Index(sites.site_id.astype(str)), days, plant)
    _dry_memo['dry'] = out
    return out


def _dry_cover(bundle):
    """묶음 축 [시각, 발전소] 의 마른 날 수 (시각의 대상일 = ts − 1시간의 날짜)."""
    ids, days, plant = _dry_site_days()
    ts = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    di = days.get_indexer((ts - pd.Timedelta(hours=1)).normalize().tz_localize(None))
    si = ids.get_indexer(pd.Index(np.asarray(bundle['site_ids']).astype(str)))
    if (si < 0).any() or (di < 0).any():
        raise ValueError('Dry-day table does not cover the bundle axes')
    return plant[si[None, :], di[:, None]]


def _dry_group(dry, mask, cap, codes):
    """[시각, 집합] 용량 가중 평균 마른 날 수 (site_mask 발전소, 값 없는 발전소 제외)."""
    w = np.where(mask & np.isfinite(dry), cap, 0.)
    v = np.nan_to_num(dry)
    return np.stack([(v * w)[:, codes == g].sum(1) / np.maximum(w[:, codes == g].sum(1), 1e-9) for g in (0, 1)], 1)


def _dry_table(bundle, rows, clear, dry):
    """내부 해 전체 합(실적 있는 칸): 고도 > 15°·k > 0.4 칸의 마른 날 구간별 실적/예측 가중 중앙값 ÷ 그 칸 전체 가중 중앙값.
    가중 = 정산 가격 × 예측. 표본 5 미만 구간은 1."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = rows.cf.to_numpy(float)
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    zero = np.zeros(len(sites), np.int8)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](zero, site_mask=mask, time_indices=chosen), float)[:, 0]
    C = (np.where(mask, np.nan_to_num(clear[chosen]), 0.) * cap).sum(1)
    G = _dry_group(dry[chosen], mask, cap, zero)[:, 0]
    t = axis[chosen]
    w = _edge_weights(t) * P
    k = np.where(C > 1e-6, P / np.maximum(C, 1e-9), np.nan)
    ok = (P > 1) & np.isfinite(w) & (_edge_elev(t) > DRY_FIT[0]) & (k > DRY_FIT[1])
    b = np.digitize(G, DRY_EDGES)
    ref = _edge_wmed(A[ok] / P[ok], w[ok])
    out = {}
    for j in range(len(DRY_EDGES) + 1):
        m = ok & (b == j)
        out[j] = _edge_wmed(A[m] / P[m], w[m]) / ref if m.sum() >= 5 else 1.0
    return out


def _dry_apply(bundle, table, clear, dry):
    """집합·시각 예측 맑음 k > 0.4 이고 중심 고도 > 15° 인 칸에 1 + λ(그 집합 마른 날 구간 계수 − 1)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    high = _edge_elev(axis) > DRY_FIT[0]
    cap = np.asarray(bundle['cap_kw'], float)
    factor = np.array([1 + DRY_LAMBDA * (table.get(j, 1.0) - 1) for j in range(len(DRY_EDGES) + 1)])
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = np.arange(len(axis)) if time_indices is None else np.asarray(time_indices, dtype=int)
        mask = np.ones((len(sel), len(cap)), bool) if site_mask is None else np.asarray(site_mask, bool)
        g = np.asarray(base(codes, site_mask=mask, time_indices=sel), float)
        e = np.where(mask, np.nan_to_num(clear[sel]), 0.) * cap
        c = np.stack([e[:, codes == q].sum(1) for q in (0, 1)], 1)
        k = np.where(c > 1e-6, g / np.maximum(c, 1e-9), np.nan)
        G = _dry_group(dry[sel], mask, cap, codes)
        hit = high[sel][:, None] & (k > DRY_FIT[1])
        return np.where(hit, g * factor[np.digitize(G, DRY_EDGES)], g)
    out = dict(bundle)
    out['group_query'] = group_query
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['dry_ratios'] = table
    return out


# ---------------------------------------------------------------- 구름 칸 태양 고도 수준 보정
CLOUD_K = (0.25, 0.55)      # 집합 예측 맑음 k 창
CLOUD_ELEV = (15, 30, 45, 60)   # 중심 태양 고도대 경계: 15~30 / 30~45 / 45~60 / ≥ 60 (15 미만은 바꾸지 않음)
CLOUD_LAMBDA = 0.75         # 계수 줄임


def _cloud_table(bundle, rows, clear):
    """내부 해 전체 합(실적 있는 칸, 띠·마른 날 보정까지 한 예측): 고도대별 k 창 칸 실적/예측 가중 중앙값 ÷ 고도 > 0 전 칸 가중 중앙값.
    가중 = 정산 가격 × 예측. 표본 20 미만 고도대는 1."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = rows.cf.to_numpy(float)
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](np.zeros(len(sites), np.int8), site_mask=mask, time_indices=chosen), float)[:, 0]
    C = (np.where(mask, np.nan_to_num(clear[chosen]), 0.) * cap).sum(1)
    t = axis[chosen]
    elev = _edge_elev(t)
    w = _edge_weights(t) * P
    k = np.where(C > 1e-6, P / np.maximum(C, 1e-9), np.nan)
    ok = (P > 1) & np.isfinite(w) & (elev > 0) & np.isfinite(k)
    ref = _edge_wmed(A[ok] / P[ok], w[ok])
    band = np.digitize(elev, CLOUD_ELEV)
    win = ok & (elev > CLOUD_ELEV[0]) & (k >= CLOUD_K[0]) & (k < CLOUD_K[1])
    out = {}
    for j in range(1, len(CLOUD_ELEV) + 1):
        m = win & (band == j)
        out[j] = _edge_wmed(A[m] / P[m], w[m]) / ref if m.sum() >= 20 else 1.0
    return out


def _cloud_apply(bundle, table, clear, lam=None):
    """집합·시각 예측 맑음 k 가 창 안이고 중심 고도 > 15° 인 칸에 1 + λ(그 고도대 계수 − 1)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    elev = _edge_elev(axis)
    band = np.digitize(elev, CLOUD_ELEV)
    lam = CLOUD_LAMBDA if lam is None else lam
    fac_t = np.array([1 + lam * (table.get(j, 1.0) - 1) if j >= 1 else 1.0 for j in band])
    cap = np.asarray(bundle['cap_kw'], float)
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = np.arange(len(axis)) if time_indices is None else np.asarray(time_indices, dtype=int)
        mask = np.ones((len(sel), len(cap)), bool) if site_mask is None else np.asarray(site_mask, bool)
        g = np.asarray(base(codes, site_mask=mask, time_indices=sel), float)
        e = np.where(mask, np.nan_to_num(clear[sel]), 0.) * cap
        c = np.stack([e[:, codes == q].sum(1) for q in (0, 1)], 1)
        k = np.where(c > 1e-6, g / np.maximum(c, 1e-9), np.nan)
        hit = (band[sel] >= 1)[:, None] & (k >= CLOUD_K[0]) & (k < CLOUD_K[1])
        return np.where(hit, g * fac_t[sel][:, None], g)
    out = dict(bundle)
    out['group_query'] = group_query
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['cloud_ratios'] = table
    return out


# ---------------------------------------------------------------- 이슬 아침 수준 보정
DEW_RH = 85.0               # 대상일 1~6시(칸 0..5) B 예보 상대습도(%) 평균이 이보다 크면 이슬 아침
DEW_ELEV = 30.0             # 중심 태양 고도 < DEW_ELEV 이고 11시(칸) 이전·k > DEW_K 인 아침 칸만
DEW_K = 0.3
DEW_LAMBDA = 0.5            # 계수 줄임
_dew_memo = {}


def _dew_site_days():
    """(발전소 id, 날 축, [발전소, 날] 1~6시 B 17시 회차 상대습도 평균). 날 d 값은 d 의 17시 회차(d-1 17시 발행) 예보."""
    if 'rh' in _dew_memo:
        return _dew_memo['rh']
    data = ROOT / 'OIBC_2026_DATA' / 'handover 2' / '01_participant_dataset'
    d = pd.concat([pd.read_parquet(data / s / 'forecast_wb.parquet', columns=['wb_station', 'round', 'ts', 'wb_rel_hum'])
                   for s in ('train', 'test') if (data / s / 'forecast_wb.parquet').exists()])
    d = d[d['round'] == 17].drop_duplicates(['wb_station', 'ts'])
    slot = pd.DatetimeIndex(d.ts).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)
    d = d.assign(day=slot.normalize().tz_localize(None), hour=slot.hour)
    rh = d[d.hour <= 5].groupby(['wb_station', 'day']).wb_rel_hum.mean().unstack('day')
    days = pd.date_range(rh.columns.min(), rh.columns.max(), freq='D')
    rh = rh.reindex(columns=days)
    sites = pd.read_csv(data / 'sites.csv')
    code = rh.index.get_indexer(sites.wb_station)
    vals = rh.to_numpy(dtype=float)
    plant = np.where(code[:, None] >= 0, vals[np.maximum(code, 0)], np.nan)
    out = (pd.Index(sites.site_id.astype(str)), days, plant)
    _dew_memo['rh'] = out
    return out


def _dew_cover(bundle):
    """묶음 축 [시각, 발전소] 의 그날 밤 상대습도 평균."""
    ids, days, plant = _dew_site_days()
    ts = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    di = days.get_indexer((ts - pd.Timedelta(hours=1)).normalize().tz_localize(None))
    si = ids.get_indexer(pd.Index(np.asarray(bundle['site_ids']).astype(str)))
    if (si < 0).any() or (di < 0).any():
        raise ValueError('Dew table does not cover the bundle axes')
    return plant[si[None, :], di[:, None]]


def _dew_morning(axis):
    slot = axis - pd.Timedelta(hours=1)
    elev = _edge_elev(axis)
    return (elev > 0) & (elev < DEW_ELEV) & (slot.hour.to_numpy() <= 11)


def _dew_table(bundle, rows, clear, rh):
    """내부 해 전체 합(실적 있는 칸): 아침 칸(k > DEW_K) 중 이슬 아침 칸 실적/예측 가중 중앙값 ÷ 아침 칸 전체 가중 중앙값."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = rows.cf.to_numpy(float)
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    zero = np.zeros(len(sites), np.int8)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](zero, site_mask=mask, time_indices=chosen), float)[:, 0]
    C = (np.where(mask, np.nan_to_num(clear[chosen]), 0.) * cap).sum(1)
    G = _dry_group(rh[chosen], mask, cap, zero)[:, 0]
    t = axis[chosen]
    w = _edge_weights(t) * P
    k = np.where(C > 1e-6, P / np.maximum(C, 1e-9), np.nan)
    ok = (P > 1) & np.isfinite(w) & _dew_morning(t) & (k > DEW_K)
    hit = ok & (G > DEW_RH)
    if hit.sum() < 20:
        return 1.0
    return _edge_wmed(A[hit] / P[hit], w[hit]) / _edge_wmed(A[ok] / P[ok], w[ok])


def _dew_apply(bundle, ratio, clear, rh):
    """집합 이슬 아침(그 집합 용량 가중 밤 습도 > DEW_RH)·아침 칸·k > DEW_K 에 1 + λ(r − 1)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    morning = _dew_morning(axis)
    cap = np.asarray(bundle['cap_kw'], float)
    factor = 1 + DEW_LAMBDA * (ratio - 1)
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = np.arange(len(axis)) if time_indices is None else np.asarray(time_indices, dtype=int)
        mask = np.ones((len(sel), len(cap)), bool) if site_mask is None else np.asarray(site_mask, bool)
        g = np.asarray(base(codes, site_mask=mask, time_indices=sel), float)
        e = np.where(mask, np.nan_to_num(clear[sel]), 0.) * cap
        c = np.stack([e[:, codes == q].sum(1) for q in (0, 1)], 1)
        k = np.where(c > 1e-6, g / np.maximum(c, 1e-9), np.nan)
        G = _dry_group(rh[sel], mask, cap, codes)
        hit = morning[sel][:, None] & (k > DEW_K) & (G > DEW_RH)
        return np.where(hit, g * factor, g)
    out = dict(bundle)
    out['group_query'] = group_query
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['dew_ratio'] = ratio
    return out


def _dump_families(fv, fe, val, ev, score, origin, fname='families.npz'):
    """내부 해·평가 기간의 계열별 집합 예측과 날 합을 저장한다. 저장 실패 시 실행은 계속한다."""
    try:
        ref = fv['ens']
        calls = []
        def probe(codes, site_mask=None, time_indices=None):
            calls.append((np.asarray(codes, dtype=np.int8).copy(), np.asarray(site_mask, dtype=bool).copy(), np.asarray(time_indices, dtype=int).copy()))
            return np.zeros((len(time_indices), 2))
        score(val, dict(ts=ref['ts'], site_ids=ref['site_ids'], cap_kw=ref['cap_kw'], point_cf=ref['point_cf'], group_query=probe))
        codes = calls[0][0]
        chosen = np.concatenate([c[2] for c in calls]); mask = np.concatenate([c[1] for c in calls])
        cap = np.asarray(ref['cap_kw'], dtype=float)
        actual = _hgb_grid(ref, val, val.cf.to_numpy(dtype=float))
        Y = np.stack([(np.where(mask, actual[chosen], 0.) * cap)[:, codes == g].sum(axis=1) for g in (0, 1)], axis=1)
        tsv = pd.DatetimeIndex(ref['ts'])
        price = (_joint_SMP.smp * _joint_SMP.k).reindex(tsv[chosen]).to_numpy(dtype=float)
        dv = _days(ref['ts']); ndv = dv.max() + 1
        av = _hgb_grid(ref, val, np.ones(len(val))) > 0
        out = dict(codes=codes, chosen=chosen, Y=Y, price=price, day_v=dv, ts_v=tsv.as_unit('ns').asi8)
        allv = np.arange(len(tsv))
        for nm, b in fv.items():
            out['v_' + nm] = np.asarray(b['group_query'](codes, site_mask=mask, time_indices=chosen), dtype=float)
            g = np.asarray(b['group_query'](codes, site_mask=av, time_indices=allv), dtype=float)
            out['vt_' + nm] = np.stack([np.bincount(dv, weights=g[:, k], minlength=ndv) for k in (0, 1)], 1)
        refe = fe['ens']
        tse = pd.DatetimeIndex(refe['ts']); de = _days(refe['ts']); nde = de.max() + 1
        ae = _hgb_grid(refe, ev, np.ones(len(ev))) > 0
        alle = np.arange(len(tse))
        out.update(day_e=de, ts_e=tse.as_unit('ns').asi8)
        for nm, b in fe.items():
            g = np.asarray(b['group_query'](codes, site_mask=ae, time_indices=alle), dtype=float)
            out['e_' + nm] = g
            out['et_' + nm] = np.stack([np.bincount(de, weights=g[:, k], minlength=nde) for k in (0, 1)], 1)
        np.savez_compressed(_origin_dir(origin) / fname, **out)
        print(f"[families] 집합 예측 저장 {sorted(fv)} → {_origin_dir(origin) / fname}", flush=True)
    except Exception as ex:
        print(f'[families] 저장 실패 {ex!r}', flush=True)

def _level_multi(shape_bundles, level_bundles, rows):
    """집합·날 총량 = level_bundles 날 합의 같은 비중 평균, 시간 모양 = shape_bundles 각자 (집합 예측 / 자기 날 합) 의 평균.
    날 합은 rows 에 행이 있는 발전소·전 시각으로 잰다."""
    ref = shape_bundles[0]
    avail = _hgb_grid(ref, rows, np.ones(len(rows))) > 0
    day = _days(ref['ts'])
    nd = day.max() + 1
    allt = np.arange(len(ref['ts']))
    cache = {}

    def totals(b, codes):
        g = np.asarray(b['group_query'](codes, site_mask=avail, time_indices=allt), float)
        return np.stack([np.bincount(day, weights=g[:, k], minlength=nd) for k in (0, 1)], 1)

    def daily(codes):
        key = codes.tobytes()
        if key not in cache:
            tot = {id(b): totals(b, codes) for b in {id(x): x for x in list(shape_bundles) + list(level_bundles)}.values()}
            cache[key] = ([tot[id(b)] for b in shape_bundles], np.mean([tot[id(b)] for b in level_bundles], axis=0))
        return cache[key]

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = allt if time_indices is None else np.asarray(time_indices, dtype=int)
        ts_, tl = daily(codes)
        out = 0.
        for b, tb in zip(shape_bundles, ts_):
            g = np.asarray(b['group_query'](codes, site_mask=site_mask, time_indices=sel), float)
            t = tb[day[sel]]
            out = out + np.where(t > 1e-6, g / np.maximum(t, 1e-9), 0.)
        return out / len(shape_bundles) * tl[day[sel]]
    out = dict(ref)
    out['group_query'] = group_query
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    return out


# ---------------------------------------------------------------- bday 계열 신경망 (장기 구성원 입력 AB2D)
_bday_DAY = slice(6, 18)   # 낮 칸 6..17 = ts 7~18시
MEMBERS_BDAY = {'A': ('neural_ab2d', None, False), 'P': ('neural_p2d', 'hour', False), 'D': ('neural_pdayd', 'day', False),
                'As': ('neural_ab2dsd', None, True), 'Ps': ('neural_p2dsd', 'hour', True), 'Ds': ('neural_pdaydsd', 'day', True)}


def _bday_pack(pack):
    """B 17시 자외선 칸 = 그날 유효 칸 최대, 운량 칸 = 그날 낮 유효 칸 평균 (24칸 모두, 유효 칸이 하나라도 있으면 유효)."""
    b = np.array(pack['b_forecast'], copy=True)
    m = np.array(pack['b_mask'], copy=True)
    uv, cloud = _nn_B_CLOUD_UV
    with _joint_warnings.catch_warnings():
        _joint_warnings.simplefilter('ignore', RuntimeWarning)
        x = np.where(m[:, :, 1, :, uv], b[:, :, 1, :, uv], np.nan)
        day_max = np.nanmax(x, axis=-1)
        x = np.where(m[:, :, 1, _bday_DAY, cloud], b[:, :, 1, _bday_DAY, cloud], np.nan)
        day_mean = np.nanmean(x, axis=-1)
    for c, v in ((uv, day_max), (cloud, day_mean)):
        ok = np.isfinite(v)
        b[:, :, 1, :, c] = np.where(ok, v, 0.0)[..., None]
        m[:, :, 1, :, c] = ok[..., None]
    return dict(pack, b_forecast=b.astype(np.float32), b_mask=m)


def _neural_bday(pack, pack_b, response, origin, start, end, siteday_raw):
    """bday 계열 구성원 6개 (seed 0): 기준 시각 전 실적이 있는 발전소 = AB2D 장기판, 없는 발전소 = neural_full."""
    full = _slim(_neural_one(pack, response, origin, start, end, 'neural_full', FULL_EPOCHS, 'constant', 'full', seed=0))
    out = {}
    for m, (name, kind, sd) in MEMBERS_BDAY.items():
        long = _slim(_neural_one(pack_b, response, origin, start, end, name, NEURAL_EPOCHS, NEURAL_SCHEDULE, 'AB2D', kind,
                                 siteday_raw if sd else None, seed=0))
        out[m] = _route(pack, origin, long, full, m)
        del long
        gc.collect()
    return out


# ---------------------------------------------------------------- 구성원 집합 예측 기억
_MEMO = {}                  # (신경망 판·결합 법칙·pack id, 집합 부호·마스크·시각 요약) → 구성원 집합 예측
_MEMO_KEEP = {}             # 열쇠의 id 가 다른 객체에 다시 쓰이지 않게 원 객체를 붙잡아 둔다


def _memo_groups(nn, bundle, law, pack, codes, mask, selected):
    """같은 신경망·결합 법칙·입력·집합 구성의 시나리오 예측을 재사용한다. 난수는 시각별 고정 seed를 쓴다."""
    codes = np.asarray(codes, dtype=np.int8)
    mask = np.asarray(mask, dtype=bool)
    selected = np.asarray(selected, dtype=np.int64)
    h = hashlib.blake2b(digest_size=16)
    for a in (codes, np.asarray(mask.shape, dtype=np.int64), np.packbits(mask, axis=None), selected):
        h.update(np.ascontiguousarray(a).tobytes())
    key = (id(bundle), id(law), id(pack), h.digest())
    if key not in _MEMO:
        _MEMO_KEEP[key[:3]] = (bundle, law, pack)
        _MEMO[key] = np.asarray(_joint_predict_groups(nn, codes, site_mask=mask, time_indices=selected, count=129, seed=20261009), dtype=float)
    return _MEMO[key].copy()


_ATTACH = {}                # (신경망 판·결합 법칙·pack id) → 결합 묶음 (읽기만 하므로 여러 판이 같이 쓴다)


def _attach_shared(bundle, pack, law):
    """읽기 전용인 확장 분위수·상태 확률 배열을 같은 신경망·입력·결합 법칙의 판들이 공유한다."""
    key = (id(bundle), id(law), id(pack))
    if key not in _ATTACH:
        _MEMO_KEEP[key] = (bundle, law, pack)
        _ATTACH[key] = _joint_attach_dependence(bundle, pack, law, conditional=True)
    return _ATTACH[key]


# ---------------------------------------------------------------- 주말 출력 제어 보정
WEEKEND_MONTHS = (3, 4, 5, 9, 10, 11)   # 경부하 계절 (봄·가을)
WEEKEND_HOURS = (10, 15)                # 정산 시각 (KST 1~24) 범위
WEEKEND_K = 0.5                         # 집합 예측 맑음 k 가 이보다 큰 칸만 (발전이 많아 출력 제어가 걸리는 칸)


def _weekend_cells(axis):
    """(주말 칸, 평일 칸): 정산 날(KST − 1시간) 기준 토·일 / 월~금 이면서 경부하 계절·한낮인 시각."""
    t = axis - pd.Timedelta(hours=1)
    hr = np.asarray(t.hour) + 1
    base = np.asarray(t.month.isin(WEEKEND_MONTHS)) & (hr >= WEEKEND_HOURS[0]) & (hr <= WEEKEND_HOURS[1])
    we = np.asarray(t.dayofweek >= 5)
    return base & we, base & ~we


def _weekend_table(bundle, rows, clear):
    """내부 해 전체 합(실적 있는 칸): k > WEEKEND_K 주말 칸 실적/예측 가중 중앙값 ÷ 같은 조건 평일 칸 가중 중앙값 (가중 = 정산 가격 × 예측, 표본 20 미만이면 1)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = rows.cf.to_numpy(float)
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](np.zeros(len(sites), np.int8), site_mask=mask, time_indices=chosen), float)[:, 0]
    C = (np.where(mask, np.nan_to_num(clear[chosen]), 0.) * cap).sum(1)
    t = axis[chosen]
    w = _edge_weights(t) * P
    k = np.where(C > 1e-6, P / np.maximum(C, 1e-9), np.nan)
    ok = (P > 1) & np.isfinite(w) & np.isfinite(k) & (k > WEEKEND_K)
    we, wd = _weekend_cells(t)
    a, b = ok & we, ok & wd
    if a.sum() < 20 or b.sum() < 20:
        return 1.0
    return float(_edge_wmed(A[a] / P[a], w[a]) / _edge_wmed(A[b] / P[b], w[b]))


def _weekend_apply(bundle, factor, clear):
    """주말 칸(경부하 계절·한낮) 중 집합·시각 예측 맑음 k > WEEKEND_K 인 칸에 factor 를 곱한다."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    we, _ = _weekend_cells(axis)
    cap = np.asarray(bundle['cap_kw'], float)
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = np.arange(len(axis)) if time_indices is None else np.asarray(time_indices, dtype=int)
        mask = np.ones((len(sel), len(cap)), bool) if site_mask is None else np.asarray(site_mask, bool)
        g = np.asarray(base(codes, site_mask=mask, time_indices=sel), float)
        e = np.where(mask, np.nan_to_num(clear[sel]), 0.) * cap
        c = np.stack([e[:, codes == q].sum(1) for q in (0, 1)], 1)
        k = np.where(c > 1e-6, g / np.maximum(c, 1e-9), np.nan)
        hit = we[sel][:, None] & (k > WEEKEND_K)
        return np.where(hit, g * factor, g)
    out = dict(bundle)
    out['group_query'] = group_query
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['weekend_factor'] = factor
    return out


# ---------------------------------------------------------------- 옅은 눈 덮임·흐린 칸 보정
SNOW2_COVER = (0.01, 0.2)   # 집합 눈 덮임 범위 (초과, 이하)
SNOW2_K = (0.05, 0.5)       # 집합 예측 맑음 k 범위 (초과, 이하)
SNOW2_LAMBDA = 1.0          # 내부 해 배율을 그대로 적용


def _snow2_group_cover(bundle, cover, codes, mask, sel):
    """집합·시각 눈 덮임 = Σ cov·point·cap / Σ point·cap (점 예측 = 묶음 point_cf)."""
    w = np.maximum(np.asarray(bundle['point_cf'], float)[sel], 0) * np.asarray(bundle['cap_kw'], float) * mask
    cv = cover[sel]
    return np.stack([(w[:, codes == g] * cv[:, codes == g]).sum(1) / np.maximum(w[:, codes == g].sum(1), 1e-9) for g in (0, 1)], 1)


def _snow2_table(bundle, rows, clear, cover):
    """내부 해 전체 합(실적 있는 칸): 덮임·k 범위 칸 실적/예측 가중 중앙값 (가중 = 정산 가격 × 예측, 표본 20 미만이면 1)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = rows.cf.to_numpy(float)
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    zero = np.zeros(len(sites), np.int8)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](zero, site_mask=mask, time_indices=chosen), float)[:, 0]
    C = (np.where(mask, np.nan_to_num(clear[chosen]), 0.) * cap).sum(1)
    w = _edge_weights(axis[chosen]) * P
    k = np.where(C > 1e-6, P / np.maximum(C, 1e-9), np.nan)
    cv = _snow2_group_cover(bundle, cover, zero, mask, chosen)[:, 0]
    m = (P > 1) & np.isfinite(w) & np.isfinite(k) & (k > SNOW2_K[0]) & (k <= SNOW2_K[1]) & (cv > SNOW2_COVER[0]) & (cv <= SNOW2_COVER[1])
    return float(_edge_wmed(A[m] / P[m], w[m])) if m.sum() >= 20 else 1.0


def _snow2_apply(bundle, factor, clear, cover, lam=None):
    """집합·시각 덮임·k 가 범위 안인 칸에 1 + λ(factor − 1)."""
    lam = SNOW2_LAMBDA if lam is None else lam
    fac = 1 + lam * (factor - 1)
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True))
    cap = np.asarray(bundle['cap_kw'], float)
    base = bundle['group_query']
    ref = dict(bundle)

    def group_query(codes, site_mask=None, time_indices=None):
        codes = np.asarray(codes, dtype=np.int8)
        sel = np.arange(len(axis)) if time_indices is None else np.asarray(time_indices, dtype=int)
        mask = np.ones((len(sel), len(cap)), bool) if site_mask is None else np.asarray(site_mask, bool)
        g = np.asarray(base(codes, site_mask=mask, time_indices=sel), float)
        e = np.where(mask, np.nan_to_num(clear[sel]), 0.) * cap
        c = np.stack([e[:, codes == q].sum(1) for q in (0, 1)], 1)
        k = np.where(c > 1e-6, g / np.maximum(c, 1e-9), np.nan)
        cv = _snow2_group_cover(ref, cover, codes, mask, sel)
        hit = (k > SNOW2_K[0]) & (k <= SNOW2_K[1]) & (cv > SNOW2_COVER[0]) & (cv <= SNOW2_COVER[1])
        return np.where(hit, g * fac, g)
    out = dict(bundle)
    out['group_query'] = group_query
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['snow2_factor'] = factor
    return out


# ---------------------------------------------------------------- 시간 모양 기울이기 (예보장 → 시각대 몫)
TILT_BINS = ((6, 9), (9, 12), (12, 15), (15, 18))   # 예보 칸 (끝 시각 − 1) 시각대 (고정값)
TILT_A = ('wa_cloud', 'wa_humidity', 'wa_rain')
TILT_B = ('wb_cloud', 'wb_uv_idx', 'wb_precip_prob', 'wb_rel_hum', 'wb_vis', 'wb_ceiling')
TILT_PC = 10
TILT_LAMBDA = 0.5
TILT_ALPHAS = (1000, 1e4, 1e5)   # 능선 α 후보
TILT_BLOCK = 28             # 능선 α 교차검증 날 블록
TILT_MIN_KWH = 50.          # 맞춤에 쓰는 날: 예측 시각대 합 > 이 값
TILT_BASIS = 'inner'        # 표준화·주성분 기저: 'inner' = 내부 해 날, 'history' = 내부 해 끝까지 팩 모든 날 (예보만)
_tilt_A_CH = ('wa_cloud', 'wa_temp', 'wa_humidity', 'wa_ground_press', 'wa_wind_speed', 'wa_wind_dir_sin', 'wa_wind_dir_cos', 'wa_rain', 'wa_snow')
_tilt_B_CH = ('wb_temp', 'wb_feel_temp', 'wb_wet_bulb_temp', 'wb_dew_point', 'wb_wind_speed', 'wb_wind_dir_sin', 'wb_wind_dir_cos',
              'wb_wind_gust_spd', 'wb_rel_hum', 'wb_vis', 'wb_ceiling', 'wb_uv_idx', 'wb_precip_prob', 'wb_rain_prob', 'wb_snow_prob',
              'wb_ice_prob', 'wb_total_liq', 'wb_rain', 'wb_snow', 'wb_ice', 'wb_cloud')


def _tilt_field(pack):
    """(팩 날, 지점×변수×시각대) 17시 회차 시각대 평균 − 지점 낮(칸 6~17) 평균. 값이 없으면 NaN."""
    man = pack.get('manifest', {})
    lo0, hi0 = TILT_BINS[0][0], TILT_BINS[-1][1]
    out = []
    for prov, names, vars_ in (('a', man.get('a_channels', _tilt_A_CH), TILT_A), ('b', man.get('b_channels', _tilt_B_CH), TILT_B)):
        for v in vars_:
            c = list(names).index(v)
            x = np.where(pack[f'{prov}_mask'][:, :, 1, lo0:hi0, c], pack[f'{prov}_forecast'][:, :, 1, lo0:hi0, c], np.nan)
            with np.errstate(all='ignore'):
                day = np.nanmean(x, axis=-1, keepdims=True)
                b = np.stack([np.nanmean(x[..., lo - lo0:hi - lo0], axis=-1) for lo, hi in TILT_BINS], -1) - day
            out.append(b.reshape(len(b), -1).astype(float))
    return np.concatenate(out, 1)


def _tilt_pos(pack, axis):
    """정산 시각 → (팩 날, 시각대 번호; 시각대 밖이나 팩에 없으면 −1)."""
    pos = pd.Series(np.arange(pack['times_ns'].size), index=np.asarray(pack['times_ns']).ravel()).reindex(pd.DatetimeIndex(axis).as_unit('ns').asi8).to_numpy()
    ok = np.isfinite(pos)
    p = np.where(ok, pos, 0).astype(int)
    day, slot = p // 24, p % 24
    b = np.full(len(p), -1)
    for j, (lo, hi) in enumerate(TILT_BINS):
        b[ok & (slot >= lo) & (slot < hi)] = j
    return day, b


def _tilt_solve(X, y, w, a):
    Xw = X * w[:, None]
    return np.linalg.solve(X.T @ Xw + a * np.eye(X.shape[1]), Xw.T @ y)


def _tilt_fit(bundle, rows, pack, field):
    """내부 해 전체 합(실적 있는 칸) 시각대 log 몫 오차를 예보장 주성분으로 능선 회귀 (가중 = 정산 가격 × 예측 시각대 합)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = rows.cf.to_numpy(float)
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](np.zeros(len(sites), np.int8), site_mask=mask, time_indices=chosen), float)[:, 0]
    w = np.nan_to_num(_edge_weights(axis[chosen])) * P
    day, b = _tilt_pos(pack, axis[chosen])
    m = b >= 0
    days, inv = np.unique(day[m], return_inverse=True)
    nb = len(TILT_BINS)
    Ab, Fb, Wb = (np.zeros((len(days), nb)) for _ in range(3))
    for arr, src in ((Ab, A), (Fb, P), (Wb, w)):
        np.add.at(arr, (inv, b[m]), src[m])
    Ad, Fd = Ab.sum(1, keepdims=True), Fb.sum(1, keepdims=True)
    y = np.log((Ab + 1) / (Ad + 1)) - np.log((Fb + 1) / (Fd + 1))
    H = field[np.arange(days.max() + 1)] if TILT_BASIS == 'history' else field[days]   # 표준화·주성분 기저 (실적 없이 예보만)
    H = H[np.isfinite(H).mean(1) > 0.5]
    mu, sd = np.nanmean(H, 0), np.nanstd(H, 0) + 1e-6
    ZH = np.nan_to_num((H - mu) / sd)
    m0 = ZH.mean(0)
    V = np.linalg.svd(ZH - m0, full_matrices=False)[2][:TILT_PC]
    sc = ((ZH - m0) @ V.T).std(0) + 1e-9
    del H, ZH
    Z = (np.nan_to_num((field[days] - mu) / sd) - m0) @ V.T
    X = np.c_[np.ones(len(Z)), Z / sc]
    blocks = np.arange(len(days)) // TILT_BLOCK
    coef, alpha = np.zeros((nb, X.shape[1])), []
    for j in range(nb):
        k = Fd[:, 0] > TILT_MIN_KWH
        Xk, yk, wk, bk = X[k], y[k, j], Wb[k, j] / max(Wb[k, j].mean(), 1e-12), blocks[k]
        best = None
        for a in TILT_ALPHAS:
            err = sum(np.sum(wk[bk == q] * (yk[bk == q] - Xk[bk == q] @ _tilt_solve(Xk[bk != q], yk[bk != q], wk[bk != q], a)) ** 2) for q in np.unique(bk))
            if best is None or err < best[0]:
                best = (err, a)
        coef[j] = _tilt_solve(Xk, yk, wk, best[1])
        alpha.append(best[1])
    return dict(mu=mu, sd=sd, m0=m0, V=V, sc=sc, coef=coef, alpha=alpha)


def _tilt_apply(bundle, tilt, pack, field):
    """시각대 칸 × exp(λ ŷ(날, 시각대)), 날마다 시각대 칸 전체 발전소 점 예측 합을 원래대로 (모든 발전소·두 집합에 같은 시각 계수)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    day, b = _tilt_pos(pack, axis)
    m = b >= 0
    raw = np.ones(len(axis))
    if m.any():
        Z = ((np.nan_to_num((field[day[m]] - tilt['mu']) / tilt['sd']) - tilt['m0']) @ tilt['V'].T) / tilt['sc']
        pred = (np.c_[np.ones(len(Z)), Z] * tilt['coef'][b[m]]).sum(1)
        raw[m] = np.exp(TILT_LAMBDA * pred)
    tot = np.maximum(np.asarray(bundle['point_cf'], float), 0) @ np.asarray(bundle['cap_kw'], float)
    fac = raw.copy()
    if m.any():
        d, inv = np.unique(day[m], return_inverse=True)
        s0 = np.bincount(inv, tot[m], len(d)); s1 = np.bincount(inv, tot[m] * raw[m], len(d))
        fac[m] = raw[m] * np.where(s1 > 1e-6, s0 / np.maximum(s1, 1e-9), 1.)[inv]
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        sel = np.arange(len(fac)) if time_indices is None else np.asarray(time_indices, dtype=int)
        return np.asarray(base(codes, site_mask=site_mask, time_indices=time_indices), float) * fac[sel][:, None]
    out = dict(bundle)
    out['group_query'] = group_query
    out['point_cf'] = np.asarray(bundle['point_cf'], float) * fac[:, None]
    for k in ('quantile_cf', 'quantiles_cf'):
        if k in bundle:
            out[k] = np.asarray(bundle[k], float) * fac[:, None, None]
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['tilt_factor'] = fac
    return out


# ---------------------------------------------------------------- 저녁 17~20시 배율
EVE_HOURS = (17, 18, 19, 20)   # 정산 시각 (KST 끝 시각)
EVE_LAMBDA = 0.5
EVE_SUMMER = (4, 5, 6, 7, 8, 9)   # 반년 나눔: 정산 날(끝 시각 − 1시간) 이 이 달이면 여름 반년, 아니면 겨울 반년


def _eve_table(bundle, rows):
    """내부 해 전체 합(실적 있는 칸) (시각, 반년) 별 실적/예측 가중 중앙값 (가중 = 정산 가격 × 예측, 표본 20 미만이면 1)."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    chosen = np.unique(ti)
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti), si] = rows.cf.to_numpy(float)
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](np.zeros(len(sites), np.int8), site_mask=mask, time_indices=chosen), float)[:, 0]
    t = axis[chosen]
    w = _edge_weights(t) * P
    summer = np.isin(np.asarray((t - pd.Timedelta(hours=1)).month), EVE_SUMMER)
    out = {}
    for h in EVE_HOURS:
        for half in (True, False):
            k = (np.asarray(t.hour) == h) & (summer == half) & (P > 1) & np.isfinite(w)
            out[(h, half)] = _edge_wmed(A[k] / P[k], w[k]) if k.sum() >= 20 else 1.0
    return out


def _eve_apply(bundle, table):
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    summer = np.isin(np.asarray((axis - pd.Timedelta(hours=1)).month), EVE_SUMMER)
    fac = np.array([1 + EVE_LAMBDA * (table.get((h, bool(m)), 1.0) - 1) for h, m in zip(axis.hour, summer)])
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        sel = np.arange(len(fac)) if time_indices is None else np.asarray(time_indices, dtype=int)
        return np.asarray(base(codes, site_mask=site_mask, time_indices=time_indices), float) * fac[sel][:, None]
    out = dict(bundle)
    out['group_query'] = group_query
    out['point_cf'] = np.asarray(bundle['point_cf'], float) * fac[:, None]
    for k in ('quantile_cf', 'quantiles_cf'):
        if k in bundle:
            out[k] = np.asarray(bundle[k], float) * fac[:, None, None]
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['eve_factor'] = fac
    return out


# ---------------------------------------------------------------- 신경망 구성원 외부 수치예보 의견 차 보정 (하루 총량 + 시간 모양)
NNFIX_LAMBDA = 0.5
NNFIX_TRAIL = 30           # 계절·표류 차감 창 (날, 그날 제외)
NNFIX_MIN_KWH = 50.        # 맞춤에 쓰는 날: 실적 칸 구성원 날 합 > 이 값
NNFIX_DAY_SOURCE = 'camsgefs'      # 하루 보정 외부 맑음: 'gefs' (GEFS 하루 맑음) | 'camsgefs' (√(GEFS × CAMS))
NNFIX_SHAPE_COLUMN = 'cams_sw1'    # 시간 모양 보정용 CAMS 상자 1시간 일사
NNFIX_HOURS = (5, 21)      # 시간 모양 구간: 정산 칸 (KST − 1시간) 5~20시 1시간 16구간 (CAMS 상자 1시간 일사)
NNFIX_STEP = 1
NNFIX_NB = (NNFIX_HOURS[1] - NNFIX_HOURS[0]) // NNFIX_STEP   # 모양 구간 수


def _nnfix_drivers(bundle, rows):
    """묶음 시각 축의 날 번호·구간 번호와 날별 외부 값 (gefs_kday, gfs_sw3 구간 4개; 행에서 읽고 없으면 NaN). 실적은 쓰지 않는다."""
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)
    days, inv = np.unique(np.asarray(axis.normalize().tz_localize(None)), return_inverse=True)
    hr = np.asarray(axis.hour)
    blk = np.where((hr >= NNFIX_HOURS[0]) & (hr < NNFIX_HOURS[1]), (hr - NNFIX_HOURS[0]) // NNFIX_STEP, -1)
    g = np.full(len(days), np.nan)
    sw = np.full((len(days), NNFIX_NB), np.nan)
    need = ('gefs_kday', 'cams_kday', NNFIX_SHAPE_COLUMN) if NNFIX_DAY_SOURCE == 'camsgefs' else ('gefs_kday', NNFIX_SHAPE_COLUMN)
    if all(c in rows.columns for c in need):
        t = pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)
        rd = t.normalize().tz_localize(None)
        day_of = lambda c: pd.Series(rows[c].to_numpy(float), index=rd).groupby(level=0).first().reindex(days).to_numpy()
        g = day_of('gefs_kday')
        if NNFIX_DAY_SOURCE == 'camsgefs':          # 하루 = GEFS 맑음 · CAMS 맑음 기하 평균 (둘 중 하나 없으면 NaN → 그날 하루 보정 없음)
            g = np.sqrt(g * day_of('cams_kday'))
        rh = np.asarray(t.hour)
        rb = np.where((rh >= NNFIX_HOURS[0]) & (rh < NNFIX_HOURS[1]), (rh - NNFIX_HOURS[0]) // NNFIX_STEP, -1)
        sel = rb >= 0
        v = pd.Series(rows[NNFIX_SHAPE_COLUMN].to_numpy(float)[sel], index=rd[sel]).groupby([rd[sel], rb[sel]]).first()
        for j in range(NNFIX_NB):
            if j in v.index.get_level_values(1):
                sw[:, j] = v.xs(j, level=1).reindex(days).to_numpy()
    return dict(days=days, inv=inv, blk=blk, g=g, sw=sw)


def _nnfix_offset(x, w, history=None):
    """직전 NNFIX_TRAIL 일 (그날 제외) x 가중 평균을 뺀다. history = 앞 기간 (x, w) 를 앞에 잇는다."""
    n = 0
    if history is not None:
        n = len(history[0])
        x, w = np.r_[history[0], x], np.r_[history[1], w]
    ok = np.isfinite(x)
    cw, cx = np.r_[0, np.cumsum(np.where(ok, w, 0))], np.r_[0, np.cumsum(np.where(ok, w * np.nan_to_num(x), 0))]
    i = np.arange(len(x)); lo = np.maximum(i - NNFIX_TRAIL, 0)
    m = np.where(cw[i] - cw[lo] > 0, (cx[i] - cx[lo]) / np.maximum(cw[i] - cw[lo], 1e-12), np.nan)
    return (x - m)[n:]


def _nnfix_sums(bundle, d, clear, weight, cap):
    """전체 발전소 예측 합으로 날 x·구간 z (차감 전)·날 가중·구간 합."""
    P = np.maximum(np.asarray(bundle['point_cf'], float), 0) @ cap
    C = np.nan_to_num(np.asarray(clear, float)) @ cap
    nd = len(d['days'])
    dP, dC, dw = (np.bincount(d['inv'], v, nd) for v in (P, C, np.nan_to_num(weight) * P))
    ok = d['blk'] >= 0
    key = d['inv'] * NNFIX_NB + np.where(ok, d['blk'], 0)
    Pb = np.bincount(key[ok], P[ok], nd * NNFIX_NB).reshape(nd, NNFIX_NB)
    with np.errstate(divide='ignore', invalid='ignore'):
        x = np.log(d['g']) - np.log(np.maximum(dP, 1e-9) / np.maximum(dC, 1e-9))
        z = np.log(d['sw'] / d['sw'].sum(1, keepdims=True)) - np.log(Pb / Pb.sum(1, keepdims=True))
    x[~np.isfinite(x) | (dC <= 1e-6)] = np.nan
    z[~np.isfinite(z)] = np.nan
    return dict(x=x, z=z, w=dw, Pb=Pb)


def _nnfix_factor(s, d, x, z, b, c):
    """시각별 배율 = exp(λ b x_날) × 구간 배율 exp(λ c_j z_j) (네 구간 합 유지, 구간 밖 1)."""
    fd = np.exp(NNFIX_LAMBDA * b * np.where(np.isfinite(x), x, 0.))
    f = np.exp(NNFIX_LAMBDA * c[None] * np.nan_to_num(z))
    tot, new = s['Pb'].sum(1), (s['Pb'] * f).sum(1)
    f = f * np.where(new > 1e-9, tot / np.maximum(new, 1e-9), 1.)[:, None]
    ok = d['blk'] >= 0
    return fd[d['inv']] * np.where(ok, f[d['inv'], np.where(ok, d['blk'], 0)], 1.)


def _nnfix_one(bi, bo, di, do, ctx):
    """구성원 하나: 내부 묶음 bi 로 하루 b·구간 c 를 맞추고 (내부, 평가) 시각 배율과 계수를 낸다."""
    cap = np.asarray(bi['cap_kw'], float)
    si, so = _nnfix_sums(bi, di, ctx['clear_i'], ctx['w_i'], cap), _nnfix_sums(bo, do, ctx['clear_e'], ctx['w_e'], cap)
    xi, xo = _nnfix_offset(si['x'], si['w']), _nnfix_offset(so['x'], so['w'], (si['x'], si['w']))
    zi = np.stack([_nnfix_offset(si['z'][:, j], si['w']) for j in range(NNFIX_NB)], 1)
    zo = np.stack([_nnfix_offset(so['z'][:, j], so['w'], (si['z'][:, j], si['w'])) for j in range(NNFIX_NB)], 1)
    mask = ctx['mask']
    Pm = (np.where(mask, np.maximum(np.asarray(bi['point_cf'], float), 0), 0) * cap).sum(1)
    A = (np.where(mask, ctx['actual'], 0) * cap).sum(1)
    nd = len(di['days'])
    dPm, dA = np.bincount(di['inv'], Pm, nd), np.bincount(di['inv'], A, nd)
    r = np.log((dA + 1) / (dPm + 1))
    ok = np.isfinite(xi) & (dPm > NNFIX_MIN_KWH)
    ww = si['w'] / max(float(si['w'][ok].mean()) if ok.any() else 1., 1e-12)
    den = np.sum(ww[ok] * xi[ok] ** 2)
    b = float(np.sum(ww[ok] * xi[ok] * r[ok]) / den) if den > 0 else 0.0
    cor = float(np.corrcoef(xi[ok], r[ok])[0, 1]) if ok.sum() > 2 else float('nan')
    okb = di['blk'] >= 0
    key = di['inv'] * NNFIX_NB + np.where(okb, di['blk'], 0)
    Pmb = np.bincount(key[okb], Pm[okb], nd * NNFIX_NB).reshape(nd, NNFIX_NB)
    Ab = np.bincount(key[okb], A[okb], nd * NNFIX_NB).reshape(nd, NNFIX_NB)
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = np.log(Ab / Ab.sum(1, keepdims=True) + 1e-3) - np.log(Pmb / Pmb.sum(1, keepdims=True) + 1e-3)
    c = np.zeros(NNFIX_NB)
    for j in range(NNFIX_NB):
        okj = np.isfinite(zi[:, j]) & np.isfinite(rs[:, j]) & (dPm > NNFIX_MIN_KWH)
        den = np.sum(ww[okj] * zi[okj, j] ** 2)
        c[j] = float(np.sum(ww[okj] * zi[okj, j] * rs[okj, j]) / den) if den > 0 else 0.
    return _nnfix_factor(si, di, xi, zi, b, c), _nnfix_factor(so, do, xo, zo, b, c), b, c, cor


def _nnfix_scale(bundle, fac):
    q = (np.asarray(bundle['quantile_cf'], float) * fac[:, None, None]).astype(np.float32)
    meta = dict(bundle.get('metadata', {}), nnfix_mean_factor=float(np.mean(fac)))
    return dict(bundle, quantile_cf=q, quantiles_cf=q, point_cf=q[..., 2].copy(), metadata=meta)


def _nnfix_all(inner, outer, inn_b, out_b, val, ev):
    """세 신경망 계열 (seed 0·seed 평균·bday) 구성원마다 보정을 맞춰 곱한 묶음을 돌려준다 (외부 열이 없으면 그대로)."""
    ref_i, ref_o = inner[0]['A'], outer[0]['A']
    di, do = _nnfix_drivers(ref_i, val), _nnfix_drivers(ref_o, ev)
    if not (np.isfinite(di['g']).any() and np.isfinite(do['g']).any()):
        print(f'[nnfix] 외부 열 ({NNFIX_DAY_SOURCE}·{NNFIX_SHAPE_COLUMN}) 없음 → 신경망 구성원 보정 없음', flush=True)
        return dict(inner=inner, outer=outer, inn_b=inn_b, out_b=out_b, info=dict(skipped=True))
    cf = val['cf'].to_numpy(float)
    ctx = dict(clear_i=_hgb_grid(ref_i, val, val['inner_cs_cf'].to_numpy(float)), clear_e=_hgb_grid(ref_o, ev, ev['cs_cf'].to_numpy(float)),
               actual=_hgb_grid(ref_i, val, np.nan_to_num(cf)), mask=_hgb_grid(ref_i, val, np.isfinite(cf).astype(float)) > 0.5,
               w_i=_edge_weights(pd.DatetimeIndex(pd.to_datetime(ref_i['ts'], utc=True)).tz_convert('Asia/Seoul')),
               w_e=_edge_weights_k(pd.DatetimeIndex(pd.to_datetime(ref_o['ts'], utc=True)).tz_convert('Asia/Seoul')))
    sets = {'s0': (inner[0], outer[0]), 'mean': (inner[1], outer[1]), 'bday': (inn_b, out_b)}
    new, info = {k: ({}, {}) for k in sets}, {}
    for k, (si, so) in sets.items():
        for m in si:
            assert np.array_equal(np.asarray(si[m]['ts']), np.asarray(ref_i['ts'])) and np.array_equal(np.asarray(so[m]['ts']), np.asarray(ref_o['ts']))
            assert np.array_equal(np.asarray(si[m]['site_ids']), np.asarray(ref_i['site_ids'])) and np.array_equal(np.asarray(so[m]['site_ids']), np.asarray(ref_o['site_ids']))
            fi, fo, b, c, cor = _nnfix_one(si[m], so[m], di, do, ctx)
            new[k][0][m], new[k][1][m] = _nnfix_scale(si[m], fi), _nnfix_scale(so[m], fo)
            info[f'{k}-{m}'] = dict(b=b, c=c.tolist(), corr=cor, eval_factor_mean=float(np.mean(fo)), eval_factor_p05_p95=np.percentile(fo, [5, 95]).tolist())
            print(f'[nnfix] {k} {m}: 하루 b={b:.4f} (내부 상관 {cor:+.3f}) 모양 c={np.round(c, 3).tolist()} 평가 배율 평균 {np.mean(fo):.4f}', flush=True)
    del ctx
    gc.collect()
    return dict(inner=[new['s0'][0], new['mean'][0]], outer=[new['s0'][1], new['mean'][1]], inn_b=new['bday'][0], out_b=new['bday'][1],
                info=dict(members=info, lam=NNFIX_LAMBDA, trail=NNFIX_TRAIL, hours=list(NNFIX_HOURS), day_source=NNFIX_DAY_SOURCE, shape_source=NNFIX_SHAPE_COLUMN))


# ---------------------------------------------------------------- 외부 예보 사후 보정 (겨울 연무·겨울 하층운·건조한 날·맑아지는 추세)
WX_LAMBDA = 0.5
WX_AOD_MONTHS = (12, 1, 2)
WX_LOWC_MONTHS = (10, 11, 12, 1, 2, 3)
WX_LOWC_HOURS = (10, 15)       # 정산 칸 시작 KST 시각 [10, 15)
WX_DRY_Q = 0.10                # 내부 해 2m 습도 하위 분위 경계
WX_TREND_Q = 0.95              # 내부 해 맑아지는 추세 상위 분위 경계
WX_TREND_LO_Q = 0.10           # 내부 해 흐려지는 추세 하위 분위 경계
WX_DUST_Q = 0.95               # 내부 해 먼지 AOD 상위 분위 경계
WX_JAN_MONTHS = (1,)
WX_AOD_A = np.round(np.arange(-0.08, 0.041, 0.005), 3)
WX_AOD_B = np.round(np.arange(-0.10, 0.021, 0.01), 3)
WX_LOWC_A = np.round(np.arange(-0.06, 0.061, 0.01), 3)
WX_LOWC_B = np.round(np.arange(-0.12, 0.121, 0.02), 3)
WX_SCALE = np.round(np.arange(0.90, 1.101, 0.005), 3)
WX_GFS_CACHE = ROOT/'modules/preprocessing/cache/gfs_korea_v1'
WX_LAT0, WX_LON0 = 35.9, 127.5     # 대기 상한 계산 지점 (상자 가운데, 발전소 좌표 아님)


def _wx_axis(bundle):
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)
    days, inv = np.unique(np.asarray(axis.normalize().tz_localize(None)), return_inverse=True)
    return days, inv, np.asarray(axis.hour), pd.DatetimeIndex(days).month.to_numpy()


def _wx_toa(start_utc, hours):
    """고정 상자 중심의 대기 상한 수평 일사를 10분 간격으로 평균한다 (W/m²)."""
    t = start_utc + pd.to_timedelta(np.arange(5, hours * 60, 10), unit='min')
    doy = t.dayofyear.to_numpy(); hr = (t.hour + t.minute / 60).to_numpy()
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.deg2rad((hr * 60 + eqt + 4 * WX_LON0) / 4 - 180); la = np.deg2rad(WX_LAT0)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return float(np.mean(1361 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365)) * np.maximum(cz, 0)))


def _wx_load(name, var):
    """캐시 파일 한 변수의 상자 평균 (시각 축 평균 전, 시각별 값) — 없으면 None."""
    f = WX_GFS_CACHE / name
    if not f.exists():
        return None
    with np.load(f) as z:
        return np.nanmean(z['values'][var], axis=(-2, -1))


def _wx_days(days, rows):
    """날마다 (log AOD, 03-09 하층운, 2m 습도, 맑아지는 추세) — 실적은 쓰지 않는다."""
    n = len(days)
    out = {k: np.full(n, np.nan) for k in ('aod', 'lowc', 'rh2', 'trend', 'dust')}
    for i, d in enumerate(days):
        tag = f'{pd.Timestamp(d):%Y%m%d}'
        v = _wx_load(f'{tag}_aod.npz', 0)
        if v is not None and np.isfinite(v).any() and np.nanmean(v) > 0:
            out['aod'][i] = np.log(max(float(np.nanmean(v)), 1e-3))
        v = _wx_load(f'{tag}_aod.npz', 1)
        if v is not None and np.isfinite(v).any():
            out['dust'][i] = np.log(max(float(np.nanmean(v)), 1e-4))
        v = _wx_load(f'{tag}_ext.npz', 1)
        if v is not None and np.isfinite(v).any():
            out['rh2'][i] = float(np.nanmean(v))
        s0, s18 = _wx_load(f'{tag}.npz', 0), _wx_load(f'{tag}_lag18.npz', 0)
        if s0 is not None and s18 is not None and np.isfinite(s0).all() and np.isfinite(s18).all():
            start = pd.Timestamp(d, tz='Asia/Seoul') + pd.Timedelta(hours=3)
            toa = sum(_wx_toa((start + pd.Timedelta(hours=6 * j)).tz_convert('UTC'), 6) for j in range(3))
            out['trend'][i] = (float(np.sum(s0)) - float(np.sum(s18))) / max(toa, 1e-9)
    if 'gfs_lcc6' in rows.columns:
        t = pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul') - pd.Timedelta(hours=1)
        sel = (np.asarray(t.hour) >= 3) & (np.asarray(t.hour) < 9)
        v = pd.Series(rows.gfs_lcc6.to_numpy(float)[sel], index=t.normalize().tz_localize(None)[sel]).groupby(level=0).first()
        out['lowc'] = v.reindex(days).to_numpy()
    return out


def _wx_factor(days, inv, hr, mon, x, wx, lam):
    """시각별 배율 (보정 여섯 개 곱)."""
    a, b = wx['aod']
    d_aod = np.where(np.isin(mon, WX_AOD_MONTHS) & np.isfinite(x['aod']), a + b * (x['aod'] - wx['aod_mean']), 0.)
    a, b = wx['lowc']
    d_lc = np.where(np.isin(mon, WX_LOWC_MONTHS) & np.isfinite(x['lowc']), a + b * (x['lowc'] - wx['lowc_mean']) / wx['lowc_sd'], 0.)
    cell = (hr >= WX_LOWC_HOURS[0]) & (hr < WX_LOWC_HOURS[1])
    f = np.exp(lam * (d_aod[inv] + np.where(cell, d_lc[inv], 0.)))
    dry = np.isfinite(x['rh2']) & (x['rh2'] <= wx['dry_thr'])
    trd = np.isfinite(x['trend']) & (x['trend'] >= wx['trend_thr'])
    trl = np.isfinite(x['trend']) & (x['trend'] <= wx['trend_lo_thr'])
    dus = np.isfinite(x['dust']) & (x['dust'] >= wx['dust_thr'])
    f = f * np.where(dry, 1 + lam * (wx['dry'] - 1), 1.)[inv] * np.where(trd, 1 + lam * (wx['trend'] - 1), 1.)[inv]
    f = f * np.where(trl, 1 + lam * (wx['trend_lo'] - 1), 1.)[inv] * np.where(dus, 1 + lam * (wx['dust'] - 1), 1.)[inv]
    f = f * np.where(np.isin(mon, WX_JAN_MONTHS), 1 + lam * (wx.get('jan', 1.0) - 1), 1.)[inv]
    return f


def _wx_fit(bundle, rows):
    """내부 해에서 네 보정 계수를 차례로 고른다 (전체 발전소 합, 실적 있는 칸, 가격 가중 절대오차 최소). 외부 자료가 없으면 None."""
    days, inv, hr, mon = _wx_axis(bundle)
    x = _wx_days(days, rows)
    if not all(np.isfinite(x[k]).any() for k in x):
        print('[levelshape_wx] 외부 자료 (AOD·하층운·습도·추세) 일부 없음 → 사후 보정 없음', flush=True)
        return None
    sites = pd.Index(np.asarray(bundle['site_ids']).astype(str))
    axis = pd.DatetimeIndex(pd.to_datetime(bundle['ts'], utc=True)).tz_convert('Asia/Seoul')
    ti = axis.get_indexer(pd.DatetimeIndex(pd.to_datetime(rows.ts, utc=True)).tz_convert('Asia/Seoul'))
    si = sites.get_indexer(rows.site_id.astype(str))
    ok = (ti >= 0) & (si >= 0)
    chosen = np.unique(ti[ok])
    actual = np.full((len(chosen), len(sites)), np.nan)
    actual[pd.Index(chosen).get_indexer(ti[ok]), si[ok]] = rows.cf.to_numpy(float)[ok]
    mask = np.isfinite(actual)
    cap = np.asarray(bundle['cap_kw'], float)
    A = (np.where(mask, actual, 0.) * cap).sum(1)
    P = np.asarray(bundle['group_query'](np.zeros(len(sites), np.int8), site_mask=mask, time_indices=chosen), float)[:, 0]
    w = np.nan_to_num(_edge_weights(axis[chosen]))
    dc, hc = inv[chosen], hr[chosen]
    W = lambda f: float(np.sum(w * np.abs(P * f - A)))
    wa = np.isin(mon, WX_AOD_MONTHS) & np.isfinite(x['aod']); wl = np.isin(mon, WX_LOWC_MONTHS) & np.isfinite(x['lowc'])
    wx = dict(aod=(0., 0.), aod_mean=float(np.nanmean(x['aod'][wa])) if wa.any() else 0., lowc=(0., 0.),
              lowc_mean=float(np.nanmean(x['lowc'][wl])) if wl.any() else 0., lowc_sd=float(np.nanstd(x['lowc'][wl]) + 1e-9) if wl.any() else 1.,
              dry=1.0, dry_thr=float(np.nanquantile(x['rh2'], WX_DRY_Q)), trend=1.0, trend_thr=float(np.nanquantile(x['trend'], WX_TREND_Q)),
              trend_lo=1.0, trend_lo_thr=float(np.nanquantile(x['trend'], WX_TREND_LO_Q)), dust=1.0, dust_thr=float(np.nanquantile(x['dust'], WX_DUST_Q)))
    fit = lambda **kw: _wx_factor(days, dc, hc, mon, x, dict(wx, **kw), 1.0)
    before = W(np.ones(len(P)))
    wx['aod'] = min(((a, b) for a in WX_AOD_A for b in WX_AOD_B), key=lambda p: W(fit(aod=p)))
    wx['lowc'] = min(((a, b) for a in WX_LOWC_A for b in WX_LOWC_B), key=lambda p: W(fit(lowc=p)))
    wx['dry'] = float(min(WX_SCALE, key=lambda a: W(fit(dry=a))))
    wx['trend'] = float(min(WX_SCALE, key=lambda a: W(fit(trend=a))))
    wx['trend_lo'] = float(min(WX_SCALE, key=lambda a: W(fit(trend_lo=a))))
    wx['dust'] = float(min(WX_SCALE, key=lambda a: W(fit(dust=a))))
    wx['jan'] = float(min(WX_SCALE, key=lambda a: W(fit(jan=a))))
    print(f'[levelshape_wx] 흐려지는 추세 {wx["trend_lo"]:.3f} · 황사 {wx["dust"]:.3f} · 1월 {wx["jan"]:.3f}', flush=True)
    wx['aod'] = tuple(float(v) for v in wx['aod']); wx['lowc'] = tuple(float(v) for v in wx['lowc'])
    wx['inner_w'] = dict(before=before, after_lam1=W(fit()))
    return wx


def _wx_apply(bundle, rows, wx):
    """시각별 배율 (보정 여섯 개, λ = WX_LAMBDA) 을 모든 발전소·두 집합에 곱한다."""
    days, inv, hr, mon = _wx_axis(bundle)
    fac = _wx_factor(days, inv, hr, mon, _wx_days(days, rows), wx, WX_LAMBDA)
    base = bundle['group_query']

    def group_query(codes, site_mask=None, time_indices=None):
        sel = np.arange(len(fac)) if time_indices is None else np.asarray(time_indices, dtype=int)
        return np.asarray(base(codes, site_mask=site_mask, time_indices=time_indices), float) * fac[sel][:, None]
    out = dict(bundle)
    out['group_query'] = group_query
    out['point_cf'] = np.asarray(bundle['point_cf'], float) * fac[:, None]
    for k in ('quantile_cf', 'quantiles_cf'):
        if k in bundle:
            out[k] = np.asarray(bundle[k], float) * fac[:, None, None]
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    out['wx_factor'] = fac
    return out


RUN_VARIANTS = (((('tile6', 'umttile6'), ('lag', 'umttile6'), ('gefstile6', 'umttile6'), ('camstile6', 'umttile6'), ('tile6',), ('lag',), ('gefstile6',), ('camstile6',)), None),)   # 판 하나 (H 묶음 여덟 벌, 같은 비중): 외부 묶음 넷 + 총 일사 6×6 타일 (umttile6) 네 벌 + 총 일사 없는 행용 네 벌 (행별 짝 대체)


def _bundle_mean(bundles):
    """같은 시각·발전소 축의 최종 묶음들을 같은 비중으로 평균한다 (집합 조회·발전소 CF·분위수)."""
    ref = bundles[0]
    for b in bundles[1:]:
        assert np.array_equal(np.asarray(b['ts']), np.asarray(ref['ts'])) and np.array_equal(np.asarray(b['site_ids']), np.asarray(ref['site_ids']))
    queries = [b['group_query'] for b in bundles]

    def group_query(codes, site_mask=None, time_indices=None):
        return np.mean([np.asarray(q(codes, site_mask=site_mask, time_indices=time_indices), float) for q in queries], axis=0)
    out = dict(ref)
    out['group_query'] = group_query
    out['point_cf'] = np.mean([np.asarray(b['point_cf'], float) for b in bundles], axis=0)
    for k in ('quantile_cf', 'quantiles_cf'):
        if all(k in b for b in bundles):
            out[k] = np.mean([np.asarray(b[k], float) for b in bundles], axis=0)
    out.pop('group_prediction_kwh', None)
    out.pop('generate_scenarios', None)
    return out


_run_one = run


def run(tr, ev, vcut, score):
    """RUN_VARIANTS 판마다 _run_one 을 끝까지 돌리고 (판마다 프레임 속성을 처음 상태로 되돌림) 최종 묶음을 평균한다."""
    import copy
    global H_SETS, H_WEIGHTS
    keep = (copy.deepcopy(tr.attrs), copy.deepcopy(ev.attrs))
    outs = []
    for k, (sets, weights) in enumerate(RUN_VARIANTS):
        tr.attrs.clear(); tr.attrs.update(copy.deepcopy(keep[0]))
        ev.attrs.clear(); ev.attrs.update(copy.deepcopy(keep[1]))
        H_SETS, H_WEIGHTS = sets, weights
        print(f'[run_variants] 판 {k + 1}/{len(RUN_VARIANTS)}: H {sets} 비중 {weights}', flush=True)
        outs.append(_run_one(tr, ev, vcut, score))
    if len(outs) == 1:
        return outs[0]
    return _bundle_mean([o[0] for o in outs]), _bundle_mean([o[1] for o in outs])


UMT_COLS = [f'umtT6_{k}_k3' for k in range(36)] + ['umt_k3', 'umt_kday']


def _umt_add(tr, ev):
    """학습 프레임에는 기상청 UM 총 일사, 평가 프레임에는 AIFS 총 일사를 같은 열 이름으로 붙이고 변형 묶음 umttile6 을 계약에 더한다. 값은 모든 발전소에 같다."""
    from analysis import um_feat as UF
    tx = UF.attach_total(pd.DataFrame(index=tr.index), tr, 6)[UMT_COLS]
    ax = UF.attach_aifs(ev).rename(columns=lambda c: c.replace('umT6_', 'umtT6_').replace('um_k3', 'umt_k3').replace('um_kday', 'umt_kday'))[UMT_COLS]
    t2, e2 = tr.copy(), ev.copy(); t2.attrs, e2.attrs = tr.attrs, ev.attrs
    for c in UMT_COLS:
        t2[c] = tx[c].to_numpy(dtype=np.float32); e2[c] = ax[c].to_numpy(dtype=np.float32)
    contract = dict(tr.attrs['strict_context']); contract['gfs_variant_columns'] = dict(contract.get('gfs_variant_columns') or {}, umttile6=list(UMT_COLS))
    t2.attrs = dict(tr.attrs, strict_context=contract); e2.attrs = dict(ev.attrs, strict_context=contract)
    print(f'[umt] 학습 행 UM 총 일사 있음 {np.isfinite(t2.umt_k3).mean():.3f} · 평가 행 AIFS 있음 {np.isfinite(e2.umt_kday).mean():.3f}', flush=True)
    return t2, e2


_run_gc12 = run


def run(tr, ev, vcut, score):
    """학습에는 UM, 평가에는 AIFS 총 일사 열을 붙여 H·G·G2의 입력으로 쓴다."""
    t2, e2 = _umt_add(tr, ev)
    return _run_gc12(t2, e2, vcut, score)
