# 2026 OIBC Big Data Challenge · 태양광 발전량 예측

**대학생 부문 최우수상** · 팀 스타벅스 전기도둑들

전국 태양광 발전소 253곳을 두 집합(G1·G2)으로 나누고, 집합별 시간당 발전량을 하루 전에 예측하는 과제. 예측 오차에 따른 페널티를 뺀 정산금 최대화가 목표. [대회 안내](https://dataen.ai/challenge)

## 대회에서 사용한 구성

1. **발전소 집합 배정** — 위치와 용량을 기준으로 발전소를 5개 지역으로 묶고, 지역마다 용량이 큰 순서대로 G1과 G2에 번갈아 배정함. 과거 발전량 상관이 높은 쌍은 가능한 한 서로 다른 집합에 두고, 각 집합의 용량을 20 MW 이상으로 맞춤.
2. **격자 일사 정보 추가** — 기상청 UM, NOAA GFS·GEFS, Copernicus CAMS의 일사 예보를 한반도 6×6 격자로 요약해 대회에서 제공한 두 회사의 예보에 추가함. 태양 위치와 과거 발전량으로 추정한 패널 경사·방위를 이용해 맑은 하늘 기준 발전량을 계산함.
3. **하루 총량과 시간대별 비중 결합** — 발전소별·집합별 트리 모델과 발전소별 발전량의 분위수를 예측하는 신경망을 사용함. 서로 다른 가중치로 하루 총량과 시간대별 비중을 구한 뒤, 두 값을 곱해 시간별 발전량을 계산함.
4. **기상 모델별 예측 결합** — 기상청 UM과 영국 기상청 예보 기반 예측을 결합해 시간대 패턴을 구성함. 6시간 단위 일사 예보를 사용하는 ECMWF AIFS 기반 예측은 하루 총량에만 반영함. 마지막으로 맑은 하늘 기준 발전량을 상한으로 적용함.

최종 제출물은 발전소별 집합 배정(`composition.csv`)과 두 집합의 1년치 시간별 발전량 예측(`forecast.csv`, 총 17,520행)으로 구성함.

## 상세 문서

- [발전소 집합 배정](docs/group-assignment.md)
- [기상 예보와 입력 전처리](docs/weather-features.md)
- [발전량 예측 모델](docs/forecast-models.md)
- [앙상블과 최종 예측 결합](docs/ensemble.md)

## 코드 안내

| 역할 | 파일 |
| --- | --- |
| 발전소 집합 배정과 정산 점수 계산 | [`strata_sum.py`](modules/set_prediction/strata_sum.py) |
| 대회 예보 전처리와 입력 생성 | [`competition_features.py`](modules/preprocessing/competition_features.py) |
| 외부 예보 수집과 격자 특징 생성 | [`analysis/`](analysis/)의 `*_fetch.py`, `*_feat.py`와 [`features.py`](modules/preprocessing/features.py) |
| 기상 모델별 발전량 예측 | [`forecast_um.py`](modules/individual_prediction/forecast_um.py), [`forecast_uk.py`](modules/individual_prediction/forecast_uk.py), [`forecast_aifs.py`](modules/individual_prediction/forecast_aifs.py) |
| 하루 총량과 시간대별 비중에 적용한 앙상블 가중치 | [`ensemble_weights.json`](modules/individual_prediction/fixed_weights/ensemble_weights.json) |
| 예측 결과 결합과 최종 제출 형식 생성 | [`make_final.py`](analysis/make_final.py) |

## 공개 범위

대회에서 사용한 모델 구성과 예측 흐름을 설명하기 위해 코드와 고정 앙상블 가중치를 공개함. 대회 제공 데이터, 제출에 사용한 학습 체크포인트, 제출 CSV와 일부 제출본 후보정 단계는 제외함.

## 외부 예보 출처

- NOAA [GFS](https://registry.opendata.aws/noaa-gfs-bdp-pds/)·[GEFS](https://registry.opendata.aws/noaa-gefs/) (AWS Open Data, 공공 영역)
- Copernicus [CAMS](https://ads.atmosphere.copernicus.eu/datasets/cams-global-atmospheric-composition-forecasts) (CC BY 4.0)
- 기상청 [UM](https://apihub.kma.go.kr/apiList.do?seqApi=9) (기상청 API허브, 공공누리 제1유형)
- [Met Office Global Deterministic 10km](https://registry.opendata.aws/met-office-global-deterministic/) (CC BY-SA, © British Crown copyright, the Met Office)
- ECMWF [AIFS Single](https://www.ecmwf.int/en/forecasts/datasets/aifs-machine-learning-data) (CC BY 4.0, ECMWF 이용 조건)

Generated using Copernicus Atmosphere Monitoring Service information 2026.
