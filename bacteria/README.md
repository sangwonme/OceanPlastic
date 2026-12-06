# 해수욕장 세균(장구균) 기준 초과 예측 — 처음 보는 지역 + 처음 보는 시기

해변 쓰레기 예측(상위 폴더)과 같은 접근을 다른 환경 문제에 옮긴 실험이다: **지형·주변 시설·기상 이력 + 위성영상 LLM 판독**으로
캘리포니아 해수욕장 채수 정점의 장구균 단일 시료 기준(104 /100mL, CA AB411) 초과를 예측한다.
시나리오 선정 배경(2026-12-06): 세균은 실시간 센서가 없고 배양에 약 24시간 걸려(센싱 어려움), 미리 알면 입수 경고·채수 순서를
바꿀 수 있고(사전 행동), 공개 자료로 바로 학습·평가할 수 있다.

## 상태 (2026-12-06)
| 단계 | 상태 | 산출물 (`data/`, 저장소에 없음 — `site_labels.csv`만 커밋) |
|---|---|---|
| 세균 원자료 | 완료 | `results.csv` (1.75GB), `stations.csv`, `beaches.csv`, `dictionary.pdf` |
| 위성 타일 | 완료 | `tiles/*.jpg` 646장 (판독 후 지워도 됨) |
| **위성 LLM 판독** | 완료 | **`site_labels.csv` (커밋됨)** — 646곳, `marker_ok=0` 44곳 |
| 지형 (DEM) | 완료 | `dem_features.csv` |
| 기상 (NOAA GHCN-Daily) | 완료 | `ghcn_daily.csv`, `ghcn_pick.csv` (해변 정점 25곳은 25km 안 관측소 없음 → 기상 결측) |
| 주변 시설 (OSM) | **진행 중** — Overpass 서버 과부하로 52격자 중 일부만 | `osm/cell_*.csv` → `osm_features.csv` |
| 피처 | OSM 없이 한 번 만듦 | `features.parquet` (563,204행 · 837정점 · 2005-01~2026-03 · 초과 8.6%) |
| 평가 | 예비(OSM 없이, 주 모델만) 실행 중 | `outputs/main*.csv`, `outputs/per_window*.csv` |

**남은 일**: OSM 완료 → `python build.py` 다시 → `python evaluate.py` (최종, 비교 모델 포함) → 결과를 이 README와 상위 `report.md`에 정리.

## 다른 컴퓨터에서 이어서 하기
```bash
cd bacteria
uv venv .venv && uv pip install --python .venv/bin/python xgboost scikit-learn pandas requests pillow numpy pyarrow
# 1) 원자료 (키·로그인 없음, Open Data Commons Attribution). 1.75GB — 느린 망에서 1시간 가까이 걸림
B=https://publish.data.ca.gov/dataset/b9c8ce91-40ff-4ad3-8164-bc17c46afb44/resource
curl -L -o data/stations.csv $B/98e628ff-d012-4982-ad32-b9f9ad8ab524/download/beach-monitoring-stations.csv
curl -L -o data/beaches.csv  $B/fcbc9250-06e3-437d-b0c6-3cc5ddde93fc/download/beach-information-csv.csv
curl -L -o data/results.csv  $B/7bd961cf-abe4-433b-8033-378161237ff3/download/beach-monitoring-results.csv
# 2) 보조 자료 (서로 독립 — 동시에 돌려도 됨)
curl -o data/ghcnd-inventory.txt https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt
.venv/bin/python fetch.py weather_ghcn   # NOAA 관측소 76곳, 수 분
.venv/bin/python fetch.py dem            # AWS Terrain Tiles, 수 분
.venv/bin/python fetch.py osm            # Overpass, 서버 상태에 따라 수십 분~수 시간. 끊겨도 다시 실행하면 이어받음
.venv/bin/python fetch.py tiles          # 위성 타일 — site_labels.csv가 있으면 불필요
# 3) 피처 → 평가
.venv/bin/python build.py
.venv/bin/python evaluate.py quick       # 예비: 주 모델만 (~20분)
.venv/bin/python evaluate.py             # 최종: 주 모델 + 강우 규칙 + 비교 모델 3개 (~1시간)
```
- `fetch.py weather`(Open-Meteo ERA5)는 **쓰지 말 것**: 시간당 호출 한도 때문에 21년 × 64격자를 받을 수 없어 GHCN으로 바꿨다.
- Overpass: `overpass-api.de`는 가끔 406/502, `overpass.private.coffee`는 DB 오류가 났다(2026-12-06). `fetch.MIRRORS`에서 바꿀 수 있다.
  Geofabrik 캘리포니아 전체 파일(`california-latest.osm.pbf` + `pip install osmium`)이 대안이지만 1GB 넘게 받아야 한다.
- 위성 판독을 다시 하려면: `python fetch.py tiles` → `fetch.sites()`를 8묶음으로 나눠 서브에이전트에게 `LABELING.md` 기준표대로
  판독 → 열 `site,marker_ok,substrate,shape,creek_mouth,storm_drain,pier,harbor_marina,jetty,backshore,urban_density,wave_exposure,beach_width,confidence,note`
  CSV를 합쳐 `data/sites.csv`(site, lat, lng, beach)와 site로 붙여 `data/site_labels.csv`로 저장. site 번호는 `fetch.station_sites()`가
  정점 순서대로 300m 안을 묶어 매기므로 `stations.csv`가 바뀌면 번호도 바뀐다 → 그때는 판독을 다시 하거나 좌표로 다시 붙일 것.

## 설계 (실행 전에 고정 — `evaluate.py` docstring)
- **타깃**: 장구균(MPN·CFU) > 104. `<`·ND는 기준 이하. qPCR(Copies) 제외. 같은 정점·같은 날은 하나라도 초과면 초과. 2005년 이후.
- **피처는 전부 채수 전날까지**: 강수(전날·3·7·30일·최대·마지막 비 이후 일수), 최고기온, 풍속, 월(sin/cos), 지형(500m·2km·5km 육지 비율·고도·경사),
  OSM 시설 거리·개수, 만·내해 여부(`m_bay`), 위성 판독(`i_*`). 정점 ID·좌표·날짜, **같은 정점의 과거 결과는 금지**(처음 보는 해변에 적용 가능해야 함).
- **검증**: 기준일 2010-01~2025-07 반년마다, 이전 자료로만 학습 → 이후 6개월. 지역은 좌표 KMeans 60블록 5-fold + **시험 정점 10km 안 학습 정점 제거**
  (해안선이 이어져 10km 단일 연결 묶음은 남캘리포니아 전체가 한 묶음이 되므로). 점수 = 기간 안 쌍 AUC, 균형정확도, 다수 클래스 정확도.
- **모델**: 상위 `train.py`의 `PARAMS_CLS` XGBoost 그대로 (해변 쓰레기와 같은 설정).
- **비교**: 강우 규칙(전 3일 강수 ≥ 2.5mm = 현행 캘리포니아 강우 주의보 관행), 기상+계절만, 정적 피처만, 위성 판독 제외.

## 알려진 한계
- 자료에 재채수(초과 뒤 확인 채수) 표시가 없다 → 초과 직후 채수가 늘어나는 선택 편향이 남아 있을 수 있다.
- 기상은 관측소 값이라 정점마다 거리가 다르다(최대 25km). 25곳은 결측.
- 위성 판독은 LLM 1회 판독이고 사람 검수 전이다. 영상 촬영 시점을 모른다.
- 초과 비율 예비 확인: 전 3일 강수 0mm 6.2% → 25mm 초과 41.4% (강한 신호 — 강우 규칙 기준선이 강할 것).
