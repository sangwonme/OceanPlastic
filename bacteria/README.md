# 해수욕장 세균(장구균) 기준 초과 예측 — 처음 보는 지역 + 처음 보는 시기

해변 쓰레기 예측(상위 폴더)과 같은 접근을 다른 환경 문제에 옮긴 실험이다: **지형·주변 시설·기상 이력 + 위성영상 LLM 판독**으로
캘리포니아 해수욕장 채수 정점의 장구균 단일 시료 기준(104 /100mL, CA AB411) 초과를 예측한다. 브랜치 `bacteria-forecast`.

## 리서치 컨텍스트
### 왜 이 과제인가 (2026-12-06 사용자 결정)
사용자가 정한 시나리오 조건: (1) 센서로 지속 관측하기 어렵거나 비싸다 (2) 미리 예측하면 사람이 구체적 사전 행동을 할 수 있다
(산불·산사태처럼 '터지면 출동'이 최선인 것은 제외) (3) 에이전트가 바로 내려받아 학습·평가할 수 있는 공개 자료가 있다
(4) 환경 문제이고 지형·인간 시설·기상의 영향을 받는다 (5) 직관적이고 임팩트가 크다.
- 에이전트 3명(현장 실무자·피치 심사위원·데이터 회의론자) 5라운드 토론 → 1순위 '비 온 뒤 패류 해역 대장균', 2순위 '작은 만 저층 빈산소',
  3순위 '괭생이모자반 도착'. 이어 공개 자료를 실제로 내려받아 확인한 결과: 한국 패류 위생조사·해수욕장 자료는 공개 안 됨/해변 ID 없음,
  괭생이모자반은 도착 라벨 없음 → **미국 해수욕장 세균(캘리포니아 BeachWatch)으로 결정**. 한국 자료(수과원)만 받으면 그대로 옮기는 구조로 피칭.
- 세균은 실시간 센서가 없고 배양에 약 24시간 → 결과가 나올 때는 이미 늦음. 미리 알면 입수 경고를 먼저 걸거나 풀고, 채수 순서를 바꿀 수 있다.
- 다른 후보로 확인된 공개 자료: 미국 Water Quality Portal(해안 장구균 14,607정점, 2015–25), 체서피크만 저층 산소(약 1,500정점, 1984–),
  EMODnet 해변 쓰레기(표준 100m 조사 1,586곳 — 상위 프로젝트 라벨 문제를 푸는 자료).
- 위성 피칭 주의: 기상은 관측소, 시설은 지도 자료다. '지구관측·공간정보 기반'이 정확한 표현이고, 위성영상은 LLM 판독 피처에만 쓰인다.

### 설계 (실행 전에 고정 — `evaluate.py` docstring)
- **타깃**: 장구균(MPN·CFU) > 104. `<`·ND는 기준 이하. qPCR(Copies) 제외. 같은 정점·같은 날은 하나라도 초과면 초과. 2005년 이후.
- **피처는 전부 채수 전날까지**: 강수(전날·3·7·30일·3일 최대·마지막 2.5mm 비 이후 일수), 최고기온, 풍속, 월(sin/cos), 지형(500m·2km·5km 육지 비율·고도·경사),
  OSM 시설 거리·개수, 만·내해 여부(`m_bay`), 위성 판독(`i_*`, `LABELING.md`). 정점 ID·좌표·날짜, **같은 정점의 과거 결과는 금지**(처음 보는 해변에 적용).
- **검증**: 기준일 2010-01~2025-07 반년마다(32개), 이전 자료로만 학습 → 이후 6개월. 지역은 좌표 KMeans 60블록 5-fold + **시험 정점 10km 안 학습 정점 제거**
  (해안선이 이어져 10km 단일 연결 묶음은 남캘리포니아 전체가 한 묶음이 되므로). 점수 = 기간 안 쌍 AUC, 균형정확도, 다수 클래스 정확도.
- **모델**: 상위 `train.py`의 `PARAMS_CLS` XGBoost 그대로 (깊이 2, 강한 규제 — 해변 쓰레기 286행용 설정).
- **비교**: 강우 규칙 = 현행 캘리포니아 남부 카운티 관행(0.1인치=2.5mm 이상 비 뒤 72시간 일괄 주의보)을 '전 3일 강수량'으로 구현
  (AUC는 강수량 자체를 점수로, 균형정확도는 ≥2.5mm 규칙). 당일 비는 안 넣음 → 실제 규칙보다 약간 불리할 수 있음.
  기상+계절만 / 정적 피처만 / 위성 판독 제외 (최종 평가에서).

### 현재 결과 (2026-12-06, 예비 — OSM 없이, 주 모델만, `outputs/*_quick.csv`)
| 모델 | 기간 안 쌍 AUC | 균형정확도 | 정확도 (다수 클래스 0.918) |
|---|---|---|---|
| **주 모델** (기상 + 계절 + 지형 + 위성 판독 + 만 여부) | **0.692** | 0.633 | 0.756 |
| 강우 규칙 (전 3일 강수) | 0.630 | 0.618 | 0.854 |
| 차이 (시험 블록 bootstrap 95%) | **+0.062 (+0.035~+0.089)** | | |
- 32개 기간 중 31개에서 주 모델 > 강우 규칙 (예외 2020 상반기 0.573 vs 0.590). 기간마다 초과 538~1,704건이라 해변 쓰레기(시험 '많음' 48건)보다 훨씬 안정.

### 무엇이 영향을 주나 (`python explain.py`, 진단용 — 채택 판단에 안 씀)
- **초과의 68%가 비 안 온 날(전 3일 < 2.5mm)** 에 생긴다 (초과율 맑은 날 6.6%, 비 온 날 23.6%) → 강우 규칙이 원리상 못 잡는 몫. 개선 여지는 맑은 날.
- **정점 간 차이가 크다**: 정점 초과율 10분위 0.9% · 중앙값 5% · 90분위 20%. 정점 장기 초과율 하나로 AUC 0.773(맑은 날 0.793) — 과거 결과를
  쓰는 누설값이라 상한일 뿐이지만, '처음 보는 해변이 만성적으로 더러운지 알아보는 능력'이 핵심이라는 뜻.
- 정점 수준 Spearman(684곳): 파도 노출 −0.29, 5km 육지 비율 +0.20, 자연 배후 −0.20, 만·막힘 +0.19, 도시화 +0.18, 공원 배후 +0.17,
  항구·마리나 +0.14, 잔교 +0.12 → **물이 잘 안 섞이는 갇힌 곳 + 사람 시설**. 맑은 날에도 같은 방향. 상위 요소 절반 이상이 위성 판독.
- SHAP 블록 비중(전체 자료 학습 모델): 지형 42% · 강우 28% · 위성 판독 16% · 계절 14%. 비 온 날은 강우 48%, 맑은 날은 지형 44%.
  지형 비중은 지역을 외운 몫일 수 있음 → 최종 평가의 '위성 판독 제외'·'정적 피처만' 비교로 확인할 것.

### 이어서 할 일 (우선순위)
1. **OSM 마무리 → 최종 평가**: `fetch.py osm`(52격자 중 48 완료 시점에 중단될 수 있음 — 다시 실행하면 남은 격자만 받음) → `build.py` → `evaluate.py`.
   결과를 위 '현재 결과'에 갱신 (주 모델 3 seed, 비교 모델 1 seed).
2. **모델 용량 (기대 효과 가장 큼, 비용 작음)**: `PARAMS_CLS`(깊이 2)는 286행용. 56만 행에서는 '비 × 갇힌 만' 상호작용을 못 배울 수 있다.
   **결과 보고 고르지 않도록**: 기준일 2010–2017 기간으로 깊이(2·4·6)·min_child_weight를 정하고, 2018–2025 기간에서 한 번만 확인.
3. **맑은 날 요인 피처**: 채수일 조위·대조/소조(NOAA CO-OPS, 키 없음, 미리 알 수 있는 값), 파고(CDIP·NOAA 부이), 일사(자외선 사멸), 수온.
   주의: Open-Meteo는 호출 한도 때문에 장기간·다지점에 못 씀.
4. **최근 다른 지역 동향**: 지난 7·30일 동안 시험 정점 10km 밖 다른 정점들의 초과 비율·채수 수 (예측일 이전 자료만). 해마다 달라지는 몫.
5. **유역 정보**: 상류 유역 강우(내륙 관측소), 유역 도시화·불투수면(NLCD). 비 온 날 정확도.
6. 참고 비교(선택): 같은 정점의 어제 결과로 오늘 예측하는 기준선 — '채수하는 해변에서도 기존보다 나은가'라는 피칭 질문용. 주 지표에는 안 섞음.
- 채택 규칙(제안, 상위 프로젝트와 같음): 주 모델 대비 기간 안 쌍 AUC 차이의 95% 구간 하한 > 0 일 때만 채택, 채택된 것끼리 조합은 마지막에 한 번.

## 다른 컴퓨터에서 이어서 하기 — 자료 받기부터
저장소에 커밋된 자료: `data/site_labels.csv`(위성 LLM 판독 646곳), `data/sites.csv`(판독 지점 좌표), `data/osm/cell_*.csv`(OSM 격자별 결과 — 푸시 시점 52개 중 48개.
`fetch.py osm`을 다시 돌리면 남은 격자만 받고 `osm_features.csv`를 만든다).
나머지는 `.gitignore`로 빠져 있으니 아래 순서로 받는다. 모두 키·로그인 없음.
```bash
cd bacteria
# 0) 가상환경 (상위 프로젝트 파이썬에는 xgboost가 없을 수 있음)
uv venv .venv && uv pip install --python .venv/bin/python xgboost scikit-learn pandas requests pillow numpy pyarrow

# 1) 세균 원자료 — California State Water Board BeachWatch (Open Data Commons Attribution). results.csv 1.75GB, 느린 망에서 1시간 안팎
B=https://publish.data.ca.gov/dataset/b9c8ce91-40ff-4ad3-8164-bc17c46afb44/resource
curl -L -o data/stations.csv   $B/98e628ff-d012-4982-ad32-b9f9ad8ab524/download/beach-monitoring-stations.csv
curl -L -o data/beaches.csv    $B/fcbc9250-06e3-437d-b0c6-3cc5ddde93fc/download/beach-information-csv.csv
curl -L -o data/dictionary.pdf $B/4744ce19-b2e6-48cc-9fe5-95f460bee7e0/download/beach-watch-data-dictionary.pdf
curl -L -o data/results.csv    $B/7bd961cf-abe4-433b-8033-378161237ff3/download/beach-monitoring-results.csv

# 2) 기상 — NOAA GHCN-Daily (관측소 76곳, 수 분~십여 분)
curl -o data/ghcnd-inventory.txt https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt
.venv/bin/python fetch.py weather_ghcn
# 3) 지형 — AWS Terrain Tiles (수 분)
.venv/bin/python fetch.py dem
# 4) 주변 시설 — OSM Overpass. 커밋된 격자는 건너뛰고 남은 격자만 받음 (서버 상태에 따라 수 분~수십 분)
.venv/bin/python fetch.py osm
# (위성 타일은 site_labels.csv가 있으니 불필요. 다시 판독할 때만: .venv/bin/python fetch.py tiles)

# 5) 피처 → 평가 → 진단
.venv/bin/python build.py              # → data/features.parquet (약 30초)
.venv/bin/python evaluate.py quick     # 주 모델 + 강우 규칙만 (~20분, 10코어 맥)
.venv/bin/python evaluate.py           # + 비교 모델 3개 (~1시간)
.venv/bin/python explain.py            # 영향 요소 진단 (~2분)
```
2~4는 서로 독립이라 동시에 돌려도 된다(1이 끝나기 전에 시작해도 됨 — `stations.csv`만 있으면 됨).

### 막혔던 곳 (2026-12-06)
- `fetch.py weather`(Open-Meteo ERA5)는 **쓰지 말 것**: 시간당 호출 한도로 21년 × 64격자를 받을 수 없다 → GHCN으로 바꿈.
  NCEI 전체 이력 파일(`/data/global-historical-climatology-network-daily/access/*.csv`)은 서버가 느려(약 13KB/s) 기간을 자르는 access API를 쓴다.
- Overpass: `overpass-api.de` 406/502, `overpass.private.coffee` DB 오류, `kumi`·`mail.ru` 504가 번갈아 났다. `fetch.MIRRORS`로 바꿀 수 있다.
  Geofabrik 캘리포니아 전체 파일(`california-latest.osm.pbf` + `pip install osmium`)이 대안이지만 1GB 넘고 당시 11KB/s였다.
- 위성 타일·DEM 서버는 연결당 느려서 스레드로 병렬 요청한다(이미 코드에 반영).

### 위성 판독을 다시 해야 할 때
`python fetch.py tiles` → 지점 목록(`data/sites.csv`)을 8묶음으로 나눠 서브에이전트에게 `LABELING.md` 기준표대로 판독시킴 → 열
`site,marker_ok,substrate,shape,creek_mouth,storm_drain,pier,harbor_marina,jetty,backshore,urban_density,wave_exposure,beach_width,confidence,note`
CSV를 합쳐 `sites.csv`와 site로 붙여 `data/site_labels.csv`로 저장. site 번호는 `fetch.station_sites()`가 정점 순서대로 300m 안을 묶어 매기므로
`stations.csv`가 바뀌면 번호도 바뀐다 → 그때는 판독을 다시 하거나 좌표로 다시 붙일 것.
판독 결과: `marker_ok=0` 44곳(십자가 해안이 아님 → 판독 피처 결측 처리), 신뢰도 1이 13곳. 사람 검수는 아직 안 함.

## 알려진 한계
- 자료에 재채수(초과 뒤 확인 채수) 표시가 없다 → 초과 직후 채수가 늘어나는 선택 편향이 남아 있을 수 있다.
- 기상은 관측소 값이라 정점마다 거리가 다르다(최대 25km). 25곳은 결측(기상 결측 행 5.6%).
- 위성 판독은 LLM 1회 판독이고 사람 검수 전이다. 영상 촬영 시점을 모른다.
- 정확도는 다수 클래스(0.918)보다 낮다 — scale_pos_weight로 초과를 놓치지 않게 맞춘 결과. 판단은 AUC·균형정확도로.
