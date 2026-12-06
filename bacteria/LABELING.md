# 위성영상 판독 기준표 (LLM 판독, 사람 검수 전)

영상: `data/tiles/{site}.jpg` — Esri World Imagery z17, 3×3 타일(768px, 약 900m × 900m, 위가 북쪽).
빨간 십자 = 수질 채수 정점 위치. 영상은 촬영 시기를 알 수 없고(수년 차이 가능), 라벨은 '정적 지형·시설'만 본다.
보이지 않는 것은 추측하지 말고 0 또는 해당 없음으로 적고, 애매하면 confidence를 낮춘다.

| 열 | 값 | 기준 |
|---|---|---|
| `marker_ok` | 0/1 | 십자가 해안선(물–모래/바위 경계) 약 150m 안에 있으면 1. 내륙·먼바다·주차장 한가운데면 0 |
| `substrate` | sand / gravel / rock / mixed / none | 십자 주변 해안의 주된 바닥 |
| `shape` | open / semi / enclosed | open = 곧은 해안, 파도 직접. semi = 곶·방파제로 일부 막힌 만. enclosed = 항구·석호·만 안쪽, 파도 거의 없음 |
| `creek_mouth` | 0 / 1 / 2 | 0 = 영상 안에 하천·수로 유입 없음. 1 = 영상 안 어딘가에 작은 개울·배수로·수로가 바다로 들어감. 2 = 십자 약 200m 안에 하천·석호 입구 |
| `storm_drain` | 0/1 | 해변에 배수관·암거 출구·콘크리트 배수 수로가 보임 |
| `pier` | 0/1 | 영상 안에 잔교(pier) |
| `harbor_marina` | 0/1 | 영상 안에 항구·마리나(계류된 배 여러 척) |
| `jetty` | 0/1 | 방파제·돌제(jetty/groin) |
| `backshore` | natural / park / residential / urban / industrial / agricultural | 해변 바로 뒤 약 200m의 주된 토지이용. park = 잔디·주차장·공원시설 |
| `urban_density` | 0–3 | 영상 전체에서 건물·포장면 비율. 0 없음, 1 약간, 2 절반가량, 3 대부분 |
| `wave_exposure` | 0 / 1 / 2 | 0 = 파도 거의 없음(만·항구 안). 1 = 약한 파도. 2 = 넓은 쇄파대(흰 파도 띠) |
| `beach_width` | none / narrow / wide | 모래사장 폭. none = 모래사장 없음(바위·호안), narrow < 약 30m, wide ≥ 30m |
| `confidence` | 1–3 | 1 낮음(구름·저해상도·애매), 2 보통, 3 높음 |
| `note` | 영어 짧게 | 판단 근거 한 줄 |
