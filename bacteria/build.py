"""data/ 원자료 → data/features.parquet (채수 1건 = 1행).

타깃: 장구균(Enterococcus) 단일 시료 > 104 /100mL — 캘리포니아 AB411 해수욕장 단일 시료 기준 (CA Code of Regulations
Title 17 §7958). '<'(검출 한계 미만)는 기준 이하, '>'(상한 초과)는 초과로 본다.
제외: 재채수(초과 뒤 확인용 — 결과를 보고 고른 채수라 선택 편향), 해수가 아닌 정점, 좌표 없는 정점.

피처 블록 (전부 채수일 '전날'까지의 정보만 — 당일 강우·현장 관측(StormDrainFlow 등)은 쓰지 않음):
  weather : NOAA GHCN-Daily 가까운 관측소 — 전날·3·7·30일 강수, 마지막 비(≥2.5mm) 이후 일수, 최고기온, 풍속
  season  : 월 (sin, cos)
  dem     : 정점 주변 500m·2km·5km 육지 비율, 평균·최고 고도, 평균 경사 (AWS Terrain Tiles)
  osm     : 하수처리장·배출구·마리나·항구·부두·하천·수로·석호·반려견 공원·화장실·농지·주거지까지 거리, 1·5km 안 개수
  meta    : 데이터셋에 적힌 정적 속성 (만·내해 여부, 해변 길이)
  image   : 위성영상 LLM 판독 (LABELING.md) — data/site_labels.csv
금지: 정점 ID·좌표·날짜 자체, 같은 정점의 과거 결과 (처음 보는 해변에도 적용 가능해야 함).
"""
import numpy as np, pandas as pd
import fetch

D = 'data/'
THRESHOLD = 104  # /100mL


def load_results():
    cols = ['SampleDate', 'Parameter', 'Qualifier', 'Result', 'Unit', 'SampleType', 'Station_id']
    r = pd.read_csv(D + 'results.csv', usecols=cols, encoding='utf-8-sig', low_memory=False)
    r = r[r.Parameter.str.contains('Enterococcus', case=False, na=False)]
    r = r[r.Unit.isin(['MPN/100ml', 'CFU/100ml'])]  # qPCR(Copies)는 기준이 달라 제외
    r = r[r.SampleType.isin(['Results', 'Grab', 'AB411', 'Duplicate'])]  # QC 제외. 재채수 표시는 자료에 없음 (README 한계 참고)
    r = r[~r.Qualifier.isin(['NS', 'P', 'C', 'CG'])]  # 미채수·정성 결과 제외. ND(불검출)는 기준 이하
    r['date'] = pd.to_datetime(r.SampleDate, errors='coerce', format='mixed')
    r['value'] = pd.to_numeric(r.Result, errors='coerce')
    r.loc[r.Qualifier == 'ND', 'value'] = 0
    r = r.dropna(subset=['date', 'value'])
    r = r[r.date >= '2005-01-01']  # 기상 자료 시작 (ERA5 2004-11~, 30일 누적 강수가 차도록)
    q = r.Qualifier.fillna('=').astype(str)
    r['y'] = ((r.value > THRESHOLD) & ~q.str.startswith('<')) | (q.str.startswith('>') & (r.value >= THRESHOLD))
    # 같은 정점·같은 날 여러 시료(중복 시료) → 하나라도 초과면 초과
    return r.groupby(['Station_id', 'date'], as_index=False).y.max().astype({'y': int})


def weather_features(r):
    """정점별 일 기상 = 가까운 GHCN 관측소 순서대로 처음 있는 값. 피처는 모두 전날까지."""
    g = pd.read_csv(D + 'ghcn_daily.csv', parse_dates=['DATE'])
    pv = {c: g.pivot_table(index='DATE', columns='ghcn', values=c) for c in ('PRCP', 'TMAX', 'AWND')}
    days = pd.date_range('2004-11-01', g.DATE.max())
    pick = pd.read_csv(D + 'ghcn_pick.csv').dropna()
    out = []
    for sid, ids in pick[pick.Station_id.isin(r.Station_id)].values:
        ids = ids.split()
        ser = {}
        for c, t in pv.items():
            v = pd.Series(np.nan, index=days)
            for i in ids:
                if i in t:
                    v = v.combine_first(t[i].reindex(days))
            ser[c] = v
        rain, tmax, wind = ser['PRCP'], ser['TMAX'], ser['AWND']
        prev = rain.shift(1)
        f = pd.DataFrame({'date': days, 'Station_id': sid, 'rain_1d': prev.values})
        for k in (3, 7, 30):
            f[f'rain_{k}d'] = prev.rolling(k, min_periods=max(1, k // 2)).sum().values
        f['rain_max_3d'] = prev.rolling(3, min_periods=1).max().values
        wet = pd.Series(np.where(prev >= 2.5, np.arange(len(days)), np.nan), index=days).ffill()  # 0.1 inch 이상 비
        f['days_since_rain'] = (np.arange(len(days)) - wet.values).clip(max=365)
        f['tmax_1d'] = tmax.shift(1).values
        f['tmax_7d'] = tmax.shift(1).rolling(7, min_periods=3).mean().values
        f['wind_1d'] = wind.shift(1).values
        out.append(f)
    return r.merge(pd.concat(out), on=['Station_id', 'date'], how='left')


def osm_features(st):
    f = pd.read_csv(D + 'osm_features.csv')
    out = st[['Station_id']].copy()
    for k, sub in f.groupby('kind'):
        dy = (st.lat.values[:, None] - sub.lat.values[None]) * 111.0
        dx = (st.lng.values[:, None] - sub.lng.values[None]) * 111.0 * np.cos(np.radians(st.lat.values[:, None]))
        d = np.hypot(dx, dy)
        out[f'{k}_near_km'] = d.min(1).clip(max=15)  # 조회 범위가 정점 ±약 15km
        if k not in ('river', 'stream'):  # 선 꼭짓점은 개수가 길이를 뜻해 따로 의미 없음
            out[f'{k}_n_1km'] = (d < 1).sum(1)
            out[f'{k}_n_5km'] = (d < 5).sum(1)
    return out


def image_features(st):
    lab = pd.read_csv(D + 'site_labels.csv')
    m = fetch.station_sites()[['Station_id', 'site']].merge(lab, on='site', how='left')
    cat = {'substrate': ['sand', 'gravel', 'rock', 'mixed'], 'backshore': ['natural', 'park', 'residential', 'urban', 'industrial', 'agricultural']}
    out = m[['Station_id', 'marker_ok']].copy()
    out['i_enclosure'] = m['shape'].map({'open': 0, 'semi': 1, 'enclosed': 2})
    out['i_beach_width'] = m.beach_width.map({'none': 0, 'narrow': 1, 'wide': 2})
    for c in ['creek_mouth', 'storm_drain', 'pier', 'harbor_marina', 'jetty', 'urban_density', 'wave_exposure']:
        out[f'i_{c}'] = m[c]
    for c, vals in cat.items():
        for v in vals:
            out[f'i_{c}_{v}'] = (m[c] == v).astype(float).where(m[c].notna())
    return out


WEATHER = ['rain_1d', 'rain_3d', 'rain_7d', 'rain_30d', 'rain_max_3d', 'days_since_rain', 'tmax_1d', 'tmax_7d', 'wind_1d']


def main():
    st = fetch.stations()
    r = load_results()
    r = r[r.Station_id.isin(st.Station_id)]
    X = weather_features(r)
    X['month_sin'], X['month_cos'] = np.sin(2 * np.pi * X.date.dt.month / 12), np.cos(2 * np.pi * X.date.dt.month / 12)
    X = X.merge(pd.read_csv(D + 'dem_features.csv'), on='Station_id', how='left')
    import os
    if os.path.exists(D + 'osm_features.csv'):
        X = X.merge(osm_features(st), on='Station_id', how='left')
    meta = st[['Station_id', 'lat', 'lng', 'WaterBodyType']].copy()
    meta['m_bay'] = (meta.WaterBodyType != 'Open Coast').astype(int)
    X = X.merge(meta.drop(columns='WaterBodyType'), on='Station_id', how='left')
    if os.path.exists(D + 'site_labels.csv'):
        X = X.merge(image_features(st), on='Station_id', how='left')
    X.to_parquet(D + 'features.parquet', index=False)
    print(f'{len(X):,} rows, {X.Station_id.nunique()} stations, {X.date.min():%Y-%m}~{X.date.max():%Y-%m}, '
          f'exceed {X.y.mean():.1%}, weather missing {X.rain_1d.isna().mean():.1%}')


if __name__ == '__main__':
    main()
