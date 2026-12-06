"""주 지표: 처음 보는 시기 + 처음 보는 지역 (해변 쓰레기 A23과 같은 설계). 실행 전에 고정한 규칙:

- 시기: 기준일 2010-01 ~ 2025-07, 반년마다. 기준일 이전 자료로만 학습 → 이후 6개월 예측.
- 지역: 정점을 좌표 KMeans 60개 블록으로 묶어 블록 단위 5-fold. 시험 정점 10km 안의 학습 정점은 학습에서 뺀다
  (해안선이 이어져 10km 단일 연결 묶음은 캘리포니아 남부 전체가 한 묶음이 되므로 '블록 + 10km 완충'으로 같은 원칙을 지킴).
- 점수: 기간 안 쌍 AUC (기간별 AUC를 초과×비초과 쌍 수로 가중 평균). 양성 10건 미만 기간은 표에서 표시만.
  균형정확도(확률 0.5, scale_pos_weight 보정)와 정확도·다수 클래스 정확도도 함께.
- 모델: 해변 쓰레기와 같은 XGBoost PARAMS_CLS (../train.py). 주 모델은 seed 3회 평균, 비교 모델은 seed 1회(계산량).
- 비교 (미리 정함): 주 모델 = 전체 피처 / 강우 규칙(전 3일 강수, 2.5mm 이상이면 주의보 — 현행 관행) /
  기상+계절만 / 정적 피처만 / 위성 판독 제외. 차이의 95% 구간 = 시험 블록 bootstrap.
- 위성 판독에서 marker_ok=0(십자가 해안이 아님)인 정점은 판독 피처를 결측으로.
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from train import PARAMS_CLS  # 해변 쓰레기와 같은 설정
from build import WEATHER

SEEDS = [0, 1, 2]
BUFFER_KM = 10
CUTOFFS = pd.date_range('2010-01-01', '2025-07-01', freq='6MS')
FORBIDDEN = {'Station_id', 'date', 'lat', 'lng', 'y', 'marker_ok'}


def blocks_of(df):
    st = df.groupby('Station_id')[['lat', 'lng']].first()
    lab = KMeans(60, n_init=10, random_state=0).fit_predict(np.c_[st.lat, st.lng * np.cos(np.radians(st.lat))])
    return df.Station_id.map(pd.Series(lab, index=st.index)).values, st


def feature_sets(df):
    season = ['month_sin', 'month_cos']
    image = [c for c in df if c.startswith('i_')]
    static = [c for c in df if c not in FORBIDDEN and c not in WEATHER + season]
    sets = {'전체 (주 모델)': WEATHER + season + static, '기상+계절만': WEATHER + season,
            '정적 피처만': static, '위성 판독 제외': WEATHER + season + [c for c in static if c not in image]}
    for v in sets.values():
        assert not set(v) & FORBIDDEN
    return sets


def predict(df, cols, groups, D, win_of, seed):
    """행별 확률. 각 행은 자기 기간·자기 fold에서 한 번만 예측."""
    P = np.full(len(df), np.nan)
    y, dates, sidx = df.y.values, df.date.values, df.sidx.values
    for w, c in enumerate(CUTOFFS):
        for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(df, y, groups):
            te = te[win_of[te] == w]
            if not len(te):
                continue
            near = D[np.unique(sidx[te])].min(0) <= BUFFER_KM  # 시험 정점 10km 안 정점
            tr = tr[(dates[tr] < np.datetime64(c)) & ~near[sidx[tr]]]
            yt = y[tr]
            if yt.min() == yt.max():
                continue
            m = XGBClassifier(**PARAMS_CLS, scale_pos_weight=(yt == 0).sum() / yt.sum(), random_state=seed, tree_method='hist')
            P[te] = m.fit(df.iloc[tr][cols], yt).predict_proba(df.iloc[te][cols])[:, 1]
    return P


def pair_auc(y, p, win, idx):
    num = den = 0.0
    for w in np.unique(win[idx]):
        i = idx[win[idx] == w]
        pos = y[i].sum()
        if 0 < pos < len(i):
            pairs = pos * (len(i) - pos); num += roc_auc_score(y[i], p[i]) * pairs; den += pairs
    return num / den if den else np.nan


def main():
    df = pd.read_parquet('data/features.parquet').sort_values(['date', 'Station_id']).reset_index(drop=True)
    if 'marker_ok' in df:
        img = [c for c in df if c.startswith('i_')]
        df.loc[df.marker_ok != 1, img] = np.nan
    groups, st = blocks_of(df)
    st['sidx'] = np.arange(len(st)); df['sidx'] = df.Station_id.map(st.sidx).values
    la, ln = np.radians(st.lat.values), np.radians(st.lng.values)
    D = 6371 * 2 * np.arcsin(np.sqrt(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((ln[:, None] - ln) / 2) ** 2))
    win_of = np.full(len(df), -1)
    for w, c in enumerate(CUTOFFS):
        win_of[((df.date >= c) & (df.date < c + pd.DateOffset(months=6))).values] = w
    y = df.y.values
    print(f'{len(df):,} rows · {len(st)} stations · {df.date.min():%Y-%m}~{df.date.max():%Y-%m} · exceed {y.mean():.1%}', flush=True)

    scores = {'강우 규칙 (전 3일 강수)': df.rain_3d.fillna(0).values}
    sets = feature_sets(df)
    if 'quick' in sys.argv:  # 예비 점검: 주 모델만
        sets = {k: v for k, v in sets.items() if k == '전체 (주 모델)'}
    for name, cols in sets.items():
        seeds = SEEDS if name == '전체 (주 모델)' else SEEDS[:1]  # 비교 모델은 seed 1회 (계산량)
        scores[name] = np.nanmean([predict(df, cols, groups, D, win_of, s) for s in seeds], 0)
        print(name, 'done', flush=True)
    tested = np.flatnonzero((win_of >= 0) & ~np.isnan(scores['전체 (주 모델)']))

    rows, main_p = [], scores['전체 (주 모델)']
    rng, blocks = np.random.default_rng(0), np.unique(groups[tested])
    boots = [np.concatenate([tested[groups[tested] == b] for b in rng.choice(blocks, len(blocks))]) for _ in range(300)]
    for name, p in scores.items():
        rule = name.startswith('강우')
        pred = (p >= 2.5) if rule else (p > 0.5)
        d = [pair_auc(y, main_p, win_of, b) - pair_auc(y, p, win_of, b) for b in boots] if name != '전체 (주 모델)' else None
        rows.append(dict(model=name, pair_AUC=round(pair_auc(y, p, win_of, tested), 3),
                         balanced_acc=round(balanced_accuracy_score(y[tested], pred[tested]), 3),
                         accuracy=round((pred[tested] == y[tested]).mean(), 3),
                         main_minus_this=f'{np.nanmean(d):+.3f} ({np.nanpercentile(d, 2.5):+.3f}~{np.nanpercentile(d, 97.5):+.3f})' if d else ''))
    res = pd.DataFrame(rows)
    res['majority_acc'] = round(max(y[tested].mean(), 1 - y[tested].mean()), 3)
    per = []
    for w, c in enumerate(CUTOFFS):
        i = tested[win_of[tested] == w]
        pos = int(y[i].sum())
        per.append(dict(window=f'{c:%Y-%m}~+6m', test_rows=len(i), test_stations=df.Station_id.values[i].size and len(np.unique(df.Station_id.values[i])),
                        exceed=pos, **{k: round(roc_auc_score(y[i], s[i]), 3) if 0 < pos < len(i) else None for k, s in scores.items()},
                        judged=pos >= 10))
    os.makedirs('outputs', exist_ok=True)
    tag = '_quick' if 'quick' in sys.argv else ''
    res.to_csv(f'outputs/main{tag}.csv', index=False); pd.DataFrame(per).to_csv(f'outputs/per_window{tag}.csv', index=False)
    print(res.to_string(index=False)); print(pd.DataFrame(per).to_string(index=False))


if __name__ == '__main__':
    main()
