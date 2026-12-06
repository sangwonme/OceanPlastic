"""어떤 요소가 세균 초과를 설명하나 — 강우 말고 무엇이 남았나 (진단용, 채택 판단에 안 씀).

1. 초과 중 '비 안 온 날'(전 3일 < 2.5mm) 비율 → 강우 규칙이 원리상 놓치는 몫
2. 정점 간 차이의 크기: 정점 장기 초과율(같은 정점 과거 = 누설, 상한 확인용)로 맞힌 AUC vs 강우만
3. 정점 수준 상관: 정적 피처 ↔ 정점 초과율 (Spearman), 맑은 날 초과율에서도
4. 블록별 기여: XGBoost SHAP 값(pred_contribs) |평균| 을 블록으로 합침 — 전체, 맑은 날, 비 온 날
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from train import PARAMS_CLS
import evaluate as E
from build import WEATHER


def block(c):
    if c in WEATHER: return 'rain/weather'
    if c.startswith('month'): return 'season'
    if c.startswith('i_'): return 'image (LLM)'
    if c.split('_')[0] in ('land', 'elev', 'slope'): return 'terrain (DEM)'
    if c.startswith('m_'): return 'meta (bay)'
    return 'osm'


def main():
    X = pd.read_parquet('data/features.parquet')
    if 'marker_ok' in X:
        X.loc[X.marker_ok != 1, [c for c in X if c.startswith('i_')]] = np.nan
    y = X.y.values
    dry = (X.rain_3d.fillna(0) < 2.5).values
    print(f'1) 초과 {y.sum():,}건 중 비 안 온 날(전 3일 < 2.5mm) {y[dry].sum() / y.sum():.1%} '
          f'| 초과율 맑은 날 {y[dry].mean():.1%}, 비 온 날 {y[~dry].mean():.1%}')

    rate = X.groupby('Station_id').y.transform('mean').values
    print(f'2) 정점 장기 초과율 하나로 AUC {roc_auc_score(y, rate):.3f} (누설 — 정적 정보의 상한) '
          f'| 전 3일 강수 하나로 {roc_auc_score(y, X.rain_3d.fillna(0)):.3f} '
          f'| 맑은 날만: 정점 초과율 {roc_auc_score(y[dry], rate[dry]):.3f}')
    st = X.groupby('Station_id').agg(rate=('y', 'mean'), n=('y', 'size'))
    st['dry_rate'] = X[dry].groupby('Station_id').y.mean()
    print(f'   정점 초과율 분포 (채수 100건 이상 정점): {st[st.n >= 100].rate.describe(percentiles=[.1, .5, .9]).round(3).to_dict()}')

    cols = E.feature_sets(X)['전체 (주 모델)']
    static = [c for c in cols if block(c) not in ('rain/weather', 'season')]
    S = X.groupby('Station_id')[static].first().join(st)
    S = S[S.n >= 100]
    rho = S[static].corrwith(S.rate, method='spearman').rename('rho_all').to_frame()
    rho['rho_dry'] = S[static].corrwith(S.dry_rate, method='spearman')
    rho['block'] = [block(c) for c in rho.index]
    rho = rho.reindex(rho.rho_all.abs().sort_values(ascending=False).index)
    print(f'3) 정점 수준 Spearman (정점 {len(S)}곳, 채수 100건 이상) — 상위 15')
    print(rho.head(15).round(3).to_string())

    m = XGBClassifier(**PARAMS_CLS, scale_pos_weight=(y == 0).sum() / y.sum(), random_state=0).fit(X[cols], y)
    contrib = m.get_booster().predict(__import__('xgboost').DMatrix(X[cols]), pred_contribs=True)[:, :-1]
    A = pd.DataFrame(np.abs(contrib), columns=cols)
    out = pd.DataFrame({'all': A.mean(), 'dry days': A[dry].mean(), 'wet days': A[~dry].mean()})
    blk = out.groupby([block(c) for c in out.index]).sum()
    print('4) 블록별 SHAP |평균| 비중')
    print((blk / blk.sum()).round(3).sort_values('all', ascending=False).to_string())
    print('   비강우 피처 상위 10 (전체 SHAP 비중)')
    nr = out.loc[[block(c) != 'rain/weather' for c in out.index], 'all']
    print((nr / out['all'].sum()).sort_values(ascending=False).head(10).round(3).to_string())
    os.makedirs('outputs', exist_ok=True)
    rho.to_csv('outputs/explain_station_corr.csv'); blk.to_csv('outputs/explain_blocks.csv')


if __name__ == '__main__':
    main()
