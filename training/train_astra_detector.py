# -*- coding: utf-8 -*-
"""Reproduce the calibrated Astra degradation detector artifacts."""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score, precision_score, recall_score, f1_score
from gpt_detecter.features import CODE_FEATURES, FULL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'training' / 'data' / 'astra_run_code_features.json'
ART = ROOT / 'gpt_detecter' / 'artifacts'
ART.mkdir(parents=True, exist_ok=True)

def ece(yy, pp, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for i in range(bins):
        m = (pp >= edges[i]) & (pp < edges[i + 1]); n = int(m.sum())
        if n: e += n / len(yy) * abs(float(yy[m].mean()) - float(pp[m].mean()))
    return float(e)

def metrics(yt, yp, thr=0.5):
    pred = (yp >= thr).astype(int)
    out = {'n': int(len(yt)), 'pos': int(yt.sum())}
    if len(set(yt.tolist())) > 1:
        out.update({'auc': round(float(roc_auc_score(yt, yp)), 4), 'ap': round(float(average_precision_score(yt, yp)), 4)})
    out.update({'brier': round(float(brier_score_loss(yt, yp)), 4), 'ece': round(ece(yt, yp), 4), 'acc': round(float(accuracy_score(yt, pred)), 4),
                'prec': round(float(precision_score(yt, pred, zero_division=0)), 4), 'rec': round(float(recall_score(yt, pred, zero_division=0)), 4), 'f1': round(float(f1_score(yt, pred, zero_division=0)), 4)})
    return out

def make_cal():
    base = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, class_weight='balanced', random_state=42)
    return CalibratedClassifierCV(estimator=base, method='isotonic', cv=StratifiedKFold(4, shuffle=True, random_state=42))

def main():
    df = pd.DataFrame(json.load(open(DATA, encoding='utf-8'))['rows'])
    df['golden'] = df.date.isin(['2026-12-18', '2026-12-19']).astype(int)
    y = df.golden.values
    sets = {'code_only': CODE_FEATURES, 'full_style': FULL_FEATURES}
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    allres = {}; oofs = {}
    for setname, feats in sets.items():
        X = df[feats].fillna(0).values.astype(float)
        oof = np.zeros(len(df)); t0 = time.time()
        for tr, te in skf.split(X, y):
            m = make_cal(); m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        oofs[setname] = oof
        cv = metrics(y, oof)
        rng = np.random.default_rng(42); bs = []
        for _ in range(300):
            idx = rng.integers(0, len(y), len(y))
            if len(set(y[idx].tolist())) > 1: bs.append(roc_auc_score(y[idx], oof[idx]))
        cv['auc_ci95'] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        tr = (df.seg != 25).values; te = ~tr
        m = make_cal(); m.fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        seg = metrics(y[te], p)
        tr = (df.date <= '2026-12-19').values; te = ~tr
        m = make_cal(); m.fit(X[tr], y[tr]); pf = m.predict_proba(X[te])[:, 1]
        fut = {'n': int(te.sum()), 'mean_p_golden': round(float(pf.mean()), 4), 'flag_golden_rate': round(float((pf >= 0.5).mean()), 4), 'mean_p_degraded': round(float(1 - pf.mean()), 4)}
        final = make_cal(); final.fit(X, y)
        joblib.dump({'model': final, 'feature_set': setname, 'features': feats, 'trained_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'note': 'isotonic-calibrated HistGradientBoosting; label=1 golden'}, ART / ('astra_' + setname + '_model.joblib'))
        allres[setname] = {'cv': cv, 'seg25_holdout': seg, 'future_holdout': fut, 'cv_seconds': round(time.time() - t0, 1)}
        print(setname, allres[setname])
    def rule(mask):
        pred = mask.astype(int)
        return {'n_pred': int(pred.sum()), 'precision': round(float(precision_score(y, pred, zero_division=0)), 3), 'recall': round(float(recall_score(y, pred, zero_division=0)), 3), 'f1': round(float(f1_score(y, pred, zero_division=0)), 3), 'golden_coverage': round(float(pred[y == 1].mean()), 3), 'recent_flagged_full_rate': round(float(pred[df.date >= '2026-12-25'].mean()), 3)}
    rules = {
        'static_tool_calls>=5': rule(df.static_tool_calls >= 5),
        'static_tool_calls>=5 and code_len>=2500': rule((df.static_tool_calls >= 5) & (df.code_len >= 2500)),
        'static_tool_calls>=3 and code_len>=1500': rule((df.static_tool_calls >= 3) & (df.code_len >= 1500)),
        'unique_tools>=3 and helper_defs>=2': rule((df.unique_tools >= 3) & (df.helper_defs >= 2)),
    }
    gold = df[df.golden == 1]; recent = df[df.date >= '2026-12-25']
    meta = {'seg', 'seq', 'id', 'time', 'date', 'turn', 'step', 'n', 'msg_seq', 'desc', 'golden'}
    allfeats = [c for c in df.columns if c not in meta and c not in ('assistant_input_tokens', 'assistant_cache_read_tokens')]
    univ = sorted([{'feature': c, 'auc': round(float(roc_auc_score(df.golden, df[c].fillna(0))), 4), 'golden_median': round(float(gold[c].median()), 2), 'recent_median': round(float(recent[c].median()), 2)} for c in allfeats], key=lambda z: abs(z['auc'] - 0.5), reverse=True)
    def stats(g): return {c: {'p10': round(float(g[c].quantile(.1)), 2), 'p25': round(float(g[c].quantile(.25)), 2), 'p50': round(float(g[c].quantile(.5)), 2), 'p75': round(float(g[c].quantile(.75)), 2), 'p90': round(float(g[c].quantile(.9)), 2), 'mean': round(float(g[c].mean()), 2)} for c in allfeats}
    lib = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'source': 'DSH Astra run_code 2026-12-12..12-27; labels golden=12-18/19 (n=410) vs rest (n=9732)', 'features': allfeats, 'golden_n': int(len(gold)), 'degraded_n': int(len(df) - len(gold)), 'univariate_top': univ[:30], 'golden_stats': stats(gold), 'recent_stats': stats(recent), 'simple_rules': rules, 'models': allres}
    json.dump(lib, open(ART / 'astra_feature_library.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    primary = 'code_only'; p = oofs[primary]
    out = df[['seg', 'seq', 'id', 'time', 'date', 'turn', 'step', 'n', 'golden']].copy()
    out['p_golden_oof'] = np.round(p, 6); out['p_degraded_oof'] = np.round(1 - p, 6); out['verdict'] = np.where(p >= 0.5, 'full_power_like', 'degraded_like'); out['confidence'] = np.round(np.maximum(p, 1 - p), 6)
    rep = ROOT / 'reports'; rep.mkdir(exist_ok=True)
    out.to_csv(rep / 'astra_degradation_predictions_20261227.csv', index=False, encoding='utf-8-sig')
    daily = out.groupby('date').agg(n=('n', 'size'), mean_n=('n', 'mean'), golden=('golden', 'mean'), mean_p_golden=('p_golden_oof', 'mean'), mean_p_degraded=('p_degraded_oof', 'mean'), flag_degraded_rate=('verdict', lambda s: (s == 'degraded_like').mean())).reset_index()
    daily.to_csv(rep / 'astra_degradation_daily_20261227.csv', index=False, encoding='utf-8-sig')
    json.dump({'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'primary_feature_set': primary, 'daily': daily.to_dict(orient='records'), 'metrics': allres, 'rules': rules}, open(ART / 'astra_metrics.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved artifacts')

if __name__ == '__main__':
    main()
