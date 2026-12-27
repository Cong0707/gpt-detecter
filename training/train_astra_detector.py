# -*- coding: utf-8 -*-
"""Train calibrated qualification detectors.

Training uses RAW DSH run_code features and RAW session labels:
qualified = actual tool-call count n >= 5. Model outputs are never used as
training labels. The private training dataset is not shipped; point
GPT_DETECTER_DATA at your own feature JSON to reproduce the pipeline.
"""
import json, os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpt_detecter.features import CODE_FEATURES, FULL_FEATURES

DATA = Path(os.environ.get('GPT_DETECTER_DATA', ROOT / 'training' / 'data' / 'astra_run_code_features.json'))
ART = ROOT / 'gpt_detecter' / 'artifacts'
ART.mkdir(parents=True, exist_ok=True)
TARGET_N = 5
VERSION = '0.2.0'
TEST_START, TEST_END = '2026-12-26', '2026-12-27'
ROLLING_START = '2026-12-20'

def ece(yy, pp, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for i in range(bins):
        m = (pp >= edges[i]) & (pp < edges[i + 1]); n = int(m.sum())
        if n: e += n / len(yy) * abs(float(yy[m].mean()) - float(pp[m].mean()))
    return float(e)

def metrics(yt, yp, thr=0.5):
    pred = (yp >= thr).astype(int)
    out = {'n': int(len(yt)), 'pos': int(yt.sum()), 'base_rate': round(float(yt.mean()), 4)}
    if len(set(yt.tolist())) > 1:
        out.update({'auc': round(float(roc_auc_score(yt, yp)), 4), 'ap': round(float(average_precision_score(yt, yp)), 4)})
    out.update({'brier': round(float(brier_score_loss(yt, yp)), 4), 'ece': round(ece(yt, yp), 4), 'acc': round(float(accuracy_score(yt, pred)), 4),
                'prec': round(float(precision_score(yt, pred, zero_division=0)), 4), 'rec': round(float(recall_score(yt, pred, zero_division=0)), 4),
                'f1': round(float(f1_score(yt, pred, zero_division=0)), 4),
                'mean_p_positive': round(float(yp[yt == 1].mean()), 4) if yt.sum() else None,
                'mean_p_negative': round(float(yp[yt == 0].mean()), 4) if (1 - yt).sum() else None})
    return out

def make_cal():
    base = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, class_weight='balanced', random_state=42)
    return CalibratedClassifierCV(estimator=base, method='isotonic', cv=StratifiedKFold(3, shuffle=True, random_state=42))

def fit_cal(X, y):
    m = make_cal(); m.fit(X, y); return m

def main():
    df = pd.DataFrame(json.load(open(DATA, encoding='utf-8'))['rows'])
    df['qualified'] = (df['n'] >= TARGET_N).astype(int)
    y = df.qualified.values
    allres = {}
    for setname, feats in [('code_only', CODE_FEATURES), ('full_style', FULL_FEATURES)]:
        X = df[feats].fillna(0).values.astype(float)
        res = {'target': 'qualified = actual tool-call count n >= ' + str(TARGET_N), 'train_n': int(len(df)), 'positive_n': int(y.sum())}
        tr = (df.date <= '2026-12-25').values; te = df.date.isin([TEST_START, TEST_END]).values
        m = fit_cal(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        res['temporal_train_le_12_25_test_12_26_27'] = metrics(y[te], p)
        tr = (df.date <= '2026-12-26').values; te = (df.date == TEST_END).values
        m = fit_cal(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        res['temporal_train_le_12_26_test_12_27'] = metrics(y[te], p)
        tr = (df.date == '2026-12-26').values; te = (df.date == '2026-12-27').values
        if y[tr].sum() and y[tr].sum() < tr.sum():
            m = fit_cal(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
            res['temporal_train_12_26_test_12_27'] = metrics(y[te], p)
        rolling = []
        for d in sorted(df.date.unique()):
            if d < ROLLING_START or d > TEST_END: continue
            tr = (df.date < d).values; te = (df.date == d).values
            if not tr.any() or not te.any(): continue
            if y[tr].sum() == 0 or y[tr].sum() == tr.sum():
                rolling.append({'date': d, 'n': int(te.sum()), 'actual_qualified_rate': round(float(y[te].mean()), 4), 'note': 'training labels single-class; skipped'}); continue
            m = fit_cal(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
            row = {'date': d, 'n': int(te.sum()), 'actual_qualified_rate': round(float(y[te].mean()), 4), 'mean_p_qualified': round(float(p.mean()), 4), 'brier': round(float(brier_score_loss(y[te], p)), 4), 'ece': round(ece(y[te], p), 4)}
            if len(set(y[te].tolist())) > 1: row['auc'] = round(float(roc_auc_score(y[te], p)), 4)
            rolling.append(row)
        res['rolling_origin_daily'] = rolling
        skf = StratifiedKFold(5, shuffle=True, random_state=42); oof = np.zeros(len(df))
        for tr, te in skf.split(X, y):
            m = fit_cal(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        res['random_5fold_optimistic'] = metrics(y, oof)
        final = fit_cal(X, y)
        joblib.dump({'model': final, 'feature_set': setname, 'features': feats, 'target': 'qualified_n_ge_' + str(TARGET_N), 'version': VERSION, 'trained_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'note': 'isotonic-calibrated HistGradientBoosting trained on raw session features; label=1 if actual tool-call count n >= ' + str(TARGET_N)}, ART / ('astra_' + setname + '_model.joblib'))
        allres[setname] = res
        print(setname, 'temporal_12-26/27', res['temporal_train_le_12_25_test_12_26_27'])
    q = df[df.qualified == 1]; dg = df[df.qualified == 0]
    univ = []
    for c in FULL_FEATURES:
        try: auc = float(roc_auc_score(y, df[c].fillna(0)))
        except Exception: continue
        univ.append({'feature': c, 'auc': round(auc, 4), 'qualified_median': round(float(q[c].median()), 2), 'degraded_median': round(float(dg[c].median()), 2)})
    def stats(g):
        return {c: {'p10': round(float(g[c].quantile(.1)), 2), 'p25': round(float(g[c].quantile(.25)), 2), 'p50': round(float(g[c].quantile(.5)), 2), 'p75': round(float(g[c].quantile(.75)), 2), 'p90': round(float(g[c].quantile(.9)), 2), 'mean': round(float(g[c].mean()), 2)} for c in FULL_FEATURES}
    lib = {
        'version': VERSION, 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source': 'DSH Astra run_code 2026-12-12..12-27; target = qualified when actual tool-call count n >= ' + str(TARGET_N),
        'target_n_threshold': TARGET_N, 'features': FULL_FEATURES,
        'qualified_n': int(y.sum()), 'degraded_n': int(len(df) - y.sum()), 'qualified_rate': round(float(y.mean()), 4),
        'univariate_top': sorted(univ, key=lambda z: abs(z['auc'] - 0.5), reverse=True)[:30],
        'qualified_stats': stats(q), 'degraded_stats': stats(dg), 'models': allres,
        'notes': 'Labels are the actual per-call DSH tool-call count n >= 5, not a date window. Training data is private and not shipped.'
    }
    json.dump(lib, open(ART / 'astra_feature_library.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    metrics_out = {
        'version': VERSION, 'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'target': 'qualified = actual tool-call count n >= ' + str(TARGET_N), 'target_n_threshold': TARGET_N,
        'primary_feature_set': 'code_only',
        'dataset': {'n': int(len(df)), 'qualified_n': int(y.sum()), 'degraded_n': int(len(df) - y.sum()), 'qualified_rate': round(float(y.mean()), 4), 'date_min': str(df.date.min()), 'date_max': str(df.date.max())},
        'models': allres,
        'notes': ['Raw run_code features and raw session tool-call counts only; model outputs are never used as training labels.', 'Temporal holdouts are the primary validation.', 'Random 5-fold CV mixes dates and is kept only as an optimistic reference.', 'Training data is private and not distributed with the repository.']
    }
    json.dump(metrics_out, open(ART / 'astra_metrics.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved artifacts')

if __name__ == '__main__':
    main()
