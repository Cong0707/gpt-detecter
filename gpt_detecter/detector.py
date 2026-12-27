# -*- coding: utf-8 -*-
"""Calibrated qualification detector for GPT-6.3-Astra DSH run_code calls."""
import json
from functools import lru_cache
from importlib import resources
import joblib
import numpy as np
from .features import extract_features, CODE_FEATURES, FULL_FEATURES

MODEL_FILES = {
    'code_only': 'astra_code_only_model.joblib',
    'full_style': 'astra_full_style_model.joblib',
}
ARTIFACT_DIR = 'artifacts'

def _artifact_path(name):
    return resources.files('gpt_detecter').joinpath(ARTIFACT_DIR, name)

@lru_cache(maxsize=None)
def load_bundle(feature_set='code_only'):
    if feature_set not in MODEL_FILES:
        raise ValueError('unknown feature set: '+str(feature_set))
    with resources.as_file(_artifact_path(MODEL_FILES[feature_set])) as p:
        bundle = joblib.load(p)
    return bundle

def artifact_json(name):
    with resources.as_file(_artifact_path(name)) as p:
        with open(p, encoding='utf-8') as f:
            return json.load(f)

def _has_assistant(record):
    for k in ('assistant_text','assistant_reasoning','assistant_output_tokens','assistant_tool_blocks','assistant_reasoning_blocks'):
        if record.get(k):
            return True
    return False

def detect_record(record, model='auto', threshold=0.5, include_all_features=False):
    """Estimate qualification (actual DSH tool-call count n>=5) of one run_code record."""
    if not isinstance(record, dict):
        raise TypeError('record must be a dict')
    if model == 'auto':
        feature_set = 'full_style' if _has_assistant(record) else 'code_only'
    else:
        feature_set = model
    if feature_set not in MODEL_FILES:
        raise ValueError('model must be auto, code_only or full_style')
    bundle = load_bundle(feature_set)
    feats = extract_features(
        record.get('code',''), record.get('description', record.get('desc','')),
        assistant_text=record.get('assistant_text',''),
        assistant_reasoning=record.get('assistant_reasoning',''),
        assistant_tool_blocks=record.get('assistant_tool_blocks',0),
        assistant_output_tokens=record.get('assistant_output_tokens',0),
        assistant_reasoning_blocks=record.get('assistant_reasoning_blocks'),
    )
    names = bundle.get('features') or (FULL_FEATURES if feature_set == 'full_style' else CODE_FEATURES)
    vec = np.asarray([[feats.get(n, 0) for n in names]], dtype=float)
    p_qualified = float(bundle['model'].predict_proba(vec)[0, 1])
    p_degraded = 1.0 - p_qualified
    is_degraded = p_degraded >= threshold
    confidence = max(p_qualified, p_degraded)
    level = 'high' if confidence >= 0.8 else ('medium' if confidence >= 0.6 else 'low')
    key_names = ['code_len','static_tool_calls','unique_tools','helper_defs','await_count','question_marks','tool_inspect_calls','desc_len']
    out = {
        'model': feature_set,
        'target': 'qualified_n_ge_5',
        'is_degraded': bool(is_degraded),
        'prediction': 'degraded' if is_degraded else 'qualified',
        'p_qualified': round(p_qualified, 6),
        'p_degraded': round(p_degraded, 6),
        'confidence': round(confidence, 6),
        'confidence_level': level,
        'threshold': threshold,
        'key_features': {k: feats[k] for k in key_names},
        'note': 'p_qualified is an isotonic-calibrated probability that this run_code yields at least 5 actual DSH tool calls (n>=5); model qualification rate = 1 - p_degraded. It is not proof of model identity or IQ. Static tools.* counts miss loop/map/helper-amplified calls: when actual DSH tool-call count n is available, use n directly and treat this style score only as an estimate.'
    }
    if include_all_features:
        out['all_features'] = feats
    return out
