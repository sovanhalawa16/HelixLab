from __future__ import annotations

import joblib
from config import PIPELINE_PATH
from src import database

_pipelines = {}   # cache: {experiment_id: pipeline}


def get_pipeline(experiment_id=None):
    """Load pipeline dari disk atau cache.
    - experiment_id=None: pakai experiment yang aktif, fallback legacy PIPELINE_PATH
    - experiment_id=int: pakai experiment tersebut
    """
    if experiment_id is None:
        exp = database.get_active_experiment()
        if exp is None:
            # Fallback legacy path
            if not PIPELINE_PATH.exists():
                raise FileNotFoundError(
                    "Model belum dilatih. Lakukan training di /training."
                )
            if "_legacy" not in _pipelines:
                _pipelines["_legacy"] = joblib.load(str(PIPELINE_PATH))
            return _pipelines["_legacy"]
        experiment_id = exp["id"]

    if experiment_id not in _pipelines:
        exp = database.get_experiment(experiment_id)
        if not exp:
            raise ValueError("Experiment #%s tidak ditemukan." % experiment_id)
        model_path = exp.get("model_path")
        if not model_path:
            raise ValueError("Experiment #%s tidak punya model file." % experiment_id)
        _pipelines[experiment_id] = joblib.load(model_path)

    return _pipelines[experiment_id]


def reset_pipeline(experiment_id=None):
    """Bersihkan cache. experiment_id=None -> hapus semua."""
    global _pipelines
    if experiment_id is None:
        _pipelines = {}
    else:
        _pipelines.pop(experiment_id, None)


def validate_sequence(seq):
    if not seq:
        return False, "Sekuens kosong."
    seq = seq.strip().upper()
    if any(c not in "ACGTN" and not c.isalpha() for c in seq):
        return False, "Sekuens hanya boleh berisi huruf nukleotida (A,C,G,T,N,dll)."
    if len(seq) != 60:
        return False, "Sekuens harus tepat 60 nukleotida (saat ini %d)." % len(seq)
    return True, ""


def predict(seq, experiment_id=None):
    pipeline = get_pipeline(experiment_id)
    seq = seq.strip().upper()
    if len(seq) > 60:
        start = (len(seq) - 60) // 2
        window = seq[start:start + 60]
    else:
        window = seq
    proba = pipeline.predict_proba([window])[0]
    classes = list(pipeline.classes_)
    proba_map = {c: float(p) for c, p in zip(classes, proba)}
    pred = max(proba_map, key=proba_map.get)
    return {
        "prediction":    pred,
        "probabilities": proba_map,
        "window":        window,
        "confidence":    proba_map[pred],
    }