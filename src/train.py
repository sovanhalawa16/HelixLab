"""Reproducible Random Forest experiments for the splice-junction dataset."""
from __future__ import annotations

import hashlib
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import (
    DATASET_PATH,
    DEFAULT_RF_PARAMS,
    CLASS_LABELS,
    RUNS_DIR,
    SEQ_LENGTH,
)
from src import database
from src.data_loader import AMBIGUOUS_NUCLEOTIDES, parse_dataset, summarize_dataset
from src.evaluation import evaluate_model
from src.preprocessing import (
    DNASequenceToPositions,
    NUCLEOTIDE_CATEGORIES,
    encoding_summary,
)

RESEARCH_CONFIGURATIONS = [
    {"name": "RF Baseline", "n_estimators": 100, "max_depth": None,
     "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt",
     "class_weight": None},
    {"name": "RF Trees 200", "n_estimators": 200, "max_depth": None,
     "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt",
     "class_weight": None},
    {"name": "RF Trees 300", "n_estimators": 300, "max_depth": None,
     "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt",
     "class_weight": None},
    {"name": "RF Depth 20", "n_estimators": 200, "max_depth": 20,
     "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt",
     "class_weight": None},
    {"name": "RF Split 5", "n_estimators": 200, "max_depth": None,
     "min_samples_split": 5, "min_samples_leaf": 1, "max_features": "sqrt",
     "class_weight": None},
    {"name": "RF Leaf 2", "n_estimators": 200, "max_depth": None,
     "min_samples_split": 2, "min_samples_leaf": 2, "max_features": "sqrt",
     "class_weight": None},
    {"name": "RF Balanced", "n_estimators": 200, "max_depth": None,
     "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt",
     "class_weight": "balanced"},
]


def _dataset_fingerprint(path=DATASET_PATH):
    digest = hashlib.sha256()
    with open(path, "rb") as dataset_file:
        for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_key_for(fingerprint, random_state=42, test_size=0.2):
    split_parameters = json.dumps(
        [fingerprint, int(random_state), float(test_size)],
        separators=(",", ":"),
    )
    return hashlib.sha256(split_parameters.encode("utf-8")).hexdigest()


def _make_split_data(df, random_state=42, test_size=0.2):
    if not 0 < float(test_size) < 1:
        raise ValueError("Rasio test_size harus di antara 0 dan 1.")
    if df.empty:
        raise ValueError("Dataset kosong.")
    if df["sequence"].str.len().ne(SEQ_LENGTH).any():
        raise ValueError("Semua sekuens harus memiliki panjang %d nt." % SEQ_LENGTH)
    if df["class"].nunique() < 2:
        raise ValueError("Stratified split memerlukan setidaknya dua kelas.")
    if set(df["class"].unique()) - set(CLASS_LABELS):
        raise ValueError("Dataset berisi label kelas di luar EI, IE, N.")
    if df["class"].value_counts().min() < 5:
        raise ValueError("Setiap kelas memerlukan minimal lima sampel untuk 5-fold CV.")

    indices = np.arange(len(df))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=df["class"].values,
    )
    train_indices = train_indices.astype(int)
    test_indices = test_indices.astype(int)
    if set(train_indices).intersection(test_indices):
        raise RuntimeError("Train-test split mengandung indeks yang tumpang tindih.")

    train_rows = df.iloc[train_indices]
    test_rows = df.iloc[test_indices]
    return {
        "train_indices": train_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "train_ids": train_rows["id"].astype(str).tolist(),
        "test_ids": test_rows["id"].astype(str).tolist(),
        "train_labels": train_rows["class"].astype(str).tolist(),
        "test_labels": test_rows["class"].astype(str).tolist(),
        "train_class_distribution": {
            str(label): int(count)
            for label, count in train_rows["class"].value_counts().sort_index().items()
        },
        "test_class_distribution": {
            str(label): int(count)
            for label, count in test_rows["class"].value_counts().sort_index().items()
        },
        "n_train": int(len(train_indices)),
        "n_test": int(len(test_indices)),
        "n_total": int(len(df)),
        "test_size": float(test_size),
        "train_size": float(1 - float(test_size)),
        "random_state": int(random_state),
        "strategy": "Stratified train_test_split",
    }


def get_or_create_research_split(df=None, random_state=42, test_size=0.2):
    """Return one immutable, persisted stratified split for this dataset/config."""
    df = parse_dataset() if df is None else df
    fingerprint = _dataset_fingerprint()
    split_key = split_key_for(fingerprint, random_state, test_size)
    stored = database.get_research_split(split_key)
    if stored:
        return split_key, stored

    split_data = _make_split_data(df, random_state, test_size)
    split_data["dataset_fingerprint"] = fingerprint
    split_data["split_key"] = split_key
    return split_key, database.save_research_split(
        split_key, fingerprint, random_state, test_size, split_data
    )


def dataset_split_indices(df, random_state=42, test_size=0.2):
    """Return deterministic stratified split indices (compatibility helper)."""
    split = _make_split_data(df, random_state, test_size)
    return (
        np.asarray(split["train_indices"], dtype=int),
        np.asarray(split["test_indices"], dtype=int),
    )


def _make_pipeline(rf_params):
    categories = [list(NUCLEOTIDE_CATEGORIES) for _ in range(SEQ_LENGTH)]
    return Pipeline([
        ("positions", DNASequenceToPositions(seq_length=SEQ_LENGTH)),
        ("onehot", OneHotEncoder(
            categories=categories,
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.int8,
        )),
        ("rf", RandomForestClassifier(**rf_params)),
    ])


def _cross_validate_configuration(X_train, y_train, configuration, random_state):
    params = {
        **DEFAULT_RF_PARAMS,
        **configuration,
        "random_state": int(random_state),
        "n_jobs": -1,
    }
    params.pop("name", None)
    pipeline = _make_pipeline(params)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(random_state))
    started = time.perf_counter()
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=folds,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        return_train_score=False,
        n_jobs=1,
        error_score="raise",
    )
    runtime = time.perf_counter() - started
    f1_by_fold = [float(score) for score in scores["test_f1_macro"]]
    accuracy_by_fold = [float(score) for score in scores["test_accuracy"]]
    return {
        "name": configuration["name"],
        "params": params,
        "f1_macro_by_fold": f1_by_fold,
        "accuracy_by_fold": accuracy_by_fold,
        "f1_macro_mean": float(np.mean(f1_by_fold)),
        "f1_macro_std": float(np.std(f1_by_fold)),
        "accuracy_mean": float(np.mean(accuracy_by_fold)),
        "accuracy_std": float(np.std(accuracy_by_fold)),
        "fit_time_by_fold": [float(value) for value in scores["fit_time"]],
        "score_time_by_fold": [float(value) for value in scores["score_time"]],
        "cv_runtime_s": round(runtime, 4),
        "n_splits": 5,
    }


def _prediction_rows(df, test_indices, y_pred, probabilities, classes):
    rows = []
    for offset, index in enumerate(test_indices):
        sample = df.iloc[int(index)]
        probability_map = {
            str(label): float(probabilities[offset][class_index])
            for class_index, label in enumerate(classes)
        }
        rows.append({
            "index": int(index),
            "id": str(sample["id"]),
            "actual": str(sample["class"]),
            "predicted": str(y_pred[offset]),
            "correct": bool(str(sample["class"]) == str(y_pred[offset])),
            "confidence": max(probability_map.values()),
            "probabilities": probability_map,
        })
    return rows


def _create_unique_run_dir(experiment_id):
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_number = int(experiment_id)
    while True:
        run_dir = RUNS_DIR / ("run_%03d" % run_number)
        try:
            run_dir.mkdir()
        except FileExistsError:
            run_number += 1
        else:
            return run_dir


def _ambiguity_analysis(df, test_indices, prediction_rows):
    ambiguous_indices = [
        int(index) for index in test_indices
        if any(symbol in AMBIGUOUS_NUCLEOTIDES for symbol in str(df.iloc[int(index)]["sequence"]))
    ]
    predictions_by_index = {row["index"]: row for row in prediction_rows}
    samples = []
    symbol_counts = {symbol: 0 for symbol in sorted(AMBIGUOUS_NUCLEOTIDES)}
    for index in ambiguous_indices:
        sample = df.iloc[index]
        positions = [
            {"position": position + 1, "symbol": symbol}
            for position, symbol in enumerate(str(sample["sequence"]))
            if symbol in AMBIGUOUS_NUCLEOTIDES
        ]
        for item in positions:
            symbol_counts[item["symbol"]] += 1
        prediction = predictions_by_index[index]
        samples.append({
            "index": index,
            "id": str(sample["id"]),
            "actual": str(sample["class"]),
            "predicted": prediction["predicted"],
            "correct": prediction["correct"],
            "positions": positions,
            "sequence": str(sample["sequence"]),
            "probabilities": prediction["probabilities"],
        })

    actual = [sample["actual"] for sample in samples]
    predicted = [sample["predicted"] for sample in samples]
    result = {
        "n_ambiguous_test_samples": len(samples),
        "n_correct": sum(sample["correct"] for sample in samples),
        "n_incorrect": sum(not sample["correct"] for sample in samples),
        "symbol_counts": symbol_counts,
        "samples": samples,
        "analysis_type": "test-set evaluation",
        "generalization_warning": len(samples) < 30,
        "minimum_samples_for_subgroup_report": 30,
    }
    if samples:
        result["accuracy"] = float(result["n_correct"] / len(samples))
        result["metrics"] = evaluate_model(actual, predicted)
        if len(samples) >= result["minimum_samples_for_subgroup_report"]:
            result["classification_report"] = result["metrics"]["classification_report"]
        else:
            result["exploratory_note"] = (
                "Jumlah sampel ambigu pada test set kurang dari 30; "
                "hasil subset hanya bersifat eksploratif."
            )
    else:
        result["accuracy"] = None
        result["exploratory_note"] = "Tidak ada sampel ambigu pada test set."
    return result


def _evaluate_final_model(df, split):
    train_indices = np.asarray(split["train_indices"], dtype=int)
    test_indices = np.asarray(split["test_indices"], dtype=int)
    X = df["sequence"].to_numpy()
    y = df["class"].to_numpy()
    X_train, y_train = X[train_indices], y[train_indices]
    X_test, y_test = X[test_indices], y[test_indices]

    cv_results = [
        _cross_validate_configuration(
            X_train, y_train, configuration, split["random_state"]
        )
        for configuration in RESEARCH_CONFIGURATIONS
    ]
    best = max(
        cv_results,
        key=lambda item: (item["f1_macro_mean"], -item["f1_macro_std"]),
    )
    final_pipeline = _make_pipeline(best["params"])
    final_fit_started = time.perf_counter()
    final_pipeline.fit(X_train, y_train)
    final_fit_runtime = time.perf_counter() - final_fit_started

    evaluation_started = time.perf_counter()
    probabilities = final_pipeline.predict_proba(X_test)
    y_pred = final_pipeline.classes_[np.argmax(probabilities, axis=1)]
    metrics = evaluate_model(y_test, y_pred)
    evaluation_runtime = time.perf_counter() - evaluation_started
    prediction_rows = _prediction_rows(
        df, test_indices, y_pred, probabilities, final_pipeline.classes_
    )
    metrics.update({
        "evaluation_runtime_s": round(evaluation_runtime, 4),
        "n_test": len(test_indices),
        "precision_weighted": float(metrics["precision_weighted"]),
        "recall_weighted": float(metrics["recall_weighted"]),
        "f1_weighted": float(metrics["f1_weighted"]),
    })
    return {
        "pipeline": final_pipeline,
        "candidate_results": cv_results,
        "best_configuration": best,
        "metrics": metrics,
        "test_predictions": prediction_rows,
        "ambiguous_analysis": _ambiguity_analysis(df, test_indices, prediction_rows),
        "training_indices": train_indices,
        "testing_indices": test_indices,
        "final_fit_runtime_s": round(final_fit_runtime, 4),
        "evaluation_runtime_s": round(evaluation_runtime, 4),
    }


def run_research_experiments(random_state=42, test_size=0.2):
    """Run the seven-config CV benchmark, select by CV macro F1, and test once."""
    started = time.perf_counter()
    df = parse_dataset()
    summary = summarize_dataset(df)
    if summary["n_missing_values"] or summary["n_invalid_length"]:
        raise ValueError("Dataset memiliki nilai kosong atau panjang sekuens tidak valid.")
    if summary["n_unsupported_symbols"]:
        raise ValueError("Dataset mengandung simbol nukleotida yang tidak didukung.")

    _, split = get_or_create_research_split(df, random_state, test_size)
    selection = _evaluate_final_model(df, split)
    config = selection["best_configuration"]
    metrics = selection["metrics"]
    metrics["split"] = {
        key: split[key] for key in (
            "split_key", "dataset_fingerprint", "n_train", "n_test",
            "n_total", "test_size", "train_size", "random_state",
            "strategy", "train_class_distribution", "test_class_distribution",
        )
    }
    metrics["cv"] = {
        key: config[key] for key in (
            "f1_macro_mean", "f1_macro_std", "accuracy_mean",
            "accuracy_std", "f1_macro_by_fold", "accuracy_by_fold",
            "cv_runtime_s", "n_splits",
        )
    }
    result = {
        "dataset": {
            "name": "Molecular Biology (Splice-junction Gene Sequences)",
            "filename": DATASET_PATH.name,
            "source_url": (
                "https://archive.ics.uci.edu/dataset/69/"
                "molecular+biology+splice+junction+gene+sequences"
            ),
            "fingerprint": split["dataset_fingerprint"],
            "summary": summary,
        },
        "software_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "model_version": "research-rf-v1",
        },
        "preprocessing": {
            **encoding_summary(),
            "pipeline": ["DNASequenceToPositions", "OneHotEncoder", "RandomForestClassifier"],
            "one_hot_handle_unknown": "ignore",
        },
        "split": split,
        "candidate_results": selection["candidate_results"],
        "best_configuration": config,
        "evaluation": metrics,
        "test_predictions": selection["test_predictions"],
        "ambiguous_analysis": selection["ambiguous_analysis"],
        "runtime": {
            "total_s": round(time.perf_counter() - started, 4),
            "final_fit_s": selection["final_fit_runtime_s"],
            "final_evaluation_s": selection["evaluation_runtime_s"],
        },
    }
    return result, selection["pipeline"]


def persist_research_result(result, pipeline, name=None):
    """Persist final best model and append a non-destructive history record."""
    best = result["best_configuration"]
    metrics = result["evaluation"]
    params = best["params"]
    if name:
        experiment_name = name
    else:
        experiment_name = "%s · macro-F1 %.4f" % (
            best["name"], best["f1_macro_mean"]
        )

    experiment_id = database.create_experiment(
        name=experiment_name,
        params=params,
        metrics=metrics,
        cv=best,
        training_time=result["runtime"]["total_s"],
        model_path="",
    )
    run_dir = _create_unique_run_dir(experiment_id)
    model_path = run_dir / "pipeline.pkl"
    joblib.dump(pipeline, str(model_path))

    config = {
        "rf_params": params,
        "best_configuration": best["name"],
        "selection_metric": "5-fold cross-validation macro F1",
        "dataset": result["dataset"],
        "split": {
            key: value for key, value in result["split"].items()
            if key not in ("train_indices", "test_indices", "train_ids", "test_ids",
                           "train_labels", "test_labels")
        },
        "preprocessing": result["preprocessing"],
        "training_time_s": result["runtime"]["total_s"],
        "model_version": "research-rf-v1",
    }
    with open(run_dir / "config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    with open(run_dir / "research_results.json", "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    database.update_experiment_model_path(experiment_id, str(model_path))
    database.set_active_experiment(experiment_id)
    research_run_id = database.create_research_run(
        result["split"]["split_key"],
        "completed",
        result,
        best_experiment_id=experiment_id,
    )
    return {
        "research_run_id": research_run_id,
        "experiment_id": experiment_id,
        "name": experiment_name,
        "best_configuration": best["name"],
        "metrics": metrics,
    }


def train(rf_params=None, name=None):
    """Compatibility entry point; all training goes through the seven-model protocol."""
    if rf_params:
        raise ValueError(
            "Training konfigurasi tunggal dinonaktifkan; gunakan benchmark tujuh konfigurasi."
        )
    result, pipeline = run_research_experiments()
    persisted = persist_research_result(result, pipeline, name=name)
    return {
        **persisted,
        "metrics": result["evaluation"],
        "cv": result["best_configuration"],
        "best_configuration": result["best_configuration"],
        "candidate_results": result["candidate_results"],
        "split": {
            key: result["split"][key]
            for key in ("n_train", "n_test", "n_total", "random_state", "test_size")
        },
        "config": {
            "rf_params": result["best_configuration"]["params"],
            "training_time_s": result["runtime"]["total_s"],
        },
    }
