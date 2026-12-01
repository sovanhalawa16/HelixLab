import io
import csv
import html
import json
import shutil
from datetime import datetime, timezone, timedelta
from flask import Flask, render_template, request, jsonify, Response, redirect

from config import (
    METRICS_PATH, CONFIG_PATH, CV_RESULTS_PATH, DATASET_PATH,
    PIPELINE_PATH, DATASET_META_PATH, RUNS_DIR,
    DEFAULT_RF_PARAMS, RF_PARAM_HELP, CLASS_LABELS,
    TIMEZONE_LABEL, TIMEZONE_OFFSET_HOURS,
)
from src.data_loader import parse_dataset, summarize_dataset
from src.evaluation import load_metrics
from src.prediction import predict, validate_sequence
from src.preprocessing import encoding_summary
from src import database
from src.train import (
    get_or_create_research_split,
    run_research_experiments,
    persist_research_result,
)
from src import prediction as prediction_module

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
database.init_db()


def _load_json(path, default=None):
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def _dataset_df():
    if not DATASET_PATH.exists():
        return None
    return parse_dataset()


def _stamp():
    tz = timezone(timedelta(hours=TIMEZONE_OFFSET_HOURS))
    return datetime.now(tz).strftime("%Y%m%d_%H%M%S")


def _params_short(p):
    depth = p.get("max_depth", "None")
    if depth is None:
        depth = "None"
    cw = p.get("class_weight", "None")
    if cw is None:
        cw = "None"
    return "n_est=%s, depth=%s, mf=%s, cw=%s" % (
        p.get("n_estimators", "?"), depth,
        p.get("max_features", "?"), cw,
    )


def _migrate_legacy_model():
    """Jika models/pipeline.pkl ada tapi tabel experiments kosong,
    otomatis daftarkan sebagai run_001."""
    try:
        if not PIPELINE_PATH.exists():
            return
        if database.count_experiments() > 0:
            return
        metrics = _load_json(METRICS_PATH)
        config = _load_json(CONFIG_PATH)
        cv = _load_json(CV_RESULTS_PATH) or {}
        if not metrics or not config:
            return
        params = config.get("rf_params", DEFAULT_RF_PARAMS)
        training_time = float(config.get("training_time_s", 0))

        exp_id = database.create_experiment(
            name="Baseline (migrated)",
            params=params, metrics=metrics, cv=cv,
            training_time=training_time, model_path=""
        )
        run_dir = RUNS_DIR / ("run_%03d" % exp_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        new_model = run_dir / "pipeline.pkl"
        shutil.copy(str(PIPELINE_PATH), str(new_model))
        for fname, src in [
            ("metrics.json", METRICS_PATH),
            ("config.json", CONFIG_PATH),
            ("cv_results.json", CV_RESULTS_PATH),
        ]:
            if src.exists():
                shutil.copy(str(src), str(run_dir / fname))
        database.update_experiment_model_path(exp_id, str(new_model))
        database.set_active_experiment(exp_id)
        print("[MIGRATE] Legacy model -> run_%03d" % exp_id)
    except Exception as e:
        print("[MIGRATE] Skip migration: %s" % e)


_migrate_legacy_model()


@app.context_processor
def inject_globals():
    return {
        "class_labels": CLASS_LABELS,
        "app_name": "Splice Junction Classifier",
        "timezone_label": TIMEZONE_LABEL,
    }


# ============================================================
# Pages
# ============================================================
@app.route("/")
def dashboard():
    df = _dataset_df()
    stats = summarize_dataset(df) if df is not None else None
    active_experiment = database.get_active_experiment()
    latest_research_run = database.get_latest_research_run()
    metrics = (
        active_experiment.get("metrics")
        if active_experiment else load_metrics()
    )
    evaluation_metrics = (
        latest_research_run["results"]["evaluation"]
        if latest_research_run else None
    )
    confusion_heatmap = []
    if evaluation_metrics:
        matrix = evaluation_metrics.get("confusion_matrix", [])
        maximum = max((max(row) for row in matrix), default=0)
        for row in matrix:
            confusion_heatmap.append([
                {
                    "value": value,
                    "background": (
                        "rgba(36, 166, 145, %.3f)" % (0.12 + 0.78 * value / maximum)
                        if maximum else "rgba(36, 166, 145, 0.12)"
                    ),
                }
                for value in row
            ])
    db_stats = database.get_stats()
    experiments = database.get_experiments()
    for experiment in experiments:
        experiment["params_short"] = _params_short(experiment.get("params", {}))
    dataset_rows = []
    ambiguous_rows = []
    split_summary = None
    split_error = None
    if df is not None:
        try:
            _, split = get_or_create_research_split(df)
        except ValueError as error:
            split = None
            split_error = str(error)
        if (
            split
            and
            latest_research_run
            and latest_research_run["results"]["dataset"]["fingerprint"]
            == split["dataset_fingerprint"]
        ):
            split = latest_research_run["results"]["split"]
        train_indices = split["train_indices"] if split else []
        test_indices = split["test_indices"] if split else []

        train_index_set = set(train_indices)
        test_index_set = set(test_indices)
        if stats:
            for index, (_, row) in enumerate(df.iterrows()):
                positions = [
                    {"position": position + 1, "symbol": symbol}
                    for position, symbol in enumerate(str(row["sequence"]))
                    if symbol in "DNRS"
                ]
                if positions:
                    ambiguous_rows.append({
                        "index": index,
                        "id": str(row["id"]),
                        "class": str(row["class"]),
                        "sequence": str(row["sequence"]),
                        "positions": positions,
                        "split": (
                            "train" if index in train_index_set
                            else "test" if index in test_index_set
                            else "unassigned"
                        ),
                    })
        dataset_rows = [
            {
                "id": str(row["id"]),
                "class": str(row["class"]),
                "sequence": str(row["sequence"]),
                "ambiguous": any(
                    symbol in "DNRS" for symbol in str(row["sequence"])
                ),
                "split": (
                    "train" if index in train_index_set
                    else "test" if index in test_index_set
                    else "unassigned"
                ),
            }
            for index, (_, row) in enumerate(df.iterrows())
        ]
        if len(train_indices) and len(test_indices):
            split_summary = split
    return render_template(
        "landing.html",
        stats=stats,
        metrics=metrics,
        evaluation_metrics=evaluation_metrics,
        confusion_heatmap=confusion_heatmap,
        split_summary=split_summary,
        db_stats=db_stats,
        dataset_rows=dataset_rows,
        ambiguous_rows=ambiguous_rows,
        meta=_load_json(DATASET_META_PATH),
        encoding=encoding_summary(),
        config=_load_json(CONFIG_PATH),
        has_dataset=DATASET_PATH.exists(),
        split_error=split_error,
        params=DEFAULT_RF_PARAMS,
        param_help=RF_PARAM_HELP,
        suggested_name="Percobaan #%d" % (database.count_experiments() + 1),
        experiments=experiments,
        active_experiment=active_experiment,
        research_runs=database.get_research_runs(),
        latest_research_run=latest_research_run,
        rows=database.get_predictions(200),
    )


def _landing_redirect(section):
    return redirect("/#%s" % section)


@app.route("/upload")
def upload_view():
    return _landing_redirect("upload")


@app.route("/dataset")
def dataset_view():
    return _landing_redirect("dataset")


@app.route("/preprocessing")
def preprocessing_view():
    return _landing_redirect("preprocessing")


@app.route("/training")
def training_view():
    return _landing_redirect("training")


@app.route("/experiments")
def experiments_view():
    return _landing_redirect("experiments")


@app.route("/evaluation")
def evaluation_view():
    return _landing_redirect("evaluation")


@app.route("/prediction")
def prediction_view():
    return _landing_redirect("prediction")


@app.route("/history")
def history_view():
    return _landing_redirect("history")


@app.route("/report")
def report_view():
    return _landing_redirect("report")


# ============================================================
# Upload dataset
# ============================================================
@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "Tidak ada file."}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"ok": False, "error": "Nama file kosong."}), 400

    ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
    if ext not in ("data", "csv", "txt"):
        return jsonify({"ok": False, "error": "Format harus .data, .csv, atau .txt"}), 400

    tmp_path = DATASET_PATH.with_name(DATASET_PATH.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    f.save(str(tmp_path))

    try:
        df = parse_dataset(tmp_path)
        if len(df) == 0:
            raise ValueError("File kosong setelah diparse.")
        summary = summarize_dataset(df)
        invalid_classes = set(df["class"].unique()) - set(CLASS_LABELS)
        if invalid_classes:
            raise ValueError(
                "Label kelas tidak dikenal: %s." % ", ".join(sorted(invalid_classes))
            )
        if summary["n_missing_values"]:
            raise ValueError("Dataset berisi nilai kosong.")
        if summary["n_invalid_length"]:
            raise ValueError(
                "Semua sekuens harus tepat 60 nukleotida; ditemukan %d baris tidak valid."
                % summary["n_invalid_length"]
            )
    except Exception as e:
        if tmp_path.exists():
            tmp_path.unlink()
        return jsonify({"ok": False, "error": str(e)}), 400

    if DATASET_PATH.exists():
        DATASET_PATH.unlink()
    tmp_path.rename(DATASET_PATH)

    for p in (PIPELINE_PATH, METRICS_PATH, CONFIG_PATH, CV_RESULTS_PATH):
        if p.exists():
            p.unlink()
    prediction_module.reset_pipeline()

    meta = {
        "original_filename": f.filename,
        "uploaded_at": database.format_wib(),
        "n_samples": summary["n_samples"],
    }
    with open(DATASET_META_PATH, "w") as fp:
        json.dump(meta, fp, indent=2)

    return jsonify({"ok": True, "summary": summary, "meta": meta})


# ============================================================
# Training
# ============================================================
@app.route("/api/train", methods=["POST"])
def api_train():
    return jsonify({
        "ok": False,
        "error": "Training satu konfigurasi dinonaktifkan agar evaluasi test tidak berulang. Gunakan /api/research/run.",
    }), 410


@app.route("/api/research/run", methods=["POST"])
def api_research_run():
    if not DATASET_PATH.exists():
        return jsonify({"ok": False, "error": "Dataset splice.data belum tersedia."}), 400
    try:
        data = request.get_json() or {}
        random_state = int(data.get("random_state", 42))
        test_size = float(data.get("test_size", 0.2))
        result, pipeline = run_research_experiments(
            random_state=random_state, test_size=test_size
        )
        persisted = persist_research_result(
            result, pipeline, name=(data.get("experiment_name") or "").strip() or None
        )
        prediction_module.reset_pipeline()
        return jsonify({
            "ok": True,
            **persisted,
            "candidate_results": result["candidate_results"],
            "split": {
                key: result["split"][key]
                for key in ("n_train", "n_test", "n_total", "random_state", "test_size")
            },
        })
    except (TypeError, ValueError) as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        app.logger.exception("Research benchmark failed")
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/research/split")
def api_research_split():
    if not DATASET_PATH.exists():
        return jsonify({"ok": False, "error": "Dataset splice.data belum tersedia."}), 404
    try:
        df = parse_dataset()
        _, split = get_or_create_research_split(df)
        latest = database.get_latest_research_run()
        if (
            latest
            and latest["results"]["dataset"]["fingerprint"]
            == split["dataset_fingerprint"]
        ):
            split = latest["results"]["split"]
        return jsonify({"ok": True, **split})
    except (TypeError, ValueError, FileNotFoundError) as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        app.logger.exception("Research split could not be loaded")
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/research/latest")
def api_research_latest():
    latest = database.get_latest_research_run()
    if not latest:
        return jsonify({"ok": False, "error": "Belum ada benchmark penelitian."}), 404
    return jsonify({"ok": True, **latest})


# ============================================================
# Predict
# ============================================================
@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json() or {}
        seq = data.get("sequence", "")
        exp_id = data.get("experiment_id")
        if exp_id not in (None, "", "null"):
            exp_id = int(exp_id)
        else:
            exp_id = None

        ok, msg = validate_sequence(seq)
        if not ok:
            return jsonify({"ok": False, "error": msg}), 400
        result = predict(seq, experiment_id=exp_id)
        database.save_prediction(
            sequence=seq.strip().upper(),
            window=result["window"],
            prediction=result["prediction"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            experiment_id=exp_id,
        )
        return jsonify({"ok": True, "experiment_id": exp_id, **result})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/history")
def api_history():
    return jsonify(database.get_predictions(200))


# ============================================================
# Experiments API
# ============================================================
@app.route("/api/experiments")
def api_experiments():
    return jsonify(database.get_experiments())


@app.route("/api/experiments/<int:exp_id>/activate", methods=["POST"])
def api_experiments_activate(exp_id):
    try:
        exp = database.get_experiment(exp_id)
        if not exp:
            return jsonify({"ok": False, "error": "Experiment tidak ditemukan."}), 404
        database.set_active_experiment(exp_id)
        prediction_module.reset_pipeline()
        return jsonify({"ok": True, "message": "Run #%d diaktifkan." % exp_id})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/experiments/<int:exp_id>/delete", methods=["POST"])
def api_experiments_delete(exp_id):
    try:
        deleted = database.delete_experiment(exp_id)
        if deleted == 0:
            return jsonify({"ok": False, "error": "Experiment tidak ditemukan."}), 404
        prediction_module.reset_pipeline()
        return jsonify({"ok": True, "deleted": deleted})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/experiments/<int:exp_id>/rename", methods=["POST"])
def api_experiments_rename(exp_id):
    try:
        data = request.get_json() or {}
        name = (data.get("name") or "").strip()
        if not name:
            return jsonify({"ok": False, "error": "Nama tidak boleh kosong."}), 400
        database.update_experiment_name(exp_id, name)
        return jsonify({"ok": True, "name": name})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# ============================================================
# Delete predictions
# ============================================================
@app.route("/api/history/delete-all", methods=["POST"])
def api_history_delete_all():
    try:
        deleted = database.delete_all_predictions()
        return jsonify({"ok": True, "deleted": int(deleted),
                        "message": "%d baris riwayat dihapus." % deleted})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/history/delete/<int:pred_id>", methods=["POST"])
def api_history_delete_one(pred_id):
    try:
        deleted = database.delete_prediction(pred_id)
        if deleted == 0:
            return jsonify({"ok": False, "error": "Baris tidak ditemukan."}), 404
        return jsonify({"ok": True, "deleted": int(deleted)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# ============================================================
# Downloads
# ============================================================
def _latest_research_result():
    run = database.get_latest_research_run()
    return run.get("results") if run else None


@app.route("/api/research/export/comparison.csv")
def download_research_comparison():
    result = _latest_research_result()
    if not result:
        return jsonify({"ok": False, "error": "Belum ada hasil benchmark."}), 404
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow([
        "configuration", "cv_accuracy_mean", "cv_macro_f1_mean",
        "cv_macro_f1_std", "cv_macro_f1_folds", "cv_runtime_s",
        "best_by_macro_f1",
    ])
    best_name = result["best_configuration"]["name"]
    for candidate in result["candidate_results"]:
        writer.writerow([
            candidate["name"], candidate["accuracy_mean"],
            candidate["f1_macro_mean"], candidate["f1_macro_std"],
            json.dumps(candidate["f1_macro_by_fold"]),
            candidate["cv_runtime_s"], candidate["name"] == best_name,
        ])
    return Response(
        output.getvalue(), mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=rf_cv_comparison.csv"},
    )


@app.route("/api/research/export/test-predictions.csv")
def download_research_test_predictions():
    result = _latest_research_result()
    if not result:
        return jsonify({"ok": False, "error": "Belum ada hasil benchmark."}), 404
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow([
        "index", "id", "actual", "predicted", "correct", "confidence",
        "prob_EI", "prob_IE", "prob_N",
    ])
    for row in result["test_predictions"]:
        probabilities = row["probabilities"]
        writer.writerow([
            row["index"], row["id"], row["actual"], row["predicted"],
            row["correct"], row["confidence"],
            probabilities.get("EI", 0), probabilities.get("IE", 0),
            probabilities.get("N", 0),
        ])
    return Response(
        output.getvalue(), mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=test_set_predictions.csv"},
    )


@app.route("/api/research/export/ambiguous.csv")
def download_research_ambiguous():
    result = _latest_research_result()
    if not result:
        return jsonify({"ok": False, "error": "Belum ada hasil benchmark."}), 404
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow([
        "index", "id", "actual", "predicted", "correct",
        "ambiguous_positions", "sequence",
    ])
    for row in result["ambiguous_analysis"]["samples"]:
        writer.writerow([
            row["index"], row["id"], row["actual"], row["predicted"],
            row["correct"], json.dumps(row["positions"]), row["sequence"],
        ])
    return Response(
        output.getvalue(), mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=test_ambiguous_samples.csv"},
    )


@app.route("/api/research/export/results.json")
def download_research_json():
    result = _latest_research_result()
    if not result:
        return jsonify({"ok": False, "error": "Belum ada hasil benchmark."}), 404
    return Response(
        json.dumps(result, indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": "attachment; filename=research_results.json"},
    )


@app.route("/api/history/download")
def download_history_csv():
    rows = database.get_all_predictions()
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow([
        "timestamp", "sequence", "window", "prediction",
        "confidence", "prob_ei", "prob_ie", "prob_n", "experiment_id"
    ])
    for r in rows:
        try:
            probs = json.loads(r.get("probabilities") or "{}")
        except Exception:
            probs = {}
        writer.writerow([
            r.get("timestamp", ""),
            r.get("sequence", ""),
            r.get("window", ""),
            r.get("prediction", ""),
            "%.4f" % float(r.get("confidence", 0)),
            "%.4f" % float(probs.get("EI", 0)),
            "%.4f" % float(probs.get("IE", 0)),
            "%.4f" % float(probs.get("N", 0)),
            r.get("experiment_id", ""),
        ])
    filename = "prediction_history_%s.csv" % _stamp()
    return Response(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=%s" % filename},
    )


@app.route("/api/dataset/download")
def download_dataset_csv():
    df = _dataset_df()
    if df is None:
        return jsonify({"ok": False, "error": "Dataset belum ada."}), 404
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow(["id", "class", "sequence", "length"])
    for _, row in df.iterrows():
        writer.writerow([row["id"], row["class"], row["sequence"], row["length"]])
    filename = "splice_dataset_%s.csv" % _stamp()
    return Response(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=%s" % filename},
    )


@app.route("/api/report/download")
def download_report_html():
    research_run = database.get_latest_research_run()
    if not research_run:
        return jsonify({"ok": False, "error": "Belum ada hasil benchmark penelitian."}), 404

    result = research_run["results"]
    metrics = result["evaluation"]
    stats = result["dataset"]["summary"]
    split = result["split"]
    candidates = result["candidate_results"]
    best = result["best_configuration"]
    ambiguity = result["ambiguous_analysis"]

    parts = []
    parts.append("""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Laporan Penelitian Splice Junction</title>
<style>
body{font-family:Georgia,serif;max-width:800px;margin:40px auto;padding:0 24px;color:#0f172a;line-height:1.6}
h1{font-size:22px;border-bottom:3px solid #4f46e5;padding-bottom:12px}
h2{font-size:16px;margin-top:28px;color:#4f46e5}
table{border-collapse:collapse;width:100%;margin:12px 0}
th,td{border:1px solid #cbd5e1;padding:6px 10px;text-align:left;font-size:13px}
th{background:#f1f5f9;font-weight:600}
pre{background:#f8fafc;padding:12px;border-radius:6px;font-size:12px;overflow-x:auto}
.meta{color:#64748b;font-size:12px}
</style></head><body>""")

    parts.append("<h1>Klasifikasi Tipe Situs Splice Junction pada Sekuens DNA Primata Menggunakan Random Forest</h1>")
    parts.append('<p class="meta">Dibuat: %s</p>' % database.format_wib())
    parts.append(
        '<p class="meta">Benchmark #%d · dataset fingerprint: <code>%s</code></p>'
        % (research_run["id"], html.escape(result["dataset"]["fingerprint"]))
    )
    parts.append("<h2>1. Dataset</h2>")
    parts.append(
        "<p>Total sampel: <b>%d</b> · Fitur: %d posisi · Panjang: %d nt · Kelas: %d</p>"
        % (
            stats["n_samples"], stats["n_attributes"],
            stats["sequence_length"], stats["n_classes"],
        )
    )
    parts.append("<p>Distribusi kelas: ")
    parts.append(", ".join(
        "%s: %d" % (html.escape(str(key)), value)
        for key, value in stats["class_distribution"].items()
    ))
    parts.append("</p>")

    parts.append("<h2>2. Preprocessing</h2>")
    parts.append(
        "<p>Pipeline: %s · OneHotEncoder(handle_unknown=%s).</p>"
        % (
            html.escape(" → ".join(result["preprocessing"]["pipeline"])),
            html.escape(result["preprocessing"]["one_hot_handle_unknown"]),
        )
    )

    parts.append("<h2>3. Train-test split</h2>")
    parts.append(
        "<p>%d train / %d test dari %d sampel · test_size=%.2f · "
        "random_state=%d · %s.</p>"
        % (
            split["n_train"], split["n_test"], split["n_total"],
            split["test_size"], split["random_state"],
            html.escape(split["strategy"]),
        )
    )

    parts.append("<h2>4. Cross-validation 5-fold pada data training</h2>")
    parts.append(
        "<table><tr><th>Konfigurasi</th><th>Accuracy CV</th>"
        "<th>Macro F1 CV</th><th>Std dev</th><th>F1 tiap fold</th>"
        "<th>Runtime (s)</th></tr>"
    )
    for candidate in candidates:
        parts.append(
            "<tr><td>%s</td><td>%.4f</td><td>%.4f</td><td>%.4f</td>"
            "<td>%s</td><td>%.2f</td></tr>"
            % (
                html.escape(candidate["name"]),
                candidate["accuracy_mean"],
                candidate["f1_macro_mean"],
                candidate["f1_macro_std"],
                html.escape(", ".join(
                    "%.4f" % score for score in candidate["f1_macro_by_fold"]
                )),
                candidate["cv_runtime_s"],
            )
        )
    parts.append("</table>")
    parts.append(
        "<p>Model terpilih berdasarkan Macro F1 CV: <b>%s</b></p>"
        % html.escape(best["name"])
    )
    parts.append("<h2>5. Parameter model terbaik</h2><table>")
    for key, value in best["params"].items():
        parts.append(
            "<tr><td><b>%s</b></td><td>%s</td></tr>"
            % (html.escape(str(key)), html.escape(str(value)))
        )
    parts.append("</table>")
    parts.append(
        "<p>Runtime total: <b>%.2f s</b></p>" % result["runtime"]["total_s"]
    )

    parts.append("<h2>6. Hasil evaluasi held-out test</h2>")
    parts.append("<table><tr><th>Metrik</th><th>Nilai</th></tr>")
    parts.append("<tr><td>Accuracy</td><td>%.4f</td></tr>" % metrics["accuracy"])
    parts.append("<tr><td>Precision (macro)</td><td>%.4f</td></tr>" % metrics["precision_macro"])
    parts.append("<tr><td>Recall (macro)</td><td>%.4f</td></tr>" % metrics["recall_macro"])
    parts.append("<tr><td>F1 (macro)</td><td>%.4f</td></tr>" % metrics["f1_macro"])
    parts.append("<tr><td>Precision (weighted)</td><td>%.4f</td></tr>" % metrics["precision_weighted"])
    parts.append("<tr><td>Recall (weighted)</td><td>%.4f</td></tr>" % metrics["recall_weighted"])
    parts.append("<tr><td>F1 (weighted)</td><td>%.4f</td></tr>" % metrics["f1_weighted"])
    parts.append("</table>")

    parts.append("<h2>7. Confusion matrix</h2>")
    parts.append("<table><tr><th>Aktual / Prediksi</th>")
    parts.extend("<th>%s</th>" % html.escape(str(label)) for label in metrics["labels"])
    parts.append("</tr>")
    for label, row in zip(metrics["labels"], metrics["confusion_matrix"]):
        parts.append(
            "<tr><th>%s</th>%s</tr>"
            % (
                html.escape(str(label)),
                "".join("<td>%d</td>" % value for value in row),
            )
        )
    parts.append("</table>")

    parts.append("<h2>8. Performa per Kelas</h2>")
    parts.append("<table><tr><th>Kelas</th><th>P</th><th>R</th><th>F1</th></tr>")
    for cls, m in metrics.get("per_class", {}).items():
        parts.append(
            "<tr><td>%s</td><td>%.4f</td><td>%.4f</td><td>%.4f</td></tr>"
            % (
                html.escape(str(cls)), m["precision"], m["recall"], m["f1"]
            )
        )
    parts.append("</table>")

    parts.append("<h2>9. Sampel ambigu pada test set</h2>")
    parts.append(
        "<p>%d sampel · benar %d · salah %d · akurasi %s.</p>"
        % (
            ambiguity["n_ambiguous_test_samples"],
            ambiguity["n_correct"],
            ambiguity["n_incorrect"],
            (
                "%.4f" % ambiguity["accuracy"]
                if ambiguity["accuracy"] is not None else "tidak tersedia"
            ),
        )
    )
    if ambiguity.get("exploratory_note"):
        parts.append(
            "<p>%s</p>" % html.escape(ambiguity["exploratory_note"])
        )

    parts.append("<h2>10. Classification Report</h2>")
    parts.append(
        "<pre>%s</pre>"
        % html.escape(metrics.get("classification_report", ""))
    )

    parts.append("</body></html>")

    filename = "laporan_splice_junction_%s.html" % _stamp()
    return Response(
        "".join(parts),
        mimetype="text/html; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=%s" % filename},
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)