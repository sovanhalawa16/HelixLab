from __future__ import annotations

import sqlite3
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone, timedelta

from config import (
    DB_PATH, TIMEZONE_OFFSET_HOURS, TIMEZONE_LABEL,
    METRICS_PATH, CONFIG_PATH, CV_RESULTS_PATH, PIPELINE_PATH,
)

JAKARTA_TZ = timezone(timedelta(hours=TIMEZONE_OFFSET_HOURS))


def now_wib():
    return datetime.now(JAKARTA_TZ)


def format_wib(dt=None):
    if dt is None:
        dt = now_wib()
    return dt.strftime("%Y-%m-%d %H:%M:%S") + " " + TIMEZONE_LABEL


def _conn():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                sequence TEXT NOT NULL,
                window TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities TEXT NOT NULL
            )
        """)
        # migration-safe: add experiment_id if not exists
        try:
            con.execute("ALTER TABLE predictions ADD COLUMN experiment_id INTEGER")
        except sqlite3.OperationalError:
            pass
        con.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                params TEXT NOT NULL,
                metrics TEXT NOT NULL,
                cv TEXT,
                training_time REAL,
                model_path TEXT NOT NULL,
                is_active INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS research_splits (
                split_key TEXT PRIMARY KEY,
                dataset_fingerprint TEXT NOT NULL,
                random_state INTEGER NOT NULL,
                test_size REAL NOT NULL,
                split_data TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS research_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                split_key TEXT NOT NULL,
                status TEXT NOT NULL,
                best_experiment_id INTEGER,
                results TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


# ===========================================================================
# Predictions
# ===========================================================================
def save_prediction(sequence, window, prediction, confidence, probabilities,
                    experiment_id=None):
    with _conn() as con:
        con.execute(
            "INSERT INTO predictions "
            "(timestamp, sequence, window, prediction, confidence, probabilities, experiment_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (format_wib(), sequence, window, prediction, confidence,
             json.dumps(probabilities), experiment_id)
        )


def get_predictions(limit=100):
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_predictions():
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM predictions ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_stats():
    with _conn() as con:
        total = con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        by_class = con.execute(
            "SELECT prediction, COUNT(*) FROM predictions GROUP BY prediction"
        ).fetchall()
    return {"total": total, "by_class": dict(by_class)}


def delete_all_predictions():
    with _conn() as con:
        cur = con.execute("DELETE FROM predictions")
        con.execute("DELETE FROM sqlite_sequence WHERE name='predictions'")
        return cur.rowcount


def delete_prediction(pred_id):
    with _conn() as con:
        cur = con.execute("DELETE FROM predictions WHERE id = ?", (int(pred_id),))
        return cur.rowcount


def reset_db():
    with _conn() as con:
        con.execute("DROP TABLE IF EXISTS predictions")
    init_db()


# ===========================================================================
# Experiments
# ===========================================================================
def _parse_exp_row(d):
    for k in ("params", "metrics", "cv"):
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except Exception:
                d[k] = {} if k != "cv" else None
        elif k == "cv":
            d[k] = None
    return d


def create_experiment(name, params, metrics, cv, training_time, model_path=""):
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO experiments "
            "(name, params, metrics, cv, training_time, model_path, is_active, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
            (name, json.dumps(params), json.dumps(metrics),
             json.dumps(cv) if cv else None,
             training_time, model_path, format_wib())
        )
        return cur.lastrowid


def update_experiment_model_path(exp_id, model_path):
    with _conn() as con:
        con.execute("UPDATE experiments SET model_path=? WHERE id=?",
                    (model_path, int(exp_id)))


def update_experiment_name(exp_id, name):
    with _conn() as con:
        con.execute("UPDATE experiments SET name=? WHERE id=?",
                    (name, int(exp_id)))


def get_experiments():
    with _conn() as con:
        rows = con.execute("SELECT * FROM experiments ORDER BY id DESC").fetchall()
    return [_parse_exp_row(dict(r)) for r in rows]


def get_experiment(exp_id):
    with _conn() as con:
        row = con.execute("SELECT * FROM experiments WHERE id=?",
                          (int(exp_id),)).fetchone()
    return _parse_exp_row(dict(row)) if row else None


def get_active_experiment():
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM experiments WHERE is_active=1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return _parse_exp_row(dict(row)) if row else None


def count_experiments():
    with _conn() as con:
        return con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]


def get_research_split(split_key):
    with _conn() as con:
        row = con.execute(
            "SELECT split_data FROM research_splits WHERE split_key=?",
            (split_key,),
        ).fetchone()
    return json.loads(row["split_data"]) if row else None


def save_research_split(split_key, dataset_fingerprint, random_state,
                        test_size, split_data):
    with _conn() as con:
        con.execute(
            "INSERT OR IGNORE INTO research_splits "
            "(split_key, dataset_fingerprint, random_state, test_size, split_data, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (split_key, dataset_fingerprint, int(random_state), float(test_size),
             json.dumps(split_data), format_wib()),
        )
        row = con.execute(
            "SELECT split_data FROM research_splits WHERE split_key=?",
            (split_key,),
        ).fetchone()
    return json.loads(row["split_data"])


def create_research_run(split_key, status, results, best_experiment_id=None):
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO research_runs "
            "(split_key, status, best_experiment_id, results, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (split_key, status, best_experiment_id, json.dumps(results), format_wib()),
        )
        return cur.lastrowid


def get_research_runs(limit=50):
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM research_runs ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        item["results"] = json.loads(item["results"])
        results.append(item)
    return results


def get_latest_research_run():
    runs = get_research_runs(limit=1)
    return runs[0] if runs else None


def set_active_experiment(exp_id):
    """Set satu experiment jadi aktif. Copy artifact ke path legacy agar
    /evaluation & /report tetap jalan tanpa perubahan."""
    with _conn() as con:
        con.execute("UPDATE experiments SET is_active=0")
        con.execute("UPDATE experiments SET is_active=1 WHERE id=?", (int(exp_id),))

    exp = get_experiment(exp_id)
    if not exp:
        return
    model_path = exp.get("model_path")
    if not model_path or not Path(model_path).exists():
        return

    src_dir = Path(model_path).parent
    for fname, dst in [
        ("metrics.json", METRICS_PATH),
        ("config.json", CONFIG_PATH),
        ("cv_results.json", CV_RESULTS_PATH),
    ]:
        src = src_dir / fname
        if src.exists():
            try:
                shutil.copy(str(src), str(dst))
            except Exception:
                pass
    try:
        shutil.copy(model_path, str(PIPELINE_PATH))
    except Exception:
        pass


def delete_experiment(exp_id):
    exp = get_experiment(exp_id)
    if not exp:
        return 0
    model_path = exp.get("model_path")
    if model_path:
        p = Path(model_path)
        if p.exists():
            run_dir = p.parent
            try:
                shutil.rmtree(str(run_dir))
            except Exception:
                try:
                    p.unlink()
                except Exception:
                    pass
    was_active = exp.get("is_active") == 1
    with _conn() as con:
        cur = con.execute("DELETE FROM experiments WHERE id=?", (int(exp_id),))
    if was_active:
        with _conn() as con:
            row = con.execute(
                "SELECT id FROM experiments ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row:
            set_active_experiment(row["id"])
    return cur.rowcount