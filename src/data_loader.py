from pathlib import Path
from typing import List
from collections import Counter
import pandas as pd
from config import DATASET_PATH, CLASS_LABELS, SEQ_LENGTH

CANONICAL_NUCLEOTIDES = set("ACGT")
AMBIGUOUS_NUCLEOTIDES = set("DNRS")
SUPPORTED_NUCLEOTIDES = CANONICAL_NUCLEOTIDES | AMBIGUOUS_NUCLEOTIDES

def load_raw_lines(path: Path = DATASET_PATH) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}. "
            "Unduh 'splice.data' dari UCI #69."
        )
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return [line.rstrip("\n") for line in f if line.strip()]

def parse_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    df = pd.read_csv(
        path, header=None, names=["class", "id", "sequence"],
        skipinitialspace=True, engine="python", dtype=str, keep_default_na=False,
    )
    df["class"]    = df["class"].astype(str).str.strip().str.upper()
    df["id"]       = df["id"].astype("string").str.strip()
    df["sequence"] = (df["sequence"].astype(str)
                       .str.replace(r"\s+", "", regex=True).str.upper())
    df["length"]   = df["sequence"].str.len().astype(int)
    return df

def summarize_dataset(df: pd.DataFrame) -> dict:
    counts = df["class"].value_counts()
    class_dist = {c: int(counts.get(c, 0)) for c in CLASS_LABELS}
    sequences = df["sequence"].fillna("").astype(str)
    nucleotide_counts = Counter("".join(sequences))
    ambiguous_rows = []
    ambiguous_symbol_counts = {symbol: 0 for symbol in sorted(AMBIGUOUS_NUCLEOTIDES)}
    for _, row in df.iterrows():
        positions = [
            {"position": index + 1, "symbol": symbol}
            for index, symbol in enumerate(str(row["sequence"]))
            if symbol in AMBIGUOUS_NUCLEOTIDES
        ]
        if positions:
            ambiguous_rows.append({
                "id": str(row["id"]),
                "class": str(row["class"]),
                "positions": positions,
                "sequence": str(row["sequence"]),
            })
            for item in positions:
                ambiguous_symbol_counts[item["symbol"]] += 1
    return {
        "n_samples":               int(len(df)),
        "n_attributes":            int(SEQ_LENGTH),
        "sequence_length":          int(SEQ_LENGTH),
        "n_classes":               int(df["class"].nunique()),
        "class_labels":            sorted(df["class"].unique().tolist()),
        "class_distribution":      class_dist,
        "nucleotide_distribution": dict(sorted(nucleotide_counts.items())),
        "unique_nucleotides":      sorted(nucleotide_counts),
        "ambiguous_symbols":       sorted(AMBIGUOUS_NUCLEOTIDES),
        "ambiguous_symbol_counts": ambiguous_symbol_counts,
        "n_ambiguous_samples":     len(ambiguous_rows),
        "ambiguous_samples":       ambiguous_rows,
        "n_missing_values":        int(
            df[["class", "id", "sequence"]].apply(
                lambda column: column.astype(str).str.strip().eq("")
            ).sum().sum()
        ),
        "n_invalid_length":        int((sequences.str.len() != SEQ_LENGTH).sum()),
        "n_unsupported_symbols":   int(sum(
            nucleotide_counts.get(symbol, 0)
            for symbol in set(nucleotide_counts) - SUPPORTED_NUCLEOTIDES
        )),
        "n_duplicated_samples":    int(df.duplicated(subset=["class", "id", "sequence"]).sum()),
        "n_duplicated_sequences":  int(df.duplicated(subset=["sequence"]).sum()),
        "n_unique_sequences":      int(df["sequence"].nunique()),
    }