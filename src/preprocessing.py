"""
Custom transformer: One-Hot Encoding per posisi nukleotida.
- Alphabet tetap: A, C, G, T, OTHER
- Simbol ambigu (N, R, Y, dll) masuk bin "OTHER" — tidak dihapus.
- Stateless (fit no-op), aman dipakai di Pipeline & saat inference.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

NUCLEOTIDE_CATEGORIES = ("A", "C", "G", "T", "D", "N", "R", "S")


class DNASequenceToPositions(BaseEstimator, TransformerMixin):
    """Convert each fixed-length sequence into one categorical value per position."""

    def __init__(self, seq_length: int = 60):
        self.seq_length = seq_length

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        sequences = np.asarray(X, dtype=object).reshape(-1)
        positions = np.empty((len(sequences), self.seq_length), dtype=object)
        for row, sequence in enumerate(sequences):
            sequence = str(sequence).upper()
            if len(sequence) != self.seq_length:
                raise ValueError(
                    "Panjang sekuens harus %d nukleotida (baris %d memiliki %d)."
                    % (self.seq_length, row + 1, len(sequence))
                )
            positions[row] = list(sequence)
        return positions

    def get_feature_names_out(self, input_features=None):
        return np.asarray(
            ["position_%02d" % (index + 1) for index in range(self.seq_length)],
            dtype=object,
        )


class DNAOneHotEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, seq_length: int = 60, alphabet=("A","C","G","T")):
        self.seq_length = seq_length
        self.alphabet = tuple(alphabet)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=object)
        n = len(X)
        A = len(self.alphabet) + 1  # +1 = OTHER
        out = np.zeros((n, self.seq_length * A), dtype=np.int8)
        alpha = self.alphabet
        for i, seq in enumerate(X):
            for j in range(min(len(seq), self.seq_length)):
                ch = seq[j]
                idx = alpha.index(ch) if ch in alpha else len(alpha)
                out[i, j * A + idx] = 1
        return out

    def get_feature_names_out(self, input_features=None):
        names = []
        for j in range(self.seq_length):
            for c in list(self.alphabet) + ["OTHER"]:
                names.append(f"pos{j+1}_{c}")
        return np.array(names)

def encoding_summary():
    """Metadata untuk halaman Preprocessing di web."""
    return {
        "alphabet":         list(NUCLEOTIDE_CATEGORIES),
        "seq_length":       60,
        "features_per_pos": len(NUCLEOTIDE_CATEGORIES),
        "total_features":   60 * len(NUCLEOTIDE_CATEGORIES),
        "ambiguous_handling": (
            "A, C, G, T, D, N, R, dan S menjadi kategori terpisah pada setiap "
            "posisi; kategori yang tidak dikenal diabaikan oleh OneHotEncoder."
        ),
    }