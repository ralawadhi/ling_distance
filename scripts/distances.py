"""Word-list loading and string-distance metrics.

per_concept(words, metric) returns an array D[concept, i, j] (symmetric, zero
diagonal) over the varieties in `words`; a variety-pair distance is the mean
over concepts, nanmean(D, axis=0). Keeping the per-concept array lets callers
bootstrap over concepts.

Metrics
  ldn      Levenshtein / length of the longer word (ASJP "LDN")
  aligned  Levenshtein / length of the alignment (Heeringa 2004)
  raw      Levenshtein edit count, unnormalized (Heeringa et al. 2006)
  ldnd     LDN divided by the mean LDN between *different* concepts of the same
           two varieties, correcting for chance similarity (Wichmann et al. 2010).
           The denominator is computed once on the full list.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from alphabet import nfc
from varieties import VARIETIES

DATA = Path(__file__).resolve().parent.parent / "Data"
METRICS = ["ldn", "aligned", "raw", "ldnd"]
METRIC_LABEL = {
    "ldn": "LDN (÷ longer word)",
    "aligned": "÷ alignment length (Heeringa)",
    "raw": "raw edit count",
    "ldnd": "LDND (chance-corrected, ASJP)",
}


def load(varieties=VARIETIES, with_uncertain: bool = False):
    """Columns: concept, then one `latin` column per variety; index = id.

    With `with_uncertain=True`, also return a boolean DataFrame (same index,
    one column per variety) that is True where `notes` flags the entry as
    "uncertain"."""
    frames, flags = [], []
    for v in varieties:
        df = pd.read_csv(DATA / f"{v}.csv", dtype=str, keep_default_na=False).set_index("id")
        frames.append(df["latin"].map(nfc).rename(v))
        flags.append(df["notes"].str.contains("uncertain", case=False).rename(v))
    concepts = pd.read_csv(DATA / f"{varieties[0]}.csv", dtype=str).set_index("id")["concept"]
    words = pd.concat([concepts, *frames], axis=1)
    return (words, pd.concat(flags, axis=1)) if with_uncertain else words


def _aligned(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    ops = Levenshtein.editops(a, b)
    inserts = sum(op.tag == "insert" for op in ops)
    return len(ops) / (len(a) + inserts)


def chance_baseline(words: pd.DataFrame, varieties) -> np.ndarray:
    """Mean LDN over different-concept word pairs, per variety pair."""
    n = len(varieties)
    base = np.ones((n, n))
    for (i, a), (j, b) in itertools.combinations(enumerate(varieties), 2):
        m = process.cdist(list(words[a]), list(words[b]),
                          scorer=Levenshtein.normalized_distance, workers=-1)
        off = ~np.eye(len(m), dtype=bool)
        base[i, j] = base[j, i] = m[off].mean()
    return base


def per_concept(words: pd.DataFrame, metric: str = "ldn", varieties=None,
                mask: pd.DataFrame | None = None) -> np.ndarray:
    """D[concept, i, j]. With `mask` (concept x variety booleans, e.g. from
    load(with_uncertain=True)), cells where either entry is masked are NaN."""
    varieties = list(varieties or [c for c in words.columns if c != "concept"])
    fn = {
        "ldn": Levenshtein.normalized_distance,
        "ldnd": Levenshtein.normalized_distance,
        "raw": Levenshtein.distance,
        "aligned": _aligned,
    }[metric]
    n, k = len(varieties), len(words)
    out = np.zeros((k, n, n))
    for (i, a), (j, b) in itertools.combinations(enumerate(varieties), 2):
        out[:, i, j] = out[:, j, i] = [fn(x, y) for x, y in zip(words[a], words[b])]
    if metric == "ldnd":
        out = out / chance_baseline(words, varieties)[None, :, :]
    if mask is not None:
        m = mask[varieties].to_numpy(bool)
        out[m[:, :, None] | m[:, None, :]] = np.nan
    return out


def matrix(arr: np.ndarray, labels) -> pd.DataFrame:
    return pd.DataFrame(np.nanmean(arr, axis=0), index=labels, columns=labels)
