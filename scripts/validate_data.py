"""Validate Data/*.csv word lists against the romanization scheme.

Usage: .venv/bin/python scripts/validate_data.py
Exits non-zero if any problem is found.
"""
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from alphabet import VOWELS, invalid_symbols  # noqa: E402
from varieties import VARIETIES  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "Data"
COLUMNS = ["id", "concept", "arabic", "latin", "notes"]


def main() -> int:
    problems: list[str] = []
    reference = None
    for name in VARIETIES:
        path = DATA / f"{name}.csv"
        if not path.exists():
            problems.append(f"{name}: missing file {path}")
            continue
        raw = path.read_text(encoding="utf-8")
        if raw != unicodedata.normalize("NFC", raw):
            problems.append(f"{name}: file is not NFC-normalized")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        if list(df.columns) != COLUMNS:
            problems.append(f"{name}: columns {list(df.columns)} != {COLUMNS}")
            continue
        if df["id"].tolist() != [str(i) for i in range(1, 101)]:
            problems.append(f"{name}: ids are not exactly 1..100 in order")
        if reference is None:
            reference = df["concept"].tolist()
        elif df["concept"].tolist() != reference:
            bad = [i + 1 for i, (a, b) in enumerate(zip(reference, df["concept"])) if a != b]
            problems.append(f"{name}: concepts differ from {VARIETIES[0]} at ids {bad}")
        for _, row in df.iterrows():
            tag = f"{name} #{row['id']} ({row['concept']})"
            word = row["latin"]
            if not word:
                problems.append(f"{tag}: empty latin")
                continue
            if not row["arabic"]:
                problems.append(f"{tag}: empty arabic")
            bad = invalid_symbols(word)
            if bad:
                problems.append(f"{tag}: invalid symbols {sorted(bad)} in '{word}'")
            if word[0] in VOWELS:
                problems.append(f"{tag}: '{word}' starts with a vowel (write the onset ʔ)")

    if problems:
        print(f"{len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
        return 1
    print(f"OK: {len(VARIETIES)} files, 100 aligned concepts each, all symbols valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
