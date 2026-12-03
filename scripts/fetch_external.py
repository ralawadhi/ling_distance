"""Download the published Arabic word lists used by external_check.py.

Both are CLDF datasets from the Lexibank project (CC-BY-4.0), pinned to a
release tag so the check is reproducible. Files land in external/; ASJP is
cut down to its Arabic varieties.

Usage: .venv/bin/python scripts/fetch_external.py
"""
import csv
import io
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "external"
SOURCES = {
    "ratcliffe": ("lexibank/ratcliffearabic", "v1.1"),
    "asjp": ("lexibank/asjp", "v21.1"),
}
FILES = ["forms.csv", "languages.csv", "parameters.csv"]
# ASJP varieties kept (everything else in the 10,000-list database is dropped)
ASJP_KEEP = {
    "STANDARD_ARABIC", "ARABIC_GULF_SPOKEN", "KUWAITI_ARABIC", "NAJDI_ARABIC",
    "YEMEN_SANAANI_ARABIC", "IRAQ_MUSLIM_BAGHDAD_ARABIC", "DAMASCUS_ARABIC",
    "ARABIC_NORTH_LEVANTINE_SPOKEN", "PALESTINIAN_ARABIC", "CAIRO_ARABIC",
    "SUDANESE_ARABIC", "ARABIC_LIBYAN_SPOKEN", "TUNISIAN_ARABIC_MAGHRIB", "DELLYS",
    "MOROCCAN_ARABIC",
}


def fetch(repo: str, tag: str, name: str) -> str:
    url = f"https://raw.githubusercontent.com/{repo}/{tag}/cldf/{name}"
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read().decode("utf-8")


def keep_rows(text: str, column: str, keep: set) -> str:
    rows = list(csv.DictReader(io.StringIO(text)))
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(r for r in rows if r[column] in keep)
    return out.getvalue()


def main() -> None:
    for key, (repo, tag) in SOURCES.items():
        d = ROOT / key
        d.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            text = fetch(repo, tag, name)
            if key == "asjp" and name == "forms.csv":
                text = keep_rows(text, "Language_ID", ASJP_KEEP)
            elif key == "asjp" and name == "languages.csv":
                text = keep_rows(text, "ID", ASJP_KEEP)
            (d / name).write_text(text, encoding="utf-8")
            print(f"{key}/{name}: {text.count(chr(10)) - 1} rows")
    (ROOT / "SOURCES.md").write_text(
        "# External word lists (checking only)\n\n"
        "Downloaded by `scripts/fetch_external.py`. CLDF, licensed CC-BY-4.0.\n\n"
        "- `ratcliffe/`: github.com/lexibank/ratcliffearabic, tag v1.1. Cite: Ratcliffe, Robert R. "
        "(2021). The glottometrics of Arabic. *Language Dynamics and Change* 11(1). "
        "doi:10.1163/22105832-01001100. Forms come from dialect dictionaries and grammars "
        "(see the `Sources` column; e.g. Cowell 2005, Abdel-Massih 2009, Erwin 1963, Harrell 1962, "
        "Qafisheh 1975/1992, Holes 1990).\n"
        "- `asjp/`: github.com/lexibank/asjp, tag v21.1, Arabic varieties only. Cite: Wichmann, "
        "Søren, Eric W. Holman & Cecil H. Brown (eds.). The ASJP Database (version 21). "
        "Forms are in the coarse ASJPcode transcription.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
