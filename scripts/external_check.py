"""Check our word lists against published ones (Ratcliffe 2021, ASJP).

Run scripts/fetch_external.py first. External data is used for checking only;
our romanization stays authoritative.

Comparison code: both sides are reduced to a coarse, ASJP-like code so that
transcription conventions do not count as disagreements: vowels collapse to
one symbol, length/gemination and emphasis are dropped, ħ/ʕ merge (ASJP X),
x/ɣ merge, θ/ð/ẓ merge, a word-initial glottal stop is dropped. Ratcliffe's
IPA segments are additionally converted to our alphabet (`fine` column).

Verdict per entry (normalized Levenshtein in the coarse code, minimum over the
source's forms): <= 0.25 agrees, <= 0.5 same word / different form, else
different word.

Usage: .venv/bin/python scripts/external_check.py
Outputs (results/): external_check.csv, external_summary.csv,
external_trees.csv, external_trees.png
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).parent))
from alphabet import nfc  # noqa: E402
from distances import load  # noqa: E402
from plotting import MUTED, REGION_COLOR, TEXT, draw_tree, plt, region_legend, save  # noqa: E402
from robustness import clades, upgma  # noqa: E402
from varieties import LABELS, VARIETIES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXT, OUT = ROOT / "external", ROOT / "results"

# external language -> (our stem, caveat when the source's place differs from our reference city)
RATCLIFFE_MAP = {
    "CentralArabic": ("msa", "Classical Arabic"),
    "MoroccanArabic": ("moroccan", ""),
    "Cairene": ("egyptian", ""),
    "Damascene": ("syrian", ""),
    "Iraqi": ("iraqi", "Erwin 1963 (Baghdad)"),
    "GulfArabic": ("emirati", "Qafisheh 1975 / Holes 1990: Gulf in general, partly Bahrain"),
    "YemeniticArabic": ("yemeni", "Qafisheh 1992 (Sana'a)"),
}
ASJP_MAP = {
    "STANDARD_ARABIC": ("msa", ""),
    "ARABIC_GULF_SPOKEN": ("emirati", "Holes 1990: Gulf in general, partly Bahrain"),
    "KUWAITI_ARABIC": ("kuwaiti", ""),
    "NAJDI_ARABIC": ("saudi", ""),
    "YEMEN_SANAANI_ARABIC": ("yemeni", ""),
    "IRAQ_MUSLIM_BAGHDAD_ARABIC": ("iraqi", ""),
    "DAMASCUS_ARABIC": ("syrian", ""),
    "ARABIC_NORTH_LEVANTINE_SPOKEN": ("lebanese", "North Levantine in general, not Beirut"),
    "PALESTINIAN_ARABIC": ("palestinian", "not specifically Jerusalem"),
    "CAIRO_ARABIC": ("egyptian", ""),
    "SUDANESE_ARABIC": ("sudanese", ""),
    "ARABIC_LIBYAN_SPOKEN": ("libyan", "not specifically Tripoli"),
    "TUNISIAN_ARABIC_MAGHRIB": ("tunisian", ""),
    "DELLYS": ("algerian", "Dellys (old pre-Hilali town dialect), not Algiers"),
    "MOROCCAN_ARABIC": ("moroccan", ""),
}
# Ratcliffe concepts whose Concepticon set differs from ours: mapped by hand.
RATCLIFFE_APPROX = {"12_burnvt": 84, "93_warm": 93, "67_road": 85, "53_meat": 29, "45_know": 59}

# ---------------------------------------------------------------- codes
_VOWELS = set("aeiouāēīōūəɛæɔɐ3E")
_COARSE = {
    "ʔ": "7", "ħ": "X", "ʕ": "X", "x": "x", "ɣ": "x", "θ": "8", "ð": "8", "ẓ": "8",
    "ṣ": "s", "ḍ": "d", "ṭ": "t", "ʃ": "S", "ʒ": "Z", "ʤ": "j", "č": "C", "y": "y",
}
_ASJP = {"7": "7", "X": "X", "x": "x", "8": "8", "S": "S", "Z": "Z", "j": "j", "C": "C",
         "y": "y", "T": "j", "c": "s", "L": "l", "N": "n", "G": "x", "4": "n", "5": "n"}


def _squeeze(s: str) -> str:
    s = re.sub(r"(.)\1+", r"\1", s)          # length / gemination
    return s[1:] if s.startswith("7") else s  # initial glottal stop


def coarse_ours(word: str) -> str:
    """Our alphabet -> coarse code."""
    return _squeeze("".join("V" if ch in _VOWELS else _COARSE.get(ch, ch) for ch in nfc(word)))


def coarse_asjp(form: str) -> str:
    """ASJPcode -> coarse code. 'X~' etc. after a consonant are modifiers."""
    form = re.sub(r".~", "", form)
    form = re.sub(r'[*"$]', "", form)
    return _squeeze("".join("V" if ch in _VOWELS else _ASJP.get(ch, ch) for ch in form))


_IPA = {
    "aː": "ā", "iː": "ī", "uː": "ū", "eː": "ē", "oː": "ō", "ɔː": "ō", "ɔ": "o", "æ": "a",
    "j": "y", "y": "y", "y/j": "y", "dʒ": "ʤ", "tʃ": "č", "ts": "ts",
    "tˤ": "ṭ", "tʼ": "ṭ", "dˤ": "ḍ", "ˀdˁ": "ḍ", "ɖˤ": "ḍ", "sˤ": "ṣ", "sˁ": "ṣ", "ṣ/s": "ṣ",
    "ðˤ": "ẓ", "zˤ": "ẓ", "θˤ": "θ", "ṛ/r": "r",
    "ai̯": "ay", "ai": "ay", "aːi̯": "āy", "ei̯": "ey", "au̯": "aw", "kʷ": "k",
}


def ipa_to_ours(segments: str) -> str:
    """Ratcliffe's BIPA segments -> our alphabet (best effort)."""
    out = []
    for seg in segments.split():
        if seg in _IPA:
            out.append(_IPA[seg])
            continue
        long_ = seg.endswith("ː")
        base = seg.rstrip("ː")
        base = _IPA.get(base, re.sub(r"[ˤˁʼʰ]", "", base))
        out.append(base * 2 if long_ else base)
    w = nfc("".join(out))
    return "ʔ" + w if w and w[0] in _VOWELS else w


_RVAL = [("dʒ", "j"), ("tʃ", "C"), ("γ", "x"), ("j", "y"), ("ʤ", "j"), ("ʒ", "Z"), ("ʃ", "S"),
         ("ʔ", "7"), ("ħ", "X"), ("ʕ", "X"), ("ɣ", "x"), ("θ", "8"), ("ð", "8"), ("χ", "X")]


def ratcliffe_alternatives(value: str) -> set:
    """Coarse codes for every form in a raw Ratcliffe Value such as
    'naam, rigad' or '(ha)ðaak' (optional parts both kept and dropped)."""
    out = set()
    for part in re.split(r"[,/;]", value):
        for variant in (re.sub(r"[()]", "", part), re.sub(r"\(.*?\)", "", part)):
            w = re.sub(r"[\sː:ˤˁ*?\-]|\(f\)", "", variant)
            for a, b in _RVAL:
                w = w.replace(a, b)
            w = _squeeze("".join("V" if ch in _VOWELS else ch for ch in w))
            if w:
                out.add(w)
    return out


# ---------------------------------------------------------------- load
def external_forms() -> pd.DataFrame:
    """Long table: source, ext_language, stem, caveat, id, value, coarse, fine."""
    rows = []
    rp = pd.read_csv(EXT / "ratcliffe" / "parameters.csv", dtype=str)
    ap = pd.read_csv(EXT / "asjp" / "parameters.csv", dtype=str)
    by_cid = dict(zip(ap["Concepticon_ID"], ap["ID"].astype(int)))  # ASJP ids == our Swadesh ids
    r_id = {}
    for pid, cid in zip(rp["ID"], rp["Concepticon_ID"]):
        r_id[pid] = RATCLIFFE_APPROX.get(pid, by_cid.get(cid))
    missing = [p for p, i in r_id.items() if i is None]
    assert not missing, f"unmapped Ratcliffe concepts: {missing}"

    rf = pd.read_csv(EXT / "ratcliffe" / "forms.csv", dtype=str, keep_default_na=False)
    for _, f in rf.iterrows():
        if f["Language_ID"] in RATCLIFFE_MAP and f["Segments"]:
            stem, cav = RATCLIFFE_MAP[f["Language_ID"]]
            fine = ipa_to_ours(f["Segments"])
            base = dict(source="Ratcliffe 2021", ext_language=f["Language_ID"], stem=stem,
                        caveat=cav, id=r_id[f["Parameter_ID"]], value=f["Value"],
                        ref=f["Source"], approx_concept=f["Parameter_ID"] in RATCLIFFE_APPROX)
            rows.append(dict(base, fine=fine, coarse=coarse_ours(fine), primary=True))
            # `Segments` holds only the first form; the raw Value may list more
            for alt in ratcliffe_alternatives(f["Value"]) - {coarse_ours(fine)}:
                rows.append(dict(base, fine="", coarse=alt, primary=False))
    af = pd.read_csv(EXT / "asjp" / "forms.csv", dtype=str, keep_default_na=False)
    for _, f in af.iterrows():
        if f["Language_ID"] in ASJP_MAP and f["Form"]:
            stem, cav = ASJP_MAP[f["Language_ID"]]
            rows.append(dict(source="ASJP", ext_language=f["Language_ID"], stem=stem, caveat=cav,
                             id=int(f["Parameter_ID"]), value=f["Value"], ref=f["Source"],
                             fine="", coarse=coarse_asjp(f["Form"]), approx_concept=False,
                             primary=True))
    return pd.DataFrame(rows)


def verdict(d: float) -> str:
    return "agrees" if d <= 0.25 else "same word, different form" if d <= 0.5 else "different word"


# ---------------------------------------------------------------- trees
def pair_matrix(table: pd.DataFrame, stems, col: str) -> np.ndarray:
    """Mean coarse LDN per pair over the concepts both have (min over variants)."""
    n = len(stems)
    M = np.zeros((n, n))
    forms = {s: table[table["stem"] == s].groupby("id")[col].apply(list).to_dict() for s in stems}
    for i in range(n):
        for j in range(i + 1, n):
            shared = forms[stems[i]].keys() & forms[stems[j]].keys()
            d = [min(Levenshtein.normalized_distance(a, b)
                     for a in forms[stems[i]][c] for b in forms[stems[j]][c]) for c in shared]
            M[i, j] = M[j, i] = np.mean(d) if d else np.nan
    return M


def compare_trees(ext: pd.DataFrame, words: pd.DataFrame, source: str):
    sub = ext[(ext["source"] == source) & (ext["stem"] != "msa")]
    stems = [v for v in VARIETIES if v in set(sub["stem"])]
    ours = pd.DataFrame([dict(stem=s, id=int(i), ours=coarse_ours(words.loc[i, s]))
                         for s in stems for i in words.index])
    # restrict our data to the concepts the source has for that variety
    ours = ours.merge(sub[["stem", "id"]].drop_duplicates(), on=["stem", "id"])
    M_ext = pair_matrix(sub, stems, "coarse")
    M_our = pair_matrix(ours, stems, "ours")
    labels = [LABELS[s] for s in stems]
    iu = np.triu_indices(len(stems), 1)
    r = np.corrcoef(M_ext[iu], M_our[iu])[0, 1]
    c_ext, c_our = set(clades(upgma(M_ext), labels)), set(clades(upgma(M_our), labels))
    return dict(source=source, stems=stems, labels=labels, M_ext=M_ext, M_our=M_our, r=r,
                shared=len(c_ext & c_our), n_clades=len(c_ext), c_ext=c_ext, c_our=c_our)


def plot_trees(results, path: Path) -> None:
    sizes = [len(r["labels"]) for r in results]
    fig, axes = plt.subplots(len(results), 2, figsize=(15, 0.42 * sum(sizes) + 3.2), dpi=150,
                             gridspec_kw=dict(height_ratios=sizes))
    for row, r in zip(axes, results):
        draw_tree(row[0], upgma(r["M_ext"]), r["labels"],
                  title=f"{r['source']}: published forms")
        draw_tree(row[1], upgma(r["M_our"]), r["labels"],
                  title=f"{r['source']}: our lists, same concepts")
        row[1].text(1.0, -0.02 - 3 / sum(sizes) * len(r["labels"]) / 10,
                    f"matrix r = {r['r']:.2f}; {r['shared']}/{r['n_clades']} published clades "
                    "also in our tree", transform=row[1].transAxes, ha="right", va="top",
                    fontsize=8.5, color=TEXT)
    region_legend(axes[0][1], regions=[g for g in REGION_COLOR if g != "Standard"],
                  loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("Trees from published word lists vs ours (UPGMA, coarse ASJP-like code, "
                 "MSA excluded)", x=0.01, ha="left", color=TEXT, fontsize=13)
    fig.text(0.01, 0.005, "Each pair's distance is the mean over the concepts both varieties have "
             "in the published source; our lists are cut to the same concepts.\nASJP lists come "
             "from different compilers with different transcription habits and 14-47 words each, "
             "so the ASJP tree is a weak check; Ratcliffe uses one consistent scheme.\n"
             "Entries corrected from these sources agree with them by construction.",
             fontsize=8, color=MUTED)
    save(fig, path)


# ---------------------------------------------------------------- main
def main() -> None:
    words, unc = load(VARIETIES, with_uncertain=True)
    words.index = words.index.astype(int)
    unc.index = unc.index.astype(int)
    ext = external_forms()

    rows = []
    for (source, lang, i), g in ext.groupby(["source", "ext_language", "id"]):
        stem = g["stem"].iloc[0]
        our = words.loc[i, stem]
        oc = coarse_ours(our)
        d = [Levenshtein.normalized_distance(oc, c) for c in g["coarse"]]
        k = int(np.argmin(d))
        fine = g.loc[g["primary"], "fine"].iloc[0]
        rows.append(dict(
            variety=stem, id=i, concept=words.loc[i, "concept"], ours=our,
            uncertain=bool(unc.loc[i, stem]), source=source, ext_language=lang,
            published=" / ".join(g.loc[g["primary"], "value"]), published_ours=fine,
            ref=g["ref"].iloc[0], distance=round(d[k], 3), verdict=verdict(d[k]),
            fine_distance=round(Levenshtein.normalized_distance(nfc(our), fine), 3) if fine else "",
            approx_concept=bool(g["approx_concept"].iloc[0]), caveat=g["caveat"].iloc[0]))
    chk = pd.DataFrame(rows).sort_values(["variety", "source", "id"])
    order = {v: k for k, v in enumerate(VARIETIES)}
    chk = chk.sort_values(["variety", "source", "id"], key=lambda s: s.map(order) if s.name == "variety" else s)
    chk.to_csv(OUT / "external_check.csv", index=False)

    summ = (chk.assign(agree=chk["verdict"] == "agrees",
                       diff_word=chk["verdict"] == "different word")
            .groupby(["variety", "source"], sort=False)
            .agg(compared=("id", "size"), agrees=("agree", "mean"),
                 different_word=("diff_word", "mean"),
                 uncertain_compared=("uncertain", "sum"),
                 agrees_if_uncertain=("agree", lambda s: s[chk.loc[s.index, "uncertain"]].mean()),
                 agrees_if_confident=("agree", lambda s: s[~chk.loc[s.index, "uncertain"]].mean()))
            .round(3).reset_index())
    summ.to_csv(OUT / "external_summary.csv", index=False)

    trees = [compare_trees(ext, words, s) for s in ("Ratcliffe 2021", "ASJP")]
    pd.DataFrame([dict(source=t["source"], varieties=len(t["stems"]), matrix_r=round(t["r"], 3),
                       published_clades=t["n_clades"], shared_clades=t["shared"],
                       only_published=" | ".join(" + ".join(sorted(c)) for c in t["c_ext"] - t["c_our"]),
                       only_ours=" | ".join(" + ".join(sorted(c)) for c in t["c_our"] - t["c_ext"]))
                  for t in trees]).to_csv(OUT / "external_trees.csv", index=False)
    plot_trees(trees, OUT / "external_trees.png")

    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    tot = chk["verdict"].value_counts(normalize=True)
    print(f"\nAll {len(chk)} comparisons: " + ", ".join(f"{k} {v:.0%}" for k, v in tot.items()))
    u = chk.groupby("uncertain")["verdict"].apply(lambda s: (s == "agrees").mean())
    print(f"Agreement: confident entries {u.get(False, np.nan):.0%}, "
          f"'uncertain' entries {u.get(True, np.nan):.0%}")
    for t in trees:
        print(f"{t['source']}: matrix r = {t['r']:.3f}, shared clades {t['shared']}/{t['n_clades']}")
    print(f"\nWrote results to {OUT}")


if __name__ == "__main__":
    main()
