"""Phonemic romanization scheme: exactly one Unicode code point per phoneme.

This module is the single source of truth for which symbols may appear in the
`latin` column of the Data/*.csv files. See Data/README.md for the full table.
"""
import unicodedata

CONSONANTS = {
    "ʔ": "hamza / glottal stop (also Levantine reflex of qāf)",
    "b": "ب",
    "t": "ت",
    "θ": "ث",
    "ʤ": "ج as affricate [dʒ] (MSA, Najdi)",
    "ʒ": "ج as fricative [ʒ] (Levant, Maghreb)",
    "ħ": "ح",
    "x": "خ",
    "d": "د",
    "ð": "ذ",
    "r": "ر",
    "z": "ز",
    "s": "س",
    "ʃ": "ش",
    "ṣ": "ص",
    "ḍ": "ض",
    "ṭ": "ط",
    "ẓ": "ظ (and Gulf merged ض/ظ)",
    "ʕ": "ع",
    "ɣ": "غ",
    "f": "ف",
    "q": "ق as uvular [q]",
    "k": "ك",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "h": "ه",
    "w": "و",
    "y": "ي glide [j] (also Emirati reflex of ج)",
    # dialect-only / loan sounds
    "g": "[g] (Gulf/Najdi/Maghrebi qāf, Maghrebi گ)",
    "č": "[tʃ] (Gulf/Najdi affricated kāf)",
    "v": "[v] (loans)",
    "p": "[p] (loans)",
}

VOWELS = {
    "a": "short a", "i": "short i", "u": "short u", "e": "short e", "o": "short o",
    "ā": "long a", "ī": "long i", "ū": "long u", "ē": "long e", "ō": "long o",
    "ə": "schwa (Maghrebi reduced vowel)",
}

ALPHABET = frozenset(CONSONANTS) | frozenset(VOWELS)

# Sanity: every symbol must be a single code point after NFC.
assert all(len(unicodedata.normalize("NFC", s)) == 1 for s in ALPHABET)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def invalid_symbols(word: str) -> set[str]:
    """Return the characters in `word` that are not in the alphabet."""
    return {ch for ch in nfc(word) if ch not in ALPHABET}
