# Arabic dialect word lists (Swadesh 100)

One CSV per variety, all aligned by `id` (Swadesh-100 order):

| file | variety | reference speech |
|---|---|---|
| `msa.csv` | Modern Standard Arabic | standard pronunciation; nouns in pausal form (no case endings) |
| `emirati.csv` | Emirati | Abu Dhabi / Dubai |
| `saudi.csv` | Saudi | Najdi (Riyadh) |
| `syrian.csv` | Syrian | Damascus |
| `lebanese.csv` | Lebanese | Beirut |
| `moroccan.csv` | Moroccan | Casablanca / Rabat |
| `algerian.csv` | Algerian | Algiers |
| `kuwaiti.csv` | Kuwaiti | Kuwait City |
| `qatari.csv` | Qatari | Doha |
| `omani.csv` | Omani | Muscat, sedentary (q kept, k not affricated) |
| `yemeni.csv` | Yemeni | Sana'a |
| `iraqi.csv` | Iraqi | Baghdad, Muslim *gilit* (g, č) |
| `jordanian.csv` | Jordanian | East Bank urban (g for qāf, ʤ, interdentals kept) |
| `palestinian.csv` | Palestinian | Jerusalem, urban (ʔ for qāf) |
| `egyptian.csv` | Egyptian | Cairo (ʔ for qāf, g for jīm) |
| `sudanese.csv` | Sudanese | Khartoum |
| `libyan.csv` | Libyan | Tripoli |
| `tunisian.csv` | Tunisian | Tunis |

The variety list, display labels and regions live in `scripts/varieties.py`. To add a variety, add it there and put its CSV here.

Columns: `id, concept, arabic, latin, notes`. The `latin` column is the input for Levenshtein distance. `notes` lists alternative words and flags entries marked **uncertain**, which a native speaker should check.

## Word-choice rules
- Use the most common everyday native word for the concept, even when it isn't the MSA cognate (e.g. Moroccan *ʕāfya* "fire", Emirati *wāyid* "many").
- Nouns: singular, no article (collective for *fish*). Adjectives: masculine singular. Pronouns: independent forms.
- Verbs: 3sg masculine perfect. MSA verbs keep their final *-a* (*ʃariba*), because that is the standard citation form.
- Where the dialect has no specific word, use the closest everyday word and say so in the notes (e.g. *claw* → the word for "nail").

## Romanization: one character per phoneme
Every phoneme is exactly one Unicode code point (NFC), so one sound change costs exactly one edit. The allowed set is defined in `scripts/alphabet.py` and checked by `scripts/validate_data.py`.

| symbol | sound | symbol | sound |
|---|---|---|---|
| ʔ | hamza; Levantine qāf | ṣ ḍ ṭ ẓ | emphatics ص ض ط ظ |
| θ ð | ث ذ | ʕ ɣ | ع غ |
| ʤ | ج as [dʒ] (MSA, Najdi) | ħ x | ح خ |
| ʒ | ج as [ʒ] (Levant, Maghreb) | q | ق as [q] |
| y | glide [j]; Emirati ج | g | [g] (Gulf/Maghrebi qāf, گ) |
| ʃ | ش | č | [tʃ] (Gulf/Najdi kāf) |
| b t d r z s f k l m n h w | as in English | v p | loans only |

Vowels: short `a i u e o`, long `ā ī ū ē ō`, schwa `ə` (Maghrebi).

Conventions:
- **Gemination** is written by doubling the consonant (`kk`).
- **Long vowels** are single characters, so a ↔ ā costs 1 edit.
- **No word starts with a vowel.** The glottal onset is written as `ʔ` (*ʔana*).
- **Tāʾ marbūṭa** is written as pronounced: Gulf/MSA/Maghreb `-a`; Levantine `-e`, or `-a` after back/emphatic consonants.
- **Maghrebi vowels:** full vowels that continue an Old Arabic long vowel are written long (*ʃāf*, *bnādəm*). The reduced vowel is `ə`.
- **Gulf epenthesis** in final clusters is written where it is normally pronounced (*laħam*, *baṭin*).
- **ض/ظ merger:** where the two have merged (Gulf, Iraqi, Jordanian, Libyan, Tunisian), both are written `ẓ`.
- **Libyan/Tunisian vowels** follow the Maghrebi rule. Tunisian keeps more full short vowels than Moroccan/Algerian (*ʃʕar*, not *ʃʕər*).

## Sources and corrections

The lists were first compiled from model knowledge. They were then checked against two published, openly licensed (CC-BY-4.0) collections, downloaded into `external/` by `scripts/fetch_external.py`:

- **Ratcliffe, R. R. (2021). The glottometrics of Arabic.** *Language Dynamics and Change* 11(1), doi:10.1163/22105832-01001100. It covers Swadesh-100 for Moroccan (Harrell 1962; Caubet 1993), Cairene (Abdel-Massih 2009), Damascene (Cowell 2005), Baghdadi (Erwin 1963), Gulf (Qafisheh 1975; Holes 1990) and Sana'ani (Qafisheh 1992).
- **The ASJP Database, v21** (Wichmann, Holman & Brown, eds.). It covers 40 of our concepts in a coarse transcription, for 15 Arabic varieties.

An entry was replaced only when **the source describes the same reference city**, the concept matches exactly, the source does not mark the form as doubtful, and the source's word is not just a common synonym of ours. Each replaced entry says so in `notes` (`source: … (was …)`). Disagreements with sources for a different place (Gulf = partly Bahrain, ASJP's North Levantine, Palestinian, Libyan and Dellys lists) were **not** applied. They are listed in `results/external_check.csv` for review.
