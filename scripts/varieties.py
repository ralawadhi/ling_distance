"""The varieties in Data/, in display order (grouped by region).

Each entry: file stem -> (display label, region, reference speech).
Add a new variety here and drop its CSV in Data/; all scripts pick it up.
"""
VARIETY_INFO = {
    "msa":         ("MSA",           "Standard", "Modern Standard Arabic"),
    "emirati":     ("Emirati",       "Gulf",     "Abu Dhabi / Dubai"),
    "qatari":      ("Qatari",        "Gulf",     "Doha"),
    "kuwaiti":     ("Kuwaiti",       "Gulf",     "Kuwait City"),
    "saudi":       ("Saudi (Najdi)", "Gulf",     "Riyadh"),
    "omani":       ("Omani",         "Gulf",     "Muscat (sedentary)"),
    "yemeni":      ("Yemeni",        "Yemen",    "Sana'a"),
    "iraqi":       ("Iraqi",         "Iraq",     "Baghdad (Muslim)"),
    "syrian":      ("Syrian",        "Levant",   "Damascus"),
    "lebanese":    ("Lebanese",      "Levant",   "Beirut"),
    "palestinian": ("Palestinian",   "Levant",   "Jerusalem (urban)"),
    "jordanian":   ("Jordanian",     "Levant",   "East Bank urban (g for qāf)"),
    "egyptian":    ("Egyptian",      "Nile",     "Cairo"),
    "sudanese":    ("Sudanese",      "Nile",     "Khartoum"),
    "libyan":      ("Libyan",        "Maghreb",  "Tripoli"),
    "tunisian":    ("Tunisian",      "Maghreb",  "Tunis"),
    "algerian":    ("Algerian",      "Maghreb",  "Algiers"),
    "moroccan":    ("Moroccan",      "Maghreb",  "Casablanca / Rabat"),
}
VARIETIES = list(VARIETY_INFO)
LABELS = {k: v[0] for k, v in VARIETY_INFO.items()}
REGION = {k: v[1] for k, v in VARIETY_INFO.items()}

# Reference-city coordinates (lat, lon) for the geographic check in
# validation.py; where two cities are named, the first is used. MSA has none.
COORDS = {
    "emirati": (24.45, 54.38),      # Abu Dhabi
    "qatari": (25.29, 51.53),       # Doha
    "kuwaiti": (29.38, 47.99),      # Kuwait City
    "saudi": (24.71, 46.68),        # Riyadh
    "omani": (23.59, 58.41),        # Muscat
    "yemeni": (15.37, 44.19),       # Sana'a
    "iraqi": (33.32, 44.37),        # Baghdad
    "syrian": (33.51, 36.29),       # Damascus
    "lebanese": (33.89, 35.50),     # Beirut
    "palestinian": (31.78, 35.22),  # Jerusalem
    "jordanian": (31.95, 35.93),    # Amman
    "egyptian": (30.04, 31.24),     # Cairo
    "sudanese": (15.50, 32.56),     # Khartoum
    "libyan": (32.89, 13.19),       # Tripoli
    "tunisian": (36.81, 10.18),     # Tunis
    "algerian": (36.75, 3.06),      # Algiers
    "moroccan": (33.57, -7.59),     # Casablanca
}
