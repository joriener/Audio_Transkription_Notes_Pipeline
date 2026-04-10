# =============================================================
#  Audio_Transkription_Notes_Pipeline - vocabulary.py
#  Domain vocabulary for whisperx hotwords / initial_prompt.
#  Ported from Video_Transkription_Notes_Pipeline.
#
#  Words listed here bias the Whisper decoder towards correct
#  spelling of technical terms without any retraining.
#  Add terms to the relevant section. Run standalone to preview.
#
#  Languages: EN (VOCAB_EN) and DE (VOCAB_DE).
# =============================================================

# ---------------------------------------------------------------------------
# English vocabulary — GC, GC-MS, analytical instrumentation
# ---------------------------------------------------------------------------
VOCAB_EN: dict[str, list[str]] = {
    "instruments": [
        "GC", "GC-MS", "GC-MS/MS", "GC-FID", "GC-ECD", "GC-NPD", "GC-FPD",
        "GC-TCD", "GC-QTOF", "GC-Orbitrap", "GCxGC",
        "Agilent 8890", "Agilent 7890", "Agilent 7820", "Agilent 990",
        "Agilent 5977C", "Agilent 7010D", "Agilent 7250", "Agilent 7697A",
        "Intuvo 9000", "MassHunter", "OpenLab CDS", "PAL3 RTC", "SPME Arrow",
        "Shimadzu Nexis GC-2060", "PerkinElmer Clarus Nova",
        "Thermo Scientific DFS", "Scion Instruments",
    ],
    "ms_terms": [
        "mass spectrometry", "mass spectrum", "mass spectra",
        "single quadrupole", "triple quadrupole", "quadrupole time-of-flight",
        "Q-TOF", "Orbitrap", "magnetic sector",
        "MRM", "SRM", "SIM", "TIC", "EIC", "BPC",
        "electron ionization", "chemical ionization", "EI", "CI",
        "fragmentation", "precursor ion", "product ion", "collision energy",
        "ion source", "resolving power", "mass accuracy", "signal-to-noise",
    ],
    "gc_terms": [
        "split", "splitless", "split ratio", "split vent",
        "inlet temperature", "injector temperature", "oven temperature",
        "temperature program", "temperature ramp", "isothermal",
        "carrier gas", "hydrogen carrier gas", "helium carrier gas",
        "head pressure", "constant flow", "constant pressure",
        "retention time", "relative retention time", "retention index",
        "capillary column", "DB-5", "DB-1", "HP-5MS", "DB-WAX",
        "film thickness", "inner diameter", "column length",
        "flame ionization detector", "thermal conductivity detector",
        "electron capture detector", "nitrogen phosphorus detector",
        "purge and trap", "headspace", "SPME", "thermal desorption",
        "solvent delay", "tune", "autotune", "air and water check",
    ],
    "applications": [
        "pesticide", "pesticide residue", "SANTE guideline",
        "PAH", "polycyclic aromatic hydrocarbon",
        "PCB", "polychlorinated biphenyl",
        "VOC", "volatile organic compound",
        "SVOC", "semi-volatile organic compound",
        "dioxin", "furan", "EN 1948", "EPA 1613",
        "drinking water", "Trinkwasserverordnung", "TrinkwV",
        "soil analysis", "BBodSchV", "groundwater",
        "water framework directive", "WRRL",
        "food safety", "food analysis",
        "LOD", "LOQ", "limit of detection", "limit of quantification",
        "linearity", "dynamic range", "matrix effect",
        "recovery", "repeatability", "reproducibility",
        "method validation", "calibration curve", "internal standard",
    ],
    "software": [
        "MassHunter", "Qualitative Analysis", "Quantitative Analysis",
        "Data Acquisition", "Unknown Analysis", "NIST library",
        "deconvolution", "spectral library search",
        "OpenLab CDS", "ChemStation", "Chromeleon",
        "retention time locking", "RTL", "method transfer",
    ],
}

# ---------------------------------------------------------------------------
# German vocabulary — same categories, DACH webinar / meeting context
# ---------------------------------------------------------------------------
VOCAB_DE: dict[str, list[str]] = {
    "instrumente": [
        "Gaschromatograph", "Gaschromatographie", "Massenspektrometrie",
        "Massenspektrometer", "Flammionisationsdetektor",
        "Elektroneneinfangdetektor", "Wärmeleitfähigkeitsdetektor",
        "Headspace", "Thermaldesorption", "Trinkwasserverordnung",
        "Bundesbodenschutzverordnung", "BBodSchV",
    ],
    "ms_begriffe": [
        "Einzelquadrupol", "Tripelquadrupol", "Ionenfalle",
        "Elektronenstoßionisation", "chemische Ionisation",
        "Ausgewählte Ionenüberwachung", "Mehrfachreaktionsüberwachung",
        "Nachweisgrenzen", "Bestimmungsgrenze", "Wiederfindung",
        "Linearität", "Matrixeffekt", "Kalibrierung", "interner Standard",
    ],
    "gc_begriffe": [
        "Splitinjektion", "Splitlos-Injektion", "Trägergas",
        "Wasserstoff als Trägergas", "Helium als Trägergas",
        "Temperaturprogramm", "Retentionszeit", "Kapillarsäule",
        "Detektorsignal", "Rauschen", "Signal-Rausch-Verhältnis",
    ],
    "anwendungen": [
        "Pestizidrückstände", "SANTE-Leitlinie",
        "polyzyklische aromatische Kohlenwasserstoffe",
        "polychlorierte Biphenyle", "flüchtige organische Verbindungen",
        "schwerflüchtige organische Verbindungen",
        "Trinkwasseranalyse", "Bodenanalyse", "Lebensmittelanalytik",
        "Methodenvalidierung", "Wiederfindungsrate", "Nachweisgrenze",
    ],
}

# Supported languages with confirmed whisperx alignment model
SUPPORTED_LANGUAGES = {"en", "de", "fr", "es", "it", "ja", "zh", "nl", "uk", "pt"}


def build_initial_prompt(language: str | None = None) -> str:
    """
    Return a comma-separated vocabulary string for whisperx initial_prompt.
    Capped at 180 words to stay within Whisper's 224-token context window.
    """
    if language and language.lower().startswith("de"):
        vocab = VOCAB_DE
    else:
        vocab = VOCAB_EN

    terms: list[str] = []
    for category_terms in vocab.values():
        terms.extend(category_terms)

    seen: set[str] = set()
    unique: list[str] = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            unique.append(t)

    prompt = ", ".join(unique)
    words = prompt.split()
    if len(words) > 180:
        truncated = " ".join(words[:180])
        last_comma = truncated.rfind(",")
        prompt = truncated[:last_comma] if last_comma > 0 else truncated

    return prompt


if __name__ == "__main__":
    for lang in ("en", "de"):
        p = build_initial_prompt(lang)
        print(f"\n--- {lang.upper()} prompt ({len(p.split())} words) ---")
        print(p[:300], "...")
