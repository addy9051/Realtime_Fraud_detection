"""
FATF High-Risk Jurisdiction Data
==================================
Risk scores for countries based on FATF grey/blacklists
and international sanctions compliance.

Sources:
    - FATF High-Risk Jurisdictions (blacklist)
    - FATF Jurisdictions Under Increased Monitoring (greylist)
    - Basel AML Index
    - EU High-Risk Third Countries

Scores: 0.0 (low risk) to 1.0 (highest risk)
"""

# ── FATF Blacklist (Call for Action) ────────────────────────────────
# Countries subject to FATF call for counter-measures
FATF_BLACKLIST = {
    "KP": 1.0,   # North Korea
    "IR": 1.0,   # Iran
    "MM": 0.95,  # Myanmar
}

# ── FATF Greylist (Increased Monitoring) ────────────────────────────
# As of latest FATF review
FATF_GREYLIST = {
    "SY": 0.90,   # Syria
    "YE": 0.85,   # Yemen
    "AF": 0.85,   # Afghanistan
    "AL": 0.65,   # Albania
    "BF": 0.70,   # Burkina Faso
    "CM": 0.70,   # Cameroon
    "CD": 0.75,   # DR Congo
    "GI": 0.50,   # Gibraltar
    "HT": 0.75,   # Haiti
    "JM": 0.60,   # Jamaica
    "JO": 0.55,   # Jordan
    "ML": 0.70,   # Mali
    "MZ": 0.70,   # Mozambique
    "NI": 0.60,   # Nicaragua
    "NG": 0.65,   # Nigeria
    "PK": 0.65,   # Pakistan
    "PA": 0.65,   # Panama
    "PH": 0.60,   # Philippines
    "SN": 0.55,   # Senegal
    "SS": 0.80,   # South Sudan
    "TZ": 0.60,   # Tanzania
    "TT": 0.65,   # Trinidad & Tobago
    "TG": 0.55,   # Togo
    "UG": 0.60,   # Uganda
    "VU": 0.65,   # Vanuatu
    "VN": 0.50,   # Vietnam
    "KH": 0.60,   # Cambodia
    "HR": 0.40,   # Croatia
    "DJ": 0.55,   # Djibouti
}

# ── EU High-Risk Third Countries ────────────────────────────────────
EU_HIGH_RISK = {
    "BS": 0.55,  # Bahamas
    "BW": 0.50,  # Botswana
    "GH": 0.55,  # Ghana
    "IQ": 0.70,  # Iraq
    "MU": 0.45,  # Mauritius
    "MN": 0.40,  # Mongolia
    "ZW": 0.60,  # Zimbabwe
}

# ── Known Tax Havens / Secrecy Jurisdictions ────────────────────────
TAX_HAVENS = {
    "KY": 0.40,  # Cayman Islands
    "VG": 0.40,  # British Virgin Islands
    "BM": 0.35,  # Bermuda
    "JE": 0.35,  # Jersey
    "GG": 0.35,  # Guernsey
    "IM": 0.35,  # Isle of Man
    "LI": 0.35,  # Liechtenstein
    "MC": 0.30,  # Monaco
    "SC": 0.45,  # Seychelles
    "MH": 0.40,  # Marshall Islands
    "BZ": 0.45,  # Belize
    "AG": 0.40,  # Antigua and Barbuda
    "LC": 0.35,  # Saint Lucia
    "WS": 0.45,  # Samoa
}


def _build_combined_risk_table() -> dict[str, float]:
    """
    Build a combined risk table, taking the maximum risk score
    when a country appears in multiple lists.
    """
    combined: dict[str, float] = {}

    for source in [FATF_BLACKLIST, FATF_GREYLIST, EU_HIGH_RISK, TAX_HAVENS]:
        for country, score in source.items():
            combined[country] = max(combined.get(country, 0), score)

    return combined


# Pre-computed combined table
COUNTRY_RISK_SCORES: dict[str, float] = _build_combined_risk_table()


def get_country_risk_score(country_code: str | None) -> float:
    """
    Get the AML risk score for a country.

    Args:
        country_code: ISO 3166-1 alpha-2 country code, or None.

    Returns:
        Risk score between 0.0 (low) and 1.0 (highest).
        Unknown countries return 0.1 (baseline low risk).
        None returns 0.2 (unknown jurisdiction, slightly elevated).
    """
    if country_code is None:
        return 0.2  # Unknown jurisdiction is slightly risky

    return COUNTRY_RISK_SCORES.get(country_code.upper(), 0.1)


def is_high_risk_jurisdiction(country_code: str | None, threshold: float = 0.5) -> bool:
    """Check if a country is considered high-risk."""
    return get_country_risk_score(country_code) >= threshold


def get_risk_category(country_code: str | None) -> str:
    """
    Categorize a country by risk level.

    Returns: 'BLACKLISTED', 'HIGH', 'ELEVATED', 'LOW'
    """
    score = get_country_risk_score(country_code)
    if score >= 0.9:
        return "BLACKLISTED"
    elif score >= 0.6:
        return "HIGH"
    elif score >= 0.35:
        return "ELEVATED"
    else:
        return "LOW"


def list_all_high_risk_countries(threshold: float = 0.5) -> list[tuple[str, float, str]]:
    """
    List all countries above the risk threshold.

    Returns: List of (country_code, risk_score, risk_category) tuples.
    """
    return sorted(
        [
            (code, score, get_risk_category(code))
            for code, score in COUNTRY_RISK_SCORES.items()
            if score >= threshold
        ],
        key=lambda x: x[1],
        reverse=True,
    )
