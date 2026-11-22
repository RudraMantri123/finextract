"""The filer universe: large US companies across sectors.

The first eight are the FinGround tickers. CIKs are resolved from SEC's
company_tickers.json at build time (and cached), so they are not hard-coded.
"""

FINGROUND = ["AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "TSLA", "JPM", "KO"]

SECTORS: dict[str, list[str]] = {
    "tech": [
        "AAPL",
        "MSFT",
        "GOOGL",
        "NVDA",
        "META",
        "ORCL",
        "CSCO",
        "INTC",
        "IBM",
        "ADBE",
        "CRM",
        "QCOM",
        "TXN",
        "AMD",
    ],
    "consumer": ["AMZN", "TSLA", "KO", "WMT", "COST", "HD", "LOW", "TGT", "MCD", "NKE", "SBUX", "PG", "PEP"],
    "financials": ["JPM", "BAC", "WFC", "GS", "MS", "AXP"],
    "health": ["JNJ", "PFE", "MRK", "ABBV", "LLY", "UNH", "ABT", "TMO"],
    "energy_utilities": ["XOM", "CVX", "COP", "NEE", "DUK"],
    "industrials": ["CAT", "DE", "HON", "GE", "UPS", "LMT", "RTX", "MMM"],
    "communications": ["VZ", "T", "DIS", "CMCSA", "NFLX"],
}

TICKERS: list[str] = [t for group in SECTORS.values() for t in group]
SECTOR_OF: dict[str, str] = {t: s for s, group in SECTORS.items() for t in group}
