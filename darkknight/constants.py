"""
Global constants: bar times, limit rules, index mapping.
"""

# All 51 intraday 5-min bars: 09:25 (call auction) + 09:30-15:00
BAR_TIMES = [
    "09:25",
    "09:30", "09:35", "09:40", "09:45", "09:50", "09:55",
    "10:00", "10:05", "10:10", "10:15", "10:20", "10:25", "10:30",
    "10:35", "10:40", "10:45", "10:50", "10:55",
    "11:00", "11:05", "11:10", "11:15", "11:20", "11:25", "11:30",
    "13:00", "13:05", "13:10", "13:15", "13:20", "13:25", "13:30",
    "13:35", "13:40", "13:45", "13:50", "13:55",
    "14:00", "14:05", "14:10", "14:15", "14:20", "14:25", "14:30",
    "14:35", "14:40", "14:45", "14:50", "14:55",
    "15:00",
]

BAR_TIME_SET = set(BAR_TIMES)

# Map bar time string → integer index for fast comparison
BAR_TIME_INDEX = {t: i for i, t in enumerate(BAR_TIMES)}

# Limit-up/down rules by symbol prefix
# (sym_prefix, limit_pct)
LIMIT_RULES = {
    # ChiNext: 300xxx, 301xxx → ±20%
    "300": 0.20,
    "301": 0.20,
    # STAR Market: 688xxx → ±20%
    "688": 0.20,
    # ST: handled separately via name; default ±10%
}
DEFAULT_LIMIT = 0.10
ST_LIMIT = 0.05

# Index identifiers in indices.csv
INDEX_SSEC = ".SSEC"    # Shanghai Composite
INDEX_CNT = ".CNT"      # ChiNext composite
INDEX_STAR50 = ".STAR50"
INDEX_SZSC = ".SZSC"    # Shenzhen Component

# Sector proxy mapping by sym prefix → index used for excess return
SECTOR_INDEX_MAP = {
    "300": INDEX_CNT,
    "301": INDEX_CNT,
    "688": INDEX_STAR50,
    "600": INDEX_SSEC,
    "603": INDEX_SSEC,
    "000": INDEX_SZSC,
    "002": INDEX_SZSC,
}

MORNING_END = "11:30"
AFTERNOON_START = "13:00"
