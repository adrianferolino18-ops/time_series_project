"""Shared settings for the API and the evaluation script."""
UNIT = "metric tons"

# PLACEHOLDER thresholds: replace with the sourced buffer/critical levels (the paper says they are set
# outside the study, Delimitation 4). Cite the source in Chapter 3 or 4.
SECTORS = {
    "household": {"label": "Household", "threshold": 100_000},
    "commercial": {"label": "Commercial", "threshold": 150_000},
    "nfa": {"label": "NFA", "threshold": 287_000},
}
WATCH_MARGIN = 0.10  # "watch" if the forecast is within 10% above the threshold

# Policy periods from the paper (2019 is the transition year and is excluded from both)
PRE_RTL_END = "2018-12-01"
POST_RTL_START = "2020-01-01"
