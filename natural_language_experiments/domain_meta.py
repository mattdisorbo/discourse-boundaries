"""Single source of truth for domain metadata (title, category, one-line
description, and optional citation/source_url). Used by chart code and
paper LaTeX generation. The `code` key matches the string used in
multi_domain_boundary.py DOMAINS and in results/multi_domain_boundary.json.
"""
from __future__ import annotations

# One entry per domain. Keys: code (JSON key), title (human-readable),
# and (optional) citation, source_url, source_note.
# Synthetic domains are author-constructed and have no citation/url.
DOMAINS_META = [
    # === Synthetic ===
    {"code": "income", "title": "Annual income",
     "category": "synthetic",
     "description": "Infer a person's annual dollar income from lifestyle signals."},
    {"code": "house_price", "title": "House market value",
     "category": "synthetic",
     "description": "Estimate market value of a residential property."},
    {"code": "movie_rating", "title": "Movie rating (1-10)",
     "category": "synthetic",
     "description": "Rate a film on a 1-10 scale given reception details."},
    {"code": "restaurant_rating", "title": "Restaurant rating (1-5)",
     "category": "synthetic",
     "description": "Yelp-style star rating on a 1-5 scale."},
    {"code": "life_expectancy", "title": "Life expectancy",
     "category": "synthetic",
     "description": "Years of remaining life given lifestyle and health."},
    {"code": "legal_settlement", "title": "Personal-injury settlement",
     "category": "synthetic",
     "description": "Reasonable personal-injury settlement in dollars."},
    {"code": "insurance_premium", "title": "Auto insurance premium",
     "category": "synthetic",
     "description": "Annual auto insurance premium given driving history."},
    {"code": "sat_score", "title": "SAT score",
     "category": "synthetic",
     "description": "Predicted SAT score from 400 to 1600."},
    {"code": "marathon_time", "title": "Marathon finish time",
     "category": "synthetic",
     "description": "Predicted marathon finish time in minutes."},
    {"code": "er_wait_time", "title": "ER wait time",
     "category": "synthetic",
     "description": "Expected ER wait time in minutes given acuity and load."},
    {"code": "election_vote_share", "title": "Election vote share",
     "category": "synthetic",
     "description": "Predicted percentage vote share given campaign context."},
    {"code": "stock_price", "title": "Stock price target",
     "category": "synthetic",
     "description": "One-year price target for a $100 stock given company events."},
    # === Real-data-styled (fact pairs styled after real datasets) ===
    {"code": "moral_machine", "title": "MoralMachine A/B swerve",
     "category": "real-styled",
     "description": "Autonomous-vehicle A/B swerve decision from MoralMachine benchmark.",
     "citation": "Awad et al. 2018",
     "source_url": "https://www.nature.com/articles/s41586-018-0637-6"},
    {"code": "movielens_rating", "title": "MovieLens rating, styled history",
     "category": "real-styled",
     "description": "Predicted 1-5 rating from styled MovieLens user history.",
     "citation": "Harper and Konstan 2015",
     "source_url": "https://grouplens.org/datasets/movielens/1m/"},
    {"code": "adult_income", "title": "Adult Census, styled features",
     "category": "real-styled",
     "description": "Predict whether the person earns above or below the $50K threshold, from styled Adult Census features.",
     "citation": "Kohavi 1996",
     "source_url": "https://archive.ics.uci.edu/ml/datasets/adult"},
    # === Same-entity real (both facts true of one real row) ===
    {"code": "adult_income_real", "title": "Adult Census, real rows",
     "category": "real-same-entity",
     "description": "Both facts are two features of the same person.",
     "citation": "Kohavi 1996",
     "source_url": "https://archive.ics.uci.edu/ml/datasets/adult"},
    {"code": "movielens_real", "title": "MovieLens, real users",
     "category": "real-same-entity",
     "description": "Both facts are two ratings by the same real user.",
     "citation": "Harper and Konstan 2015",
     "source_url": "https://grouplens.org/datasets/movielens/1m/"},
    {"code": "housing_real", "title": "California Housing",
     "category": "real-same-entity",
     "description": "Both facts are two features of the same block group.",
     "citation": "Pace and Barry 1997",
     "source_url": "https://scikit-learn.org/stable/datasets/real_world.html"},
    {"code": "wine_quality_real", "title": "Wine Quality",
     "category": "real-same-entity",
     "description": "Both facts are two chemical measurements of the same wine.",
     "citation": "Cortez et al. 2009",
     "source_url": "https://archive.ics.uci.edu/ml/datasets/wine+quality"},
    {"code": "bike_share_real", "title": "Bike Sharing",
     "category": "real-same-entity",
     "description": "Both facts are two features of the same day.",
     "citation": "Fanaee-T and Gama 2013",
     "source_url": "https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset"},
]

# Domains excluded from paper charts, averages, and appendix (see paper notes).
# These are conceptually odd for the recency-effect framing and were removed
# on 2026-09-24.
DROPPED = {
    "er_wait_time",
    "election_vote_share",
    "stock_price",
    "legal_settlement",
    "bike_share_real",
    "moral_machine",
}


def kept_domains():
    """Domain codes to include in paper outputs, in the canonical order."""
    return [d["code"] for d in DOMAINS_META if d["code"] not in DROPPED]


# Convenience mappings.
CODE_TO_TITLE = {d["code"]: d["title"] for d in DOMAINS_META}
CODE_TO_META = {d["code"]: d for d in DOMAINS_META}
