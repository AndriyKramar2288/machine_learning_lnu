"""Synthetic dataset of second-hand / antiquarian book listings + shared validation.

Target: ``price`` (EUR). 41 features: 22 numeric, 9 categorical, 10 binary flags.
Price is generated from non-linear effects, interactions, city effects and noise.
Views / wishlist counts depend on demand and rating only (not on price -> no leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "price"
CURRENT_YEAR = 2026

# city: (country, lat, lon, price multiplier, cost-of-living index)
CITIES = {
    "Lviv": ("Ukraine", 49.84, 24.03, 0.55, 38), "Kyiv": ("Ukraine", 50.45, 30.52, 0.65, 45),
    "Krakow": ("Poland", 50.06, 19.94, 0.85, 55), "Prague": ("Czechia", 50.08, 14.44, 0.95, 62),
    "Vienna": ("Austria", 48.21, 16.37, 1.20, 78), "Berlin": ("Germany", 52.52, 13.40, 1.15, 75),
    "Paris": ("France", 48.86, 2.35, 1.30, 85), "Amsterdam": ("Netherlands", 52.37, 4.90, 1.25, 82),
    "Lisbon": ("Portugal", 38.72, -9.14, 0.90, 60), "Edinburgh": ("UK", 55.95, -3.19, 1.15, 80),
}
GENRES = {"Fiction": 6, "Poetry": 7, "History": 9, "Science": 10, "Philosophy": 9, "Art": 14,
          "Children": 5, "Cooking": 7, "Travel": 8, "Botany": 11, "Biography": 7, "Classics": 10}
CONDITIONS = {"poor": 0.4, "fair": 0.65, "good": 1.0, "very_good": 1.35, "fine": 1.8}
TIERS = {"indie": 0.95, "mid": 1.0, "major": 1.1, "academic": 1.05}

CAT = {
    "city": list(CITIES), "country": sorted({v[0] for v in CITIES.values()}),
    "genre": list(GENRES), "language": ["Ukrainian", "English", "German", "French", "Polish", "Czech"],
    "binding": ["Hardcover", "Paperback", "Leather"], "condition": list(CONDITIONS),
    "publisher_tier": list(TIERS), "seller_type": ["private", "bookshop", "auction_house"],
    "season_listed": ["winter", "spring", "summer", "autumn"],
}
NUM = {  # plausible (min, max) -> used for validation and API schema
    "pub_year": (1700, 2026), "pages": (10, 3000), "weight_g": (20, 5000), "height_cm": (5, 60),
    "print_run": (1, 2_000_000), "num_illustrations": (0, 2000), "author_awards": (0, 50),
    "author_books": (1, 500), "avg_rating": (1, 5), "ratings_count": (0, 5_000_000),
    "edition_number": (1, 50), "reprints": (0, 50), "shop_rating": (1, 5),
    "seller_reviews": (0, 100_000), "days_listed": (0, 3650), "views": (0, 1_000_000),
    "wishlist_count": (0, 100_000), "city_lat": (-90, 90), "city_lon": (-180, 180),
    "cost_of_living_idx": (0, 200), "eur_inflation_pct": (-5, 30), "collector_demand_idx": (0, 100),
}
BIN = ["has_dust_jacket", "signed", "first_edition", "color_plates", "in_series", "has_bookplate",
       "has_annotations", "water_damage", "is_translation", "award_winner"]
ALL_FEATURES = list(CAT) + list(NUM) + BIN


def generate(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    """Generate ``n`` synthetic listings."""
    rng = np.random.default_rng(seed)
    city = rng.choice(list(CITIES), n)
    info = np.array([CITIES[c] for c in city], dtype=object)
    genre = rng.choice(list(GENRES), n)
    binding = rng.choice(CAT["binding"], n, p=[0.45, 0.5, 0.05])
    condition = rng.choice(CAT["condition"], n, p=[0.05, 0.2, 0.4, 0.25, 0.1])
    pub_year = np.clip(CURRENT_YEAR - rng.gamma(2.2, 18, n), 1850, 2025).astype(int)
    age = CURRENT_YEAR - pub_year
    pages = np.clip(rng.lognormal(5.6, 0.45, n), 40, 1200).round()
    height = np.clip(rng.normal(21, 3, n), 12, 32).round(1)
    weight = np.clip(pages * rng.normal(1.6, 0.2, n) * np.where(binding == "Hardcover", 1.3, 1) + height * 5, 30, 4000).round()
    print_run = np.clip(rng.lognormal(8.3, 1.3, n) * np.exp(-age / 150), 100, 500000).round()
    visual = np.isin(genre, ["Art", "Children", "Botany"])
    n_ill = rng.poisson(np.where(visual, 60, 5))
    awards = rng.poisson(0.6, n)
    rating = np.clip(rng.normal(3.9, 0.4, n), 1, 5).round(2)
    demand = np.clip(rng.normal(50, 15, n) + np.where(visual, 8, 0), 0, 100).round(1)
    edition = 1 + rng.poisson(0.8, n)
    has = lambda p: (rng.random(n) < p).astype(int)  # noqa: E731
    first_ed = ((edition == 1) & (rng.random(n) < 0.7)).astype(int)
    signed, water, annot = has(0.04), has(0.05), has(0.15)
    jacket = ((binding == "Hardcover") & (rng.random(n) < 0.6)).astype(int)
    color = (rng.random(n) < np.where(visual, 0.5, 0.1)).astype(int)
    tier = rng.choice(CAT["publisher_tier"], n, p=[0.2, 0.4, 0.3, 0.1])
    views = rng.poisson(20 + 5 * rating + 0.3 * demand)

    df = pd.DataFrame({
        "city": city, "country": info[:, 0], "genre": genre, "language": rng.choice(CAT["language"], n, p=[.3, .3, .12, .1, .1, .08]),
        "binding": binding, "condition": condition, "publisher_tier": tier,
        "seller_type": rng.choice(CAT["seller_type"], n, p=[.45, .45, .1]),
        "season_listed": rng.choice(CAT["season_listed"], n),
        "pub_year": pub_year, "pages": pages, "weight_g": weight, "height_cm": height, "print_run": print_run,
        "num_illustrations": n_ill, "author_awards": awards, "author_books": 1 + rng.poisson(8, n),
        "avg_rating": rating, "ratings_count": np.clip(rng.lognormal(5, 1.5, n), 0, 1e6).round(),
        "edition_number": edition, "reprints": rng.poisson(1.2, n),
        "shop_rating": np.clip(rng.normal(4.5, 0.3, n), 1, 5).round(2),
        "seller_reviews": np.clip(rng.lognormal(4, 1.3, n), 0, 1e5).round(),
        "days_listed": rng.exponential(40, n).round(), "views": views, "wishlist_count": rng.poisson(views * 0.05),
        "city_lat": info[:, 1].astype(float), "city_lon": info[:, 2].astype(float),
        "cost_of_living_idx": info[:, 4].astype(float) + rng.normal(0, 2, n).round(1),
        "eur_inflation_pct": rng.normal(4, 1.5, n).round(2), "collector_demand_idx": demand,
        "has_dust_jacket": jacket, "signed": signed, "first_edition": first_ed, "color_plates": color,
        "in_series": has(0.25), "has_bookplate": has(0.08), "has_annotations": annot, "water_damage": water,
        "is_translation": has(0.3), "award_winner": (rng.random(n) < np.clip(0.05 + 0.04 * awards, 0, 0.6)).astype(int),
    })

    price = (
        np.array([GENRES[g] for g in genre]) * (0.8 + 0.4 * demand / 100)
        * (1 + 1.2 * (1 - np.exp(-age / 70)))                       # saturating age effect
        * np.array([CONDITIONS[c] for c in condition])
        * (1 + 3 / (1 + print_run / 4000))                           # rarity (small print run)
        * np.where(first_ed == 1, np.where(age > 50, 2.8, 1.4), 1)  # first edition x age interaction
        * np.where(signed == 1, 1.5 + 0.3 * np.minimum(awards, 5), 1)  # signed x awards interaction
        * (1 + 0.35 * jacket) * (1 - 0.25 * water - 0.1 * annot)
        * (1 + 0.3 * color * visual) * (pages / 300) ** 0.3
        * (1 + 0.12 * (rating - 3.5)) * np.array([TIERS[t] for t in tier])
        * np.array([CITIES[c][3] for c in city])
        * np.exp(rng.normal(0, 0.15, n))                             # multiplicative noise
    )
    df[TARGET] = np.clip(price, 1, 5000).round(2)

    for col, p in [("avg_rating", .02), ("weight_g", .02), ("print_run", .03), ("condition", .01)]:
        df.loc[rng.random(n) < p, col] = np.nan                      # realistic missing values
    return df


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw records (shared by API and tests) and return columns in canonical order."""
    unknown = set(df.columns) - set(ALL_FEATURES) - {TARGET}
    if unknown:
        raise ValueError(f"Unknown features: {sorted(unknown)}")
    df = df.reindex(columns=ALL_FEATURES + ([TARGET] if TARGET in df else [])).copy()
    for c, (lo, hi) in NUM.items():
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if ((df[c] < lo) | (df[c] > hi)).any():
            raise ValueError(f"'{c}' must be within [{lo}, {hi}]")
    for c, allowed in CAT.items():
        col = df[c].astype(object)
        bad = set(col.dropna()) - set(allowed)
        if bad:
            raise ValueError(f"Invalid value(s) {sorted(bad)} for '{c}'. Allowed: {allowed}")
        df[c] = col.where(col.notna(), np.nan)
    for c in BIN:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if (~df[c].dropna().isin([0, 1])).any():
            raise ValueError(f"'{c}' must be 0 or 1")
    return df
