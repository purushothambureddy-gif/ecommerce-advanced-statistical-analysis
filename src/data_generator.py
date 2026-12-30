"""Reproducible realistic e-commerce dataset generator.

Creates a stratified, order-level cross-sectional dataset (one sampled order
per unique customer to satisfy the independence assumption required by
parametric and non-parametric inferential tests).

Key planted data-generating properties (documented transparently for synthetic
benchmarking and audit validation):
- Balanced 2 x 4 factorial design across ``membership_tier`` (Prime, Standard)
  and ``category`` (Electronics, Home & Kitchen, Apparel, Books & Media),
  n = 300 orders per cell (N = 2,400 total).
- Multiplicative (log-normal) ``order_value`` generating strong right skew and
  heteroscedasticity in raw USD, while ``log(order_value)`` is approximately
  normal and nearly homoscedastic across cells.
- Genuine Two-Way interaction: Prime lift varies strongly by category
  (largest in Electronics, moderate in Home & Kitchen, modest in Apparel,
  near-zero / non-significant in Books & Media).
- True null factor ``region`` (no planted AOV effect) to validate proper
  non-rejection interpretation.
- Right-skewed ``delivery_days`` with carrier-delay outliers and faster Prime
  fulfillment.
- Bounded [1.0, 5.0] ``customer_satisfaction`` with ceiling effects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

CATEGORIES: Tuple[str, ...] = (
    "Electronics",
    "Home & Kitchen",
    "Apparel",
    "Books & Media",
)
MEMBERSHIP_TIERS: Tuple[str, ...] = ("Prime", "Standard")
REGIONS: Tuple[str, ...] = ("North", "South", "East", "West")
DEVICE_TYPES: Tuple[str, ...] = ("Mobile", "Desktop", "Tablet")
ACQUISITION_CHANNELS: Tuple[str, ...] = (
    "Organic",
    "Email",
    "Paid Search",
    "Social",
)
PAYMENT_METHODS: Tuple[str, ...] = (
    "Credit Card",
    "Debit Card",
    "Digital Wallet",
    "BNPL",
)

# Log-space cell means (ln(USD)) and standard deviations for the 2 x 4 design
_CELL_LOG_PARAMS = {
    ("Standard", "Electronics"): (4.940, 0.37),    # GM ~ $139.77
    ("Prime", "Electronics"): (5.205, 0.38),       # GM ~ $182.18 (+30.3%)
    ("Standard", "Home & Kitchen"): (4.405, 0.36), # GM ~ $81.86
    ("Prime", "Home & Kitchen"): (4.585, 0.37),    # GM ~ $98.00 (+19.7%)
    ("Standard", "Apparel"): (4.060, 0.35),        # GM ~ $57.97
    ("Prime", "Apparel"): (4.165, 0.36),           # GM ~ $64.39 (+11.1%)
    ("Standard", "Books & Media"): (3.465, 0.34),  # GM ~ $31.98
    ("Prime", "Books & Media"): (3.485, 0.35),     # GM ~ $32.62 (+2.0%, near-null)
}

_BASE_MARGIN_RATES = {
    "Electronics": 0.23,
    "Home & Kitchen": 0.35,
    "Apparel": 0.47,
    "Books & Media": 0.31,
}

_CATEGORY_CSAT_ADJ = {
    "Electronics": -0.08,
    "Home & Kitchen": 0.04,
    "Apparel": 0.00,
    "Books & Media": 0.14,
}


def generate_ecommerce_dataset(
    n_per_cell: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible e-commerce orders dataset.

    Parameters
    ----------
    n_per_cell : int, default=300
        Orders generated per (membership_tier, category) cell.
        With 2 tiers and 4 categories, total rows = 8 * n_per_cell (2,400).
    seed : int, default=42
        Random seed for full reproducibility.

    Returns
    -------
    pd.DataFrame
        Clean transactional dataset with 17 columns and zero missing values.
    """
    if n_per_cell < 50:
        raise ValueError("n_per_cell must be at least 50 for stable inference.")

    rng = np.random.default_rng(seed)

    rows_tier = []
    rows_cat = []
    log_ov_list = []

    for tier in MEMBERSHIP_TIERS:
        for cat in CATEGORIES:
            mu_log, sigma_log = _CELL_LOG_PARAMS[(tier, cat)]
            rows_tier.extend([tier] * n_per_cell)
            rows_cat.extend([cat] * n_per_cell)
            log_ov_list.append(rng.normal(loc=mu_log, scale=sigma_log, size=n_per_cell))

    n_total = len(rows_tier)
    log_order_value_raw = np.concatenate(log_ov_list)
    order_value = np.round(np.maximum(np.exp(log_order_value_raw), 5.00), 2)

    membership_tier = np.array(rows_tier)
    category = np.array(rows_cat)

    # Shuffle order rows so file order carries no group sorting bias
    perm = rng.permutation(n_total)
    membership_tier = membership_tier[perm]
    category = category[perm]
    order_value = order_value[perm]

    # Unique IDs (1 order per sampled customer -> independent observations)
    order_ids = [f"ORD-{100001 + i}" for i in range(n_total)]
    cust_nums = rng.choice(np.arange(200001, 200001 + n_total * 5), size=n_total, replace=False)
    customer_ids = [f"CUST-{int(c)}" for c in cust_nums]

    # Order dates spanning FY 2025-07-01 to 2026-06-30 (365 days)
    day_offsets = rng.integers(0, 365, size=n_total)
    start_date = pd.Timestamp("2025-07-01")
    order_dates = (start_date + pd.to_timedelta(day_offsets, unit="D")).strftime("%Y-%m-%d")

    # Region (true null factor with respect to order value)
    region = rng.choice(REGIONS, size=n_total, p=[0.26, 0.25, 0.24, 0.25])
    device_type = rng.choice(DEVICE_TYPES, size=n_total, p=[0.56, 0.34, 0.10])
    acquisition_channel = rng.choice(
        ACQUISITION_CHANNELS, size=n_total, p=[0.36, 0.20, 0.28, 0.16]
    )
    payment_method = rng.choice(
        PAYMENT_METHODS, size=n_total, p=[0.44, 0.24, 0.22, 0.10]
    )

    # Discount percentage (category-realistic promo depth)
    discount_pct = np.zeros(n_total, dtype=int)
    for cat, probs in {
        "Electronics": [0.46, 0.22, 0.18, 0.09, 0.04, 0.01],
        "Home & Kitchen": [0.38, 0.20, 0.22, 0.12, 0.06, 0.02],
        "Apparel": [0.28, 0.16, 0.22, 0.18, 0.11, 0.05],
        "Books & Media": [0.52, 0.22, 0.16, 0.07, 0.02, 0.01],
    }.items():
        mask = category == cat
        discount_pct[mask] = rng.choice([0, 5, 10, 15, 20, 25], size=mask.sum(), p=probs)

    # Units purchased correlated modestly with log_order_value and category
    cat_lambda_base = {
        "Electronics": 0.35,
        "Home & Kitchen": 0.85,
        "Apparel": 1.15,
        "Books & Media": 1.25,
    }
    units_purchased = np.empty(n_total, dtype=int)
    log_ov_centered = np.log(order_value) - np.log(order_value).mean()
    for cat, lam_base in cat_lambda_base.items():
        mask = category == cat
        tier_boost = np.where(membership_tier[mask] == "Prime", 0.20, 0.0)
        lam = np.clip(lam_base + tier_boost + 0.25 * log_ov_centered[mask], 0.15, 5.0)
        units_purchased[mask] = 1 + rng.poisson(lam)

    # Right-skewed delivery days (Prime substantially faster, rare delay tails)
    delivery_days = np.empty(n_total, dtype=float)
    is_prime = membership_tier == "Prime"
    prime_delay = rng.gamma(shape=3.2, scale=0.42, size=is_prime.sum()) + 0.45
    prime_outlier_mask = rng.random(is_prime.sum()) < 0.035
    prime_delay[prime_outlier_mask] += rng.uniform(1.8, 4.5, size=prime_outlier_mask.sum())
    delivery_days[is_prime] = np.round(np.clip(prime_delay, 0.5, 10.0), 1)

    std_delay = rng.gamma(shape=3.8, scale=0.95, size=(~is_prime).sum()) + 1.25
    std_outlier_mask = rng.random((~is_prime).sum()) < 0.06
    std_delay[std_outlier_mask] += rng.uniform(2.5, 6.5, size=std_outlier_mask.sum())
    delivery_days[~is_prime] = np.round(np.clip(std_delay, 1.0, 16.0), 1)

    # Shipping cost (Prime mostly free; Standard free >= $75 threshold)
    shipping_cost = np.zeros(n_total, dtype=float)
    prime_exp = is_prime & (rng.random(n_total) < 0.06)
    shipping_cost[prime_exp] = 4.99

    std_paid = (~is_prime) & (order_value < 75.0)
    base_ship = np.where(
        category == "Electronics",
        9.99,
        np.where(category == "Home & Kitchen", 8.99, np.where(category == "Apparel", 6.99, 4.99)),
    )
    shipping_cost[std_paid] = base_ship[std_paid]

    # Gross margin (USD) consistent with category margin rate and applied discount
    margin_rate_base = np.array([_BASE_MARGIN_RATES[c] for c in category])
    effective_margin_rate = np.clip(
        margin_rate_base - 0.35 * (discount_pct / 100.0) + rng.normal(0.0, 0.025, size=n_total),
        0.05,
        0.70,
    )
    gross_margin_usd = np.round(order_value * effective_margin_rate, 2)

    # Customer satisfaction (bounded [1.0, 5.0], ceiling-skewed, responds to delivery speed)
    cat_csat = np.array([_CATEGORY_CSAT_ADJ[c] for c in category])
    latent_csat = (
        3.96
        + np.where(is_prime, 0.14, 0.0)
        + cat_csat
        - 0.10 * (delivery_days - 3.2)
        + rng.normal(0.0, 0.56, size=n_total)
    )
    customer_satisfaction = np.round(np.clip(latent_csat, 1.0, 5.0), 1)

    # Return indicator (higher for Apparel, slightly higher for slower delivery)
    return_logit = (
        -2.35
        + np.where(category == "Apparel", 0.95, 0.0)
        + np.where(category == "Electronics", 0.25, 0.0)
        + np.where(category == "Books & Media", -0.60, 0.0)
        + 0.08 * (delivery_days - 3.2)
        - 0.25 * (customer_satisfaction - 4.0)
    )
    return_prob = 1.0 / (1.0 + np.exp(-return_logit))
    is_returned = (rng.random(n_total) < return_prob).astype(int)

    df = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_id": customer_ids,
            "order_date": order_dates,
            "region": region,
            "category": category,
            "membership_tier": membership_tier,
            "device_type": device_type,
            "acquisition_channel": acquisition_channel,
            "payment_method": payment_method,
            "units_purchased": units_purchased,
            "discount_pct": discount_pct,
            "shipping_cost": shipping_cost,
            "order_value": order_value,
            "delivery_days": delivery_days,
            "gross_margin_usd": gross_margin_usd,
            "customer_satisfaction": customer_satisfaction,
            "is_returned": is_returned,
        }
    )

    return df


def write_data_dictionary(output_path: Path, df: pd.DataFrame) -> None:
    """Write a markdown data dictionary describing every column and DGP design."""
    content = f"""# E-Commerce Orders Data Dictionary

**File:** `data/ecommerce_orders.csv`  
**Rows:** {len(df):,}  
**Columns:** {df.shape[1]}  
**Granularity:** One unique order per unique customer (strictly independent cross-sectional sample)  
**Date Range:** {df['order_date'].min()} to {df['order_date'].max()}  
**Origin:** Synthetic dataset generated reproducibly via `src/data_generator.py` (`seed=42`)

| Column | Type | Unit / Values | Description |
| :--- | :--- | :--- | :--- |
| `order_id` | string | `ORD-100001`..`ORD-{100000 + len(df)}` | Unique order identifier |
| `customer_id` | string | `CUST-######` | Unique customer identifier (1 sampled order per customer) |
| `order_date` | date | `YYYY-MM-DD` | Order placement date (FY 2025-07-01 to 2026-06-30) |
| `region` | categorical | North, South, East, West | Shipping region (true-null factor for order value) |
| `category` | categorical | Electronics, Home & Kitchen, Apparel, Books & Media | Primary merchandise category (600 orders each) |
| `membership_tier` | categorical | Prime, Standard | Customer membership status at purchase (1,200 orders each) |
| `device_type` | categorical | Mobile, Desktop, Tablet | Checkout device |
| `acquisition_channel` | categorical | Organic, Email, Paid Search, Social | Session attribution channel |
| `payment_method` | categorical | Credit Card, Debit Card, Digital Wallet, BNPL | Tender type used at checkout |
| `units_purchased` | integer | >= 1 | Item quantity in order |
| `discount_pct` | integer | 0, 5, 10, 15, 20, 25 (%) | Promotional discount percentage applied |
| `shipping_cost` | float | USD | Shipping fee charged (`$0` Prime standard; free Standard >= `$75`) |
| `order_value` | float | USD (`>= $5.00`) | Gross order merchandise value (log-normal right-skewed) |
| `delivery_days` | float | days | Elapsed order-to-doorstep fulfillment time (right-skewed) |
| `gross_margin_usd` | float | USD | Estimated gross margin after discount adjustments |
| `customer_satisfaction` | float | 1.0 to 5.0 | Post-delivery CSAT score (bounded, ceiling-skewed) |
| `is_returned` | integer | 0 or 1 | Return indicator (`1` = returned) |

## Design Note on Observational Limits

This dataset simulates an **observational cross-section** of orders. Because `membership_tier` is self-selected rather than randomly assigned in real marketplaces, statistical differences between Prime and Standard quantify **associations**, not causal treatment effects.
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def save_dataset(
    output_csv: Path,
    dictionary_path: Path | None = None,
    n_per_cell: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate and persist dataset CSV and optional data dictionary."""
    df = generate_ecommerce_dataset(n_per_cell=n_per_cell, seed=seed)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    if dictionary_path is not None:
        write_data_dictionary(dictionary_path, df)
    return df
