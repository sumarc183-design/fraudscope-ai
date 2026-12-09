"""
Generates a synthetic dataset of claims (glasses/lenses) to train the fraud
scoring model.

Inspired by the feature structure of a real optical fraud detection pipeline
in health insurance (frame price indicators, DPEC/RC delta, clinical flags,
etc.), but entirely replayed on synthetic values — no real data is used.
"""

import uuid
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 20_000
OUTPUT_PATH = Path(__file__).parent / "synthetic_claims.csv"


def generate_claims(n: int = N_ROWS, rng: np.random.Generator | None = None,
                    with_text: bool = True) -> pd.DataFrame:
    """`with_text=False` skips the free-text note and Faker (not installed in the
    online demo); the numeric columns are drawn the same way."""
    rng = np.random.default_rng(42) if rng is None else rng
    if with_text:
        from faker import Faker

        fake = Faker("fr_FR")
        claim_ids = [fake.uuid4() for _ in range(n)]
    else:
        claim_ids = [str(uuid.UUID(bytes=rng.bytes(16), version=4)) for _ in range(n)]
    is_fraud = rng.binomial(1, 0.12, size=n)  # ~12% fraud rate, realistic

    df = pd.DataFrame({
        "claim_id": claim_ids,
        "age": rng.integers(5, 95, size=n),
        "frame_price": rng.normal(180, 60, size=n).clip(20, 800),
        "lens_price": rng.normal(220, 90, size=n).clip(20, 900),
        "dpec_declared": rng.normal(1.5, 0.6, size=n).clip(0, 6),
        "rc_declared": rng.normal(1.4, 0.6, size=n).clip(0, 6),
        "claim_day_of_week": rng.integers(0, 7, size=n),  # 6 = Sunday
        "days_since_last_claim": rng.exponential(180, size=n).astype(int),
        "provider_claim_count_30d": rng.poisson(3, size=n),
        "phone_number_valid": rng.binomial(1, 0.95, size=n),
        "is_fraud": is_fraud,
    })
    if with_text:
        df.insert(10, "free_text_note", [fake.sentence(nb_words=12) for _ in range(n)])

    # Deliberately weak and noisy signal: fraudsters do not stand out clearly
    # from the normal population, otherwise detection would be trivial.
    fraud_mask = df["is_fraud"] == 1
    n_fraud = fraud_mask.sum()

    # ~65% of frauds have a higher price (not all of them, and not by much)
    price_signal = rng.binomial(1, 0.65, size=n_fraud).astype(bool)
    df.loc[fraud_mask, "frame_price"] = np.where(
        price_signal,
        df.loc[fraud_mask, "frame_price"] * rng.uniform(1.10, 1.45, size=n_fraud),
        df.loc[fraud_mask, "frame_price"],
    )
    df.loc[fraud_mask, "lens_price"] = np.where(
        price_signal,
        df.loc[fraud_mask, "lens_price"] * rng.uniform(1.10, 1.40, size=n_fraud),
        df.loc[fraud_mask, "lens_price"],
    )

    # ~48% of frauds happen at the weekend (vs a ~29% normal base rate)
    weekend_signal = rng.binomial(1, 0.48, size=n_fraud).astype(bool)
    df.loc[fraud_mask, "claim_day_of_week"] = np.where(
        weekend_signal,
        rng.choice([5, 6], size=n_fraud),
        df.loc[fraud_mask, "claim_day_of_week"],
    )

    # ~30% of frauds have a suspicious phone number (most fraudulent claims
    # have a perfectly normal administrative record)
    df.loc[fraud_mask, "phone_number_valid"] = np.where(
        rng.binomial(1, 0.30, size=n_fraud).astype(bool),
        0,
        df.loc[fraud_mask, "phone_number_valid"],
    )

    # ~35% of frauds have a provider in a claims "burst"
    burst_signal = rng.binomial(1, 0.35, size=n_fraud).astype(bool)
    df.loc[fraud_mask, "provider_claim_count_30d"] = np.where(
        burst_signal,
        df.loc[fraud_mask, "provider_claim_count_30d"] + rng.integers(3, 8, size=n_fraud),
        df.loc[fraud_mask, "provider_claim_count_30d"],
    )

    # ~2.5% of labels flipped: no fraud dataset has perfect labels.
    flip_mask = rng.binomial(1, 0.025, size=n).astype(bool)
    df.loc[flip_mask, "is_fraud"] = 1 - df.loc[flip_mask, "is_fraud"]

    return df


if __name__ == "__main__":
    df = generate_claims()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"{len(df)} synthetic claims generated -> {OUTPUT_PATH}")
    print(f"Fraud rate: {df['is_fraud'].mean():.2%}")
