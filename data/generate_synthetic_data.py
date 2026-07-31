"""
Génère un dataset synthétique de dossiers de sinistres (lunettes/lentilles)
pour l'entraînement du modèle de scoring de fraude.

Inspiré de la structure de features utilisée sur un pipeline réel de détection
de fraude optique en assurance santé (indicateurs de prix de monture,
delta DPEC/RC, flags cliniques, etc.), mais entièrement rejoué sur des
valeurs synthétiques — aucune donnée réelle n'est utilisée.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

fake = Faker("fr_FR")
rng = np.random.default_rng(42)

N_ROWS = 20_000
OUTPUT_PATH = Path(__file__).parent / "synthetic_claims.csv"


def generate_claims(n: int = N_ROWS) -> pd.DataFrame:
    is_fraud = rng.binomial(1, 0.12, size=n)  # ~12% de taux de fraude, réaliste

    df = pd.DataFrame({
        "claim_id": [fake.uuid4() for _ in range(n)],
        "age": rng.integers(5, 95, size=n),
        "frame_price": rng.normal(180, 60, size=n).clip(20, 800),
        "lens_price": rng.normal(220, 90, size=n).clip(20, 900),
        "dpec_declared": rng.normal(1.5, 0.6, size=n).clip(0, 6),
        "rc_declared": rng.normal(1.4, 0.6, size=n).clip(0, 6),
        "claim_day_of_week": rng.integers(0, 7, size=n),  # 6 = dimanche
        "days_since_last_claim": rng.exponential(180, size=n).astype(int),
        "provider_claim_count_30d": rng.poisson(3, size=n),
        "phone_number_valid": rng.binomial(1, 0.95, size=n),
        "free_text_note": [fake.sentence(nb_words=12) for _ in range(n)],
        "is_fraud": is_fraud,
    })

    # Signal volontairement faible et bruité : les fraudeurs ne se distinguent
    # pas nettement de la population normale, sinon la détection serait triviale.
    fraud_mask = df["is_fraud"] == 1
    n_fraud = fraud_mask.sum()

    # ~65% des fraudes ont un prix plus élevé (pas toutes, et pas énorme)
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

    # ~48% des fraudes surviennent le week-end (vs ~29% en base rate normale)
    weekend_signal = rng.binomial(1, 0.48, size=n_fraud).astype(bool)
    df.loc[fraud_mask, "claim_day_of_week"] = np.where(
        weekend_signal,
        rng.choice([5, 6], size=n_fraud),
        df.loc[fraud_mask, "claim_day_of_week"],
    )

    # ~30% des fraudes ont un numéro suspect (la plupart des dossiers
    # frauduleux ont une fiche administrative tout à fait normale)
    df.loc[fraud_mask, "phone_number_valid"] = np.where(
        rng.binomial(1, 0.30, size=n_fraud).astype(bool),
        0,
        df.loc[fraud_mask, "phone_number_valid"],
    )

    # ~35% des fraudes ont un prestataire en "burst" de réclamations
    burst_signal = rng.binomial(1, 0.35, size=n_fraud).astype(bool)
    df.loc[fraud_mask, "provider_claim_count_30d"] = np.where(
        burst_signal,
        df.loc[fraud_mask, "provider_claim_count_30d"] + rng.integers(3, 8, size=n_fraud),
        df.loc[fraud_mask, "provider_claim_count_30d"],
    )

    # ~2.5% de labels retournés : aucun dataset de fraude n'a un label parfait.
    flip_mask = rng.binomial(1, 0.025, size=n).astype(bool)
    df.loc[flip_mask, "is_fraud"] = 1 - df.loc[flip_mask, "is_fraud"]

    return df


if __name__ == "__main__":
    df = generate_claims()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"{len(df)} dossiers synthétiques générés -> {OUTPUT_PATH}")
    print(f"Taux de fraude: {df['is_fraud'].mean():.2%}")
