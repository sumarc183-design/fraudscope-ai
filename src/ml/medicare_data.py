"""
Public Medicare activity of US practitioners, with later exclusions for fraud.

Two official sources, downloaded to data/public/medicare/ (not versioned):
- CMS, "Medicare Physician & Other Practitioners - by Provider": one row per
  practitioner and year (services, patients, amounts, specialty);
- HHS-OIG, List of Excluded Individuals/Entities (LEIE): who is excluded from
  federal health programmes, when and why.

One example = one individual practitioner and one activity year Y. The label is
1 if the practitioner is excluded for a fraud-related reason in Y+1 to Y+3.
Practitioners already excluded by the end of Y are left out.

Limits of the label:
- an exclusion is an administrative or court outcome, not "fraud detected", and
  most fraud never leads to one;
- most LEIE rows have no NPI and cannot be matched: some 0 labels are wrong;
- the LEIE lists current exclusions only, so reinstated people are missing.

Names, addresses, states and patient race, sex and income (dual eligibility)
are never read. The NPI is only used to join the two sources.

Run: python -m src.ml.medicare_data
"""

from __future__ import annotations

import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "public" / "medicare"
LEIE_URL = "https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv"
CMS_FILES = "https://data.cms.gov/sites/default/files/"
PROVIDER_FILES = {
    2013: "2025-11/4fe919a0-94d4-4681-b076-4106f3766eef/MUP_PHY_R25_P05_V20_D13_Prov.csv",
    2014: "2025-11/da4b3b2b-1ee2-4e25-b2fe-012b880afd37/MUP_PHY_R25_P05_V20_D14_Prov.csv",
    2015: "2025-11/efb7e2f9-b903-4f54-b57f-742f436c316f/MUP_PHY_R25_P05_V20_D15_Prov.csv",
    2016: "2025-11/e4cd28e1-2d05-4f33-b232-f32b5bebc153/MUP_PHY_R25_P05_V20_D16_Prov.csv",
    2017: "2025-11/b7e195ce-710d-4584-8293-787ffc38b017/MUP_PHY_R25_P07_V20_D17_Prov.csv",
    2018: "2025-11/57ea60f2-ef4b-46f2-8778-c7a50fab1737/MUP_PHY_R25_P07_V20_D18_Prov.csv",
    2019: "2025-11/ac110c46-3429-4f3c-9348-56f0a5312cb8/MUP_PHY_R25_P07_V20_D19_Prov.csv",
    2020: "2025-11/056e8c6b-7e39-4945-b9a4-52d0a1cbbb9a/MUP_PHY_R25_P07_V20_D20_Prov.csv",
    # 2021 and 2022 are skipped: their label window overlaps the one of the 2023 test.
    2023: "2025-04/22edfd1e-d17a-4478-ad6b-92cac2a5a3c4/MUP_PHY_R25_P05_V20_D23_Prov.csv",
}

# 1128(a)(1): conviction for a programme-related crime; 1128(a)(3): felony conviction for
# health care fraud; 1128(b)(7): fraud and kickbacks. Licence losses, patient abuse and
# drug offences are other reasons, not counted here.
FRAUD_REASONS = {"1128a1", "1128a3", "1128b7"}
HORIZON_YEARS = 3

TEXT_COLUMNS = {
    "Rndrng_NPI": "npi", "Rndrng_Prvdr_Ent_Cd": "entity", "Rndrng_Prvdr_Type": "specialty",
}
NUMBER_COLUMNS = {
    "Tot_HCPCS_Cds": "procedures", "Tot_Benes": "patients", "Tot_Srvcs": "services",
    "Tot_Sbmtd_Chrg": "charged", "Tot_Mdcr_Alowd_Amt": "allowed", "Tot_Mdcr_Pymt_Amt": "paid",
    "Drug_Mdcr_Pymt_Amt": "drug_paid", "Bene_Avg_Age": "patient_age",
    "Bene_Avg_Risk_Scre": "patient_risk",
}


def download(url: str, path: Path, attempts: int = 4) -> None:
    """Whole file or nothing: a cut connection starts again, a short file is refused."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as file:
                shutil.copyfileobj(response, file, 1024 * 1024)
                expected = response.headers.get("Content-Length")
            if expected and partial.stat().st_size != int(expected):
                raise ConnectionError(f"{path.name}: incomplete download")
            partial.replace(path)
            return
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def load_exclusions(path: Path) -> pd.DataFrame:
    """One row per NPI: year of the first exclusion, and of the first one for fraud."""
    rows = pd.read_csv(path, dtype=str, usecols=["NPI", "EXCLTYPE", "EXCLDATE"])
    rows = rows[rows["NPI"].fillna("").str.strip("0 ") != ""]
    rows["year"] = rows["EXCLDATE"].str[:4].astype(int)
    fraud = rows[rows["EXCLTYPE"].str.strip().isin(FRAUD_REASONS)]
    return pd.DataFrame({
        "excluded_year": rows.groupby("NPI")["year"].min(),
        "fraud_year": fraud.groupby("NPI")["year"].min(),
    })


def label_practitioners(activity: pd.DataFrame, exclusions: pd.DataFrame, year: int) -> pd.DataFrame:
    """Adds the label; drops organisations and practitioners excluded by the end of `year`."""
    df = activity[activity["entity"] == "I"].join(exclusions, on="npi")
    df = df[~(df["excluded_year"] <= year)]
    fraud = df["fraud_year"].between(year + 1, year + HORIZON_YEARS)
    return df.assign(year=year, label=fraud.astype(int)).drop(
        columns=["entity", "excluded_year", "fraud_year"]
    )


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios, then the rank of each value among the same specialty and year.

    Ranks only use the activity of that year, never the labels, and stay
    comparable over time when prices or volumes move.
    """
    df = df.assign(
        services_per_patient=df["services"] / df["patients"],
        paid_per_patient=df["paid"] / df["patients"],
        paid_per_service=df["paid"] / df["services"],
        charged_to_allowed=df["charged"] / df["allowed"],
        drug_share=(df["drug_paid"] / df["paid"]),
    ).replace([np.inf, -np.inf], np.nan)
    groups = df.groupby(["year", "specialty"])
    for column in RANKED:
        df[f"{column}_rank"] = groups[column].rank(pct=True)
    return df


RANKED = [
    "procedures", "patients", "services", "paid", "services_per_patient", "paid_per_patient",
    "paid_per_service", "charged_to_allowed", "patient_age", "patient_risk",
]


def prepare_year(year: int, exclusions: pd.DataFrame, data_dir: Path = DATA_DIR) -> Path:
    """Parquet of one year; the 500 MB source file is deleted once converted."""
    output = data_dir / f"practitioners_{year}.parquet"
    if not output.exists():
        source = data_dir / f"provider_{year}.csv"
        if not source.exists():
            download(CMS_FILES + PROVIDER_FILES[year], source)
        raw = pd.read_csv(source, usecols=[*TEXT_COLUMNS, *NUMBER_COLUMNS], encoding="latin-1",
                          dtype={column: str for column in TEXT_COLUMNS}, thousands=",")
        activity = raw.rename(columns={**TEXT_COLUMNS, **NUMBER_COLUMNS})
        add_features(label_practitioners(activity, exclusions, year)).to_parquet(output, index=False)
        source.unlink()
    return output


def main() -> None:
    leie = DATA_DIR / "leie.csv"
    if not leie.exists():
        download(LEIE_URL, leie)
    exclusions = load_exclusions(leie)
    for year in PROVIDER_FILES:
        df = pd.read_parquet(prepare_year(year, exclusions), columns=["label", "specialty"])
        print(f"{year}: {len(df):,} practitioners, {df['specialty'].nunique()} specialties, "
              f"{df['label'].sum()} excluded for fraud within {HORIZON_YEARS} years", flush=True)


if __name__ == "__main__":
    main()
