"""Offline tests of the Medicare benchmark, on a few invented practitioners."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.ml import medicare_benchmark as benchmark
from src.ml import medicare_data as data


@pytest.fixture
def exclusions(tmp_path):
    path = tmp_path / "leie.csv"
    pd.DataFrame(
        [("1", "1128a1", "20200115"), ("2", "1128b4", "20200115"), ("3", "1128a1", "20170301"),
         ("4", "1128b7  ", "20230101"), ("0000000000", "1128a1", "20200115")],
        columns=["NPI", "EXCLTYPE", "EXCLDATE"],
    ).to_csv(path, index=False)
    return data.load_exclusions(path)


def test_label_is_a_later_exclusion_for_fraud_within_the_horizon(exclusions):
    activity = pd.DataFrame({"npi": list("123456"), "entity": list("IIIIIO")})

    labels = data.label_practitioners(activity, exclusions, 2018).set_index("npi")["label"]

    # 2: licence loss; 3: already excluded, left out; 4: after the horizon; 6: organisation
    assert labels.to_dict() == {"1": 1, "2": 0, "4": 0, "5": 0}


def test_unknown_npi_is_not_used_as_an_identifier(exclusions):
    assert "0000000000" not in exclusions.index


def test_training_labels_are_closed_before_the_scored_year_ends():
    for year in [*benchmark.DEVELOPMENT_YEARS, benchmark.TEST_YEAR]:
        assert max(benchmark.training_years(year)) + data.HORIZON_YEARS <= year
    # development never sees a label from the window of the final test
    assert max(benchmark.DEVELOPMENT_YEARS) + data.HORIZON_YEARS <= benchmark.TEST_YEAR


def test_personal_fields_are_never_read():
    read = " ".join([*data.TEXT_COLUMNS, *data.NUMBER_COLUMNS])
    for field in ("Name", "St1", "State", "Zip", "Race", "Feml", "Male", "Dual"):
        assert field not in read
    assert not any("npi" in columns for columns in benchmark.FEATURE_SETS.values())


def test_mean_percentile_of_the_positives_is_the_auc():
    rng = np.random.default_rng(0)
    y_true, scores = rng.integers(0, 2, 200), rng.integers(0, 10, 200)

    assert benchmark.positive_percentiles(y_true, scores).mean() == pytest.approx(
        roc_auc_score(y_true, scores)
    )


def test_interrupted_download_leaves_no_file(tmp_path, monkeypatch):
    def cut(*args, **kwargs):
        raise ConnectionResetError

    monkeypatch.setattr(data.urllib.request, "urlopen", cut)
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)

    with pytest.raises(ConnectionResetError):
        data.download("https://example.org/file.csv", tmp_path / "file.csv")
    assert not (tmp_path / "file.csv").exists()
