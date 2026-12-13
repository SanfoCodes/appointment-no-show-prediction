"""Small checks on the building blocks. They use made-up data, so they run without the download."""
import numpy as np
import pandas as pd
import pytest

from src import config, data, features, metrics, models


def _raw(rows):
    """Rows in the layout of the source file."""
    base = {"Gender": "F", "Age": 30, "Neighbourhood": "CENTRO", "Scholarship": 0, "Hipertension": 0, "Diabetes": 0, "Alcoholism": 0, "Handcap": 0, "SMS_received": 0}
    return pd.DataFrame([{**base, "AppointmentID": i, **row} for i, row in enumerate(rows)])


def _row(patient, booked, day, no_show, **extra):
    return {"PatientId": patient, "ScheduledDay": f"{booked}T09:00:00Z", "AppointmentDay": f"{day}T00:00:00Z", "No-show": "Yes" if no_show else "No", **extra}


def test_clean_drops_impossible_rows_and_computes_lead_days():
    raw = _raw([
        _row("1", "2016-05-02", "2016-05-05", False),
        _row("2", "2016-05-06", "2016-05-05", False),          # booked after the appointment
        _row("3", "2016-05-02", "2016-05-02", True, Age=-1),   # impossible age
    ])
    df = data.clean(raw)
    assert len(df) == 1
    assert df["lead_days"].iloc[0] == 3
    assert df["no_show"].iloc[0] == 0


def test_history_only_counts_earlier_days():
    raw = _raw([
        _row("1", "2016-05-01", "2016-05-02", True),
        _row("1", "2016-05-01", "2016-05-04", False),
        _row("1", "2016-05-01", "2016-05-04", True),    # second appointment on the same day
        _row("1", "2016-05-01", "2016-05-09", True),
        _row("2", "2016-05-01", "2016-05-09", False),
    ])
    df = features.build(data.clean(raw))
    first = df[(df["patient_id"] == "1") & (df["appointment_day"] == "2016-05-02")].iloc[0]
    assert (first["prior_appointments"], first["prior_no_shows"], first["prior_no_show_rate"]) == (0, 0, -1.0)
    same_day = df[(df["patient_id"] == "1") & (df["appointment_day"] == "2016-05-04")]
    # Both appointments on May 4 see only May 2, never each other.
    assert (same_day["prior_appointments"] == 1).all() and (same_day["prior_no_shows"] == 1).all()
    assert (same_day["appointments_that_day"] == 2).all()
    last = df[(df["patient_id"] == "1") & (df["appointment_day"] == "2016-05-09")].iloc[0]
    assert (last["prior_appointments"], last["prior_no_shows"]) == (3, 2)
    assert last["prior_no_show_rate"] == pytest.approx(2 / 3)
    other = df[df["patient_id"] == "2"].iloc[0]
    assert other["prior_appointments"] == 0


def test_personal_characteristics_are_not_model_inputs():
    for column in features.NOT_USED:
        assert column not in features.FEATURES


def test_split_is_by_date():
    days = pd.date_range("2016-05-20", "2016-06-05")
    df = pd.DataFrame({"appointment_day": days})
    train, test = data.split(df)
    assert train["appointment_day"].max() < pd.Timestamp(config.TEST_START) <= test["appointment_day"].min()
    fit_part, valid_part = data.split_validation(train)
    assert fit_part["appointment_day"].max() < valid_part["appointment_day"].min()


def test_call_list_counts():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    table = metrics.call_list(y, score, [0.2, 0.5])
    assert table["patients_called"].tolist() == [2, 5]
    assert table["no_shows_reached"].tolist() == [2, 3]
    assert table["share_of_no_shows_reached"].tolist() == [pytest.approx(2 / 3, abs=1e-3), 1.0]
    assert table["lift_over_random"].iloc[0] == pytest.approx(1.0 / 0.3, abs=0.01)


def test_daily_forecast_adds_up_probabilities():
    table = metrics.daily_forecast(["a", "a", "b"], [1, 0, 1], [0.5, 0.25, 0.4])
    assert table["expected_no_shows"].tolist() == [0.75, 0.4]
    assert table["actual_no_shows"].tolist() == [1, 1]


def test_calibration_table_has_equal_groups():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=1000)
    table = metrics.calibration_table(rng.uniform(size=1000) < p, p)
    assert len(table) == 10 and (table["appointments"] == 100).all()
    assert table["predicted"].is_monotonic_increasing


def test_models_learn_an_obvious_pattern():
    rng = np.random.default_rng(1)
    n = 6000
    df = pd.DataFrame({name: 0 for name in features.FEATURES}, index=range(n)).astype(float)
    df["lead_days"] = rng.integers(1, 60, n)
    df["age"] = rng.integers(0, 90, n)
    df["prior_no_show_rate"] = -1.0
    df["no_show"] = (rng.uniform(size=n) < np.where(df["lead_days"] > 30, 0.6, 0.1)).astype(int)
    train, test = df.iloc[:4500], df.iloc[4500:]
    for fit in (models.fit_logistic, models.fit_boosting):
        p = models.predict(fit(train), test)
        assert metrics.scores(test["no_show"], p)["roc_auc"] > 0.7
        assert ((p >= 0) & (p <= 1)).all()
