"""Download the appointments, tidy the columns, and split by date."""
import urllib.request

import pandas as pd

from . import config


def download():
    """Fetch the file once (about 10 MB). It is not stored in the repository."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    if not config.DATA_FILE.exists():
        print("Downloading the dataset (about 10 MB)...")
        urllib.request.urlretrieve(config.SOURCE, config.DATA_FILE)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per appointment, with readable names and the errors removed."""
    df = pd.DataFrame({
        "patient_id": raw["PatientId"].astype(str),
        "appointment_id": raw["AppointmentID"],
        "booked_at": pd.to_datetime(raw["ScheduledDay"]).dt.tz_localize(None),
        "appointment_day": pd.to_datetime(raw["AppointmentDay"]).dt.tz_localize(None),
        "age": raw["Age"],
        "sex": raw["Gender"],
        "neighbourhood": raw["Neighbourhood"],
        "welfare": raw["Scholarship"],            # enrolled in the Bolsa Familia welfare programme
        "hypertension": raw["Hipertension"],
        "diabetes": raw["Diabetes"],
        "alcoholism": raw["Alcoholism"],
        "disability": (raw["Handcap"] > 0).astype(int),
        "sms_received": raw["SMS_received"],
        "no_show": (raw["No-show"] == "Yes").astype(int),   # 1 = the patient did not come
    })
    df["lead_days"] = (df["appointment_day"] - df["booked_at"].dt.normalize()).dt.days
    # Five appointments are dated before they were booked and one patient has age -1: recording errors.
    df = df[(df["lead_days"] >= 0) & (df["age"] >= 0)]
    return df.sort_values(["appointment_day", "booked_at"]).reset_index(drop=True)


def load() -> pd.DataFrame:
    download()
    return clean(pd.read_csv(config.DATA_FILE, dtype={"PatientId": str}))


def split(df: pd.DataFrame):
    """Train on appointments before the test period, test on the final days."""
    train = df[df["appointment_day"] < config.TEST_START]
    test = df[df["appointment_day"] >= config.TEST_START]
    return train, test


def split_validation(train: pd.DataFrame):
    """Inside the training period: fit on the earlier days, compare models on the last week."""
    return train[train["appointment_day"] < config.VALID_START], train[train["appointment_day"] >= config.VALID_START]


def summary(df: pd.DataFrame) -> dict:
    return {
        "appointments": int(len(df)),
        "patients": int(df["patient_id"].nunique()),
        "no_show_rate": round(float(df["no_show"].mean()), 4),
        "first_day": str(df["appointment_day"].min().date()),
        "last_day": str(df["appointment_day"].max().date()),
        "clinic_days": int(df["appointment_day"].nunique()),
        "same_day_share": round(float((df["lead_days"] == 0).mean()), 4),
        "no_show_rate_same_day": round(float(df.loc[df["lead_days"] == 0, "no_show"].mean()), 4),
        "no_show_rate_booked_ahead": round(float(df.loc[df["lead_days"] >= 1, "no_show"].mean()), 4),
    }
