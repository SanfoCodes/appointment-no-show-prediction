"""Model inputs. Every feature is something the clinic knows the day before the appointment."""
import numpy as np
import pandas as pd

FEATURES = [
    "lead_days", "booked_hour", "weekday", "age",
    "hypertension", "diabetes", "alcoholism", "disability", "sms_received",
    "appointments_that_day", "prior_appointments", "prior_no_shows", "prior_no_show_rate",
]

# Left out of the model on purpose: sex, welfare enrolment and neighbourhood. They describe who
# the patient is, not how they behave. They are used only to check the model's results by group.
NOT_USED = ["sex", "welfare", "neighbourhood"]

FEATURE_NAMES = {
    "lead_days": "Days between booking and appointment",
    "booked_hour": "Hour of day the booking was made",
    "weekday": "Day of the week of the appointment",
    "age": "Age",
    "hypertension": "Hypertension",
    "diabetes": "Diabetes",
    "alcoholism": "Alcoholism",
    "disability": "Disability",
    "sms_received": "SMS reminder sent",
    "appointments_that_day": "Patient's appointments on the same day",
    "prior_appointments": "Earlier appointments in the data",
    "prior_no_shows": "Earlier no-shows",
    "prior_no_show_rate": "Share of earlier appointments missed",
}


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Each patient's record on days strictly before this appointment.

    Only earlier days are counted, because the outcome of an appointment is not known
    until that day is over. Counting the same day, or later days, would leak the answer.
    """
    per_day = df.groupby(["patient_id", "appointment_day"])["no_show"].agg(n="size", missed="sum").reset_index()
    per_day = per_day.sort_values(["patient_id", "appointment_day"])
    grouped = per_day.groupby("patient_id")
    per_day["prior_appointments"] = grouped["n"].cumsum() - per_day["n"]
    per_day["prior_no_shows"] = grouped["missed"].cumsum() - per_day["missed"]
    per_day = per_day.rename(columns={"n": "appointments_that_day"})
    out = df.merge(per_day.drop(columns="missed"), on=["patient_id", "appointment_day"], how="left")
    # -1 marks "no earlier appointments", which is different from "earlier appointments, none missed".
    out["prior_no_show_rate"] = np.where(out["prior_appointments"] > 0, out["prior_no_shows"] / out["prior_appointments"].clip(lower=1), -1.0)
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Add every feature column. Call this on the full dataset, before filtering or splitting."""
    out = add_history(df)
    out["booked_hour"] = out["booked_at"].dt.hour
    out["weekday"] = out["appointment_day"].dt.weekday
    return out
