"""Measures for ranking, for calibration, and for the decision the clinic actually makes."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def scores(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "mean_predicted": round(float(p.mean()), 4),
        "actual_rate": round(float(y.mean()), 4),
    }


def call_list(y, score, capacities) -> pd.DataFrame:
    """If the clinic calls the highest-scoring share of patients, who does it reach?"""
    y, score = np.asarray(y), np.asarray(score)
    order = np.argsort(-score, kind="stable")
    rows = []
    for share in capacities:
        k = int(round(len(y) * share))
        called = y[order[:k]]
        rows.append({
            "share_called": share,
            "patients_called": k,
            "no_shows_reached": int(called.sum()),
            "no_show_rate_among_called": round(float(called.mean()), 4),
            "share_of_no_shows_reached": round(float(called.sum() / y.sum()), 4),
            "lift_over_random": round(float(called.mean() / y.mean()), 2),
        })
    return pd.DataFrame(rows)


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Ten equal groups from lowest to highest predicted risk: predicted against actual."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["group"] = pd.qcut(df["p"].rank(method="first"), bins, labels=range(1, bins + 1))
    return df.groupby("group", observed=True).agg(appointments=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index()


def daily_forecast(days, y, p) -> pd.DataFrame:
    """Expected no-shows per clinic day (the sum of the probabilities) against what happened."""
    df = pd.DataFrame({"day": np.asarray(days), "y": np.asarray(y), "p": np.asarray(p)})
    table = df.groupby("day").agg(appointments=("y", "size"), expected_no_shows=("p", "sum"), actual_no_shows=("y", "sum")).reset_index()
    table["error_pct"] = (table["expected_no_shows"] / table["actual_no_shows"] - 1) * 100
    return table


def by_group(df: pd.DataFrame, column: str, score, called) -> pd.DataFrame:
    """How the call list falls across groups: who is called, and how many no-shows are reached."""
    frame = pd.DataFrame({"group": df[column].to_numpy(), "y": df["no_show"].to_numpy(), "p": np.asarray(score), "called": np.asarray(called)})
    rows = []
    for name, g in frame.groupby("group", observed=True):
        rows.append({
            "factor": column,
            "group": name,
            "appointments": len(g),
            "actual_no_show_rate": round(float(g["y"].mean()), 4),
            "mean_predicted": round(float(g["p"].mean()), 4),
            "share_called": round(float(g["called"].mean()), 4),
            "share_of_no_shows_reached": round(float(g.loc[g["y"] == 1, "called"].mean()), 4),
        })
    return pd.DataFrame(rows)
