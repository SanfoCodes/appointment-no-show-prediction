"""Run the whole project: data -> features -> models -> call list -> reports.

    python run_pipeline.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src import config, data, features, metrics, models, plots

LEAD_BINS = [-1, 0, 2, 7, 14, 30, 400]
LEAD_LABELS = ["Same day", "1-2", "3-7", "8-14", "15-30", "Over 30"]
AGE_BINS = [-1, 17, 39, 64, 200]
AGE_LABELS = ["0-17", "18-39", "40-64", "65+"]


def main():
    config.REPORTS.mkdir(exist_ok=True)

    # 1. Data and features (history is built on the full data, before any filtering)
    df = features.build(data.load())
    results = {"data": data.summary(df)}
    train_all, test_all = data.split(df)

    # 2. What the raw data shows (training period only)
    lead_band = pd.cut(train_all["lead_days"], LEAD_BINS, labels=LEAD_LABELS)
    by_lead = train_all.groupby(lead_band, observed=True)["no_show"].mean()
    plots.rate_bars(LEAD_LABELS, by_lead.to_numpy(), "The longer the wait, the more appointments are missed", "Days between booking and appointment", "01_no_show_by_lead_time.png")

    # The SMS puzzle: overall, and then comparing like with like
    sms_overall = train_all.groupby("sms_received")["no_show"].mean()
    eligible = train_all[train_all["lead_days"] >= 3]
    sms_band = pd.cut(eligible["lead_days"], [2, 7, 14, 30, 400], labels=["3-7", "8-14", "15-30", "Over 30"])
    sms_within = eligible.groupby([sms_band, "sms_received"], observed=True)["no_show"].mean().unstack()
    results["sms"] = {
        "no_show_rate_no_sms_overall": round(float(sms_overall[0]), 4),
        "no_show_rate_sms_overall": round(float(sms_overall[1]), 4),
        "share_sent_sms_when_lead_under_3_days": round(float(train_all.loc[train_all["lead_days"] < 3, "sms_received"].mean()), 4),
        "share_sent_sms_when_lead_3_days_or_more": round(float(eligible["sms_received"].mean()), 4),
        "no_show_rate_no_sms_lead_3_plus": round(float(eligible.loc[eligible["sms_received"] == 0, "no_show"].mean()), 4),
        "no_show_rate_sms_lead_3_plus": round(float(eligible.loc[eligible["sms_received"] == 1, "no_show"].mean()), 4),
    }
    sms_within.round(4).to_csv(config.REPORTS / "sms_by_lead_time.csv")
    plots.paired_bars(
        ["All appointments"] + list(sms_within.index), [sms_overall[0] * 100] + list(sms_within[0] * 100), [sms_overall[1] * 100] + list(sms_within[1] * 100),
        "No SMS", "SMS sent", "SMS reminders look harmful overall, but not for the same wait",
        "Days between booking and appointment", "No-show rate (%)", "02_sms_puzzle.png",
    )

    ahead_train = train_all[train_all["lead_days"] >= config.MIN_LEAD_DAYS]
    history = pd.cut(ahead_train["prior_no_show_rate"], [-2, -0.5, 0, 0.5, 1], labels=["No earlier visits", "None missed", "Up to half missed", "Over half missed"])
    by_history = ahead_train.groupby(history, observed=True)["no_show"].mean()
    plots.rate_bars(list(by_history.index), by_history.to_numpy(), "Patients who missed before are more likely to miss again", "Patient's earlier appointments (booked-ahead appointments only)", "03_no_show_by_history.png")

    # 3. Scope: the same model on all appointments, and on the ones a reminder call could reach
    scope = {}
    for name, tr, te in [("all_appointments", train_all, test_all), ("booked_ahead", ahead_train, test_all[test_all["lead_days"] >= config.MIN_LEAD_DAYS])]:
        scope[name] = {"train": int(len(tr)), "test": int(len(te)), "test_no_show_rate": round(float(te["no_show"].mean()), 4),
                       "roc_auc": metrics.scores(te["no_show"], models.predict(models.fit_boosting(tr), te))["roc_auc"]}
    same_day_rule = (test_all["lead_days"] >= 1).astype(float)   # one rule: "booked ahead = risky"
    scope["all_appointments"]["roc_auc_of_one_rule_booked_ahead"] = metrics.scores(test_all["no_show"], same_day_rule)["roc_auc"]
    results["scope"] = scope

    # From here on: appointments booked at least one day ahead
    train = ahead_train
    test = test_all[test_all["lead_days"] >= config.MIN_LEAD_DAYS]
    results["split"] = {"train": {"appointments": int(len(train)), "no_show_rate": round(float(train["no_show"].mean()), 4)},
                        "test": {"appointments": int(len(test)), "no_show_rate": round(float(test["no_show"].mean()), 4), "no_shows": int(test["no_show"].sum())}}

    # 4. Compare the two models on the last week of the training period
    fit_part, valid_part = data.split_validation(train)
    results["validation"] = {
        "appointments": int(len(valid_part)),
        "logistic_regression": metrics.scores(valid_part["no_show"], models.predict(models.fit_logistic(fit_part), valid_part)),
        "gradient_boosting": metrics.scores(valid_part["no_show"], models.predict(models.fit_boosting(fit_part), valid_part)),
    }

    # 5. Refit both on the whole training period and score the test days
    logistic, boosting = models.fit_logistic(train), models.fit_boosting(train)
    p_logistic, p = models.predict(logistic, test), models.predict(boosting, test)
    y = test["no_show"].to_numpy()
    results["test"] = {"logistic_regression": metrics.scores(y, p_logistic), "gradient_boosting": metrics.scores(y, p)}

    # 6. The call list: the model against two simple alternatives
    capacities = config.CALL_CAPACITIES
    rng = np.random.default_rng(config.SEED)
    call_tables = {
        "model": metrics.call_list(y, p, capacities),
        "rule_longest_wait_first": metrics.call_list(y, test["lead_days"].to_numpy() + rng.uniform(0, 0.5, len(test)), capacities),
        "rule_missed_before_first": metrics.call_list(y, test["prior_no_show_rate"].to_numpy() + rng.uniform(0, 0.01, len(test)), capacities),
    }
    pd.concat([t.assign(approach=name) for name, t in call_tables.items()]).to_csv(config.REPORTS / "call_list.csv", index=False)
    results["call_list"] = {name: t.to_dict(orient="records") for name, t in call_tables.items()}
    labels = [f"Call {int(c * 100)}%" for c in capacities]
    plots.paired_bars(labels, list(call_tables["model"]["no_show_rate_among_called"] * 100), [y.mean() * 100] * len(capacities),
                      "Patients the model picks", "Patients picked at random", "No-show rate among the patients called (test set)",
                      "Share of booked-ahead appointments the clinic can call", "No-show rate (%)", "04_call_list.png")

    # 7. Are the probabilities right? By risk group, and by clinic day
    calibration = metrics.calibration_table(y, p)
    calibration.round(4).to_csv(config.REPORTS / "calibration.csv", index=False)
    plots.calibration(calibration, "05_calibration.png")
    daily = metrics.daily_forecast(test["appointment_day"].dt.strftime("%b %d").to_numpy(), y, p)
    daily.round(1).to_csv(config.REPORTS / "daily_forecast.csv", index=False)
    results["daily_forecast"] = {"expected_total": round(float(daily["expected_no_shows"].sum()), 1), "actual_total": int(daily["actual_no_shows"].sum()),
                                 "largest_daily_error_pct": round(float(daily["error_pct"].abs().max()), 1)}
    plots.paired_bars(list(daily["day"]), list(daily["actual_no_shows"]), list(daily["expected_no_shows"]), "Actual", "Expected by the model",
                      "No-shows per clinic day: forecast against actual (test set)", "Clinic day, June 2016", "No-shows", "06_daily_forecast.png", fmt="{:.0f}", pad=8)

    # 8. What the model relies on
    perm = permutation_importance(boosting, test[features.FEATURES], y, scoring="roc_auc", n_repeats=5, random_state=config.SEED)
    imp = pd.DataFrame({"feature": [features.FEATURE_NAMES[f] for f in features.FEATURES], "drop_in_auc": perm.importances_mean}).sort_values("drop_in_auc", ascending=False)
    imp.round(4).to_csv(config.REPORTS / "feature_importance.csv", index=False)
    plots.importance(imp, "07_feature_importance.png")

    # 9. Who ends up on the call list (at 20% capacity), by groups the model does not see
    called = np.zeros(len(test), dtype=int)
    called[np.argsort(-p, kind="stable")[: int(round(len(test) * 0.20))]] = 1
    groups = test.assign(age_band=pd.cut(test["age"], AGE_BINS, labels=AGE_LABELS), welfare=test["welfare"].map({0: "Not enrolled", 1: "Enrolled"}), sex=test["sex"].map({"F": "Female", "M": "Male"}))
    group_report = pd.concat([metrics.by_group(groups, column, p, called) for column in ["sex", "welfare", "age_band"]])
    group_report.to_csv(config.REPORTS / "group_report.csv", index=False)

    with open(config.REPORTS / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))
    print(by_lead.round(3).to_string(), by_history.round(3).to_string(), sms_within.round(3).to_string(), sep="\n")
    print(calibration.round(3).to_string(index=False), daily.round(1).to_string(index=False), imp.round(4).to_string(index=False), group_report.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
