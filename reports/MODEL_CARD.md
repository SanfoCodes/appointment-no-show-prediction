# Model card: appointment no-show risk

| | |
|---|---|
| **Purpose** | Rank booked-ahead appointments by the chance the patient will not come, so a clinic can prioritise reminder calls and estimate attendance for the day |
| **Model** | Gradient boosted trees (scikit-learn HistGradientBoostingClassifier) |
| **Baseline** | Logistic regression; two simple rules (longest wait first, missed-before first) |
| **Data** | 110,521 appointments at public clinics in Vitória, Brazil, 29 April to 8 June 2016 |
| **Scope** | Appointments booked at least one day ahead (71,959). Same-day bookings are excluded: they cannot be called in advance and only 4.6% are missed |
| **Split** | By date: train on appointments up to 31 May (54,613), test on 1 to 8 June (17,346) |
| **Inputs** | Wait between booking and appointment, age, booking hour, weekday, four health flags, SMS sent, the patient's earlier appointments and no-shows |
| **Not used** | Sex, welfare enrolment, neighbourhood |
| **Output** | Probability of a no-show |

## Performance on the test set (17,346 appointments, 26.0% missed)

| Measure | Logistic regression | Gradient boosting |
|---|---|---|
| ROC-AUC | 0.599 | 0.604 |
| Brier score | 0.1888 | 0.1883 |

| Calling the riskiest 20% (3,469 patients) | No-show rate among those called |
|---|---|
| Model | 36.6% |
| Rule: missed before, first | 31.6% |
| Rule: longest wait first | 30.1% |
| Random | 26.0% |

## Known weaknesses

- Weak ranking overall (ROC-AUC 0.60). Most of what decides attendance is not in the data.
- Over-predicts on the test period: 28.5% predicted against 26.0% actual, and 9.6% too many no-shows forecast across the six days. The no-show rate fell between the training and test periods.
- Patient history covers at most six weeks.
- The call list leans towards younger patients (35% of appointments for ages 18 to 39 are called, 4% for ages 65 and over) and towards families on welfare (28% against 19%), although welfare is not an input.
- No evidence that a call changes attendance. That needs a trial.

## Not for

Overbooking individual patients, refusing bookings, or charging fees. The model is not accurate enough for decisions that penalise a patient.
