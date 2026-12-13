# Appointment No-Show Prediction

Which booked patients are likely to miss their appointment, so a clinic knows who to call first and how many empty slots to expect tomorrow.

This is a core operational problem for clinics and for the health tech companies that build their booking software. The project is built on 110,000 real appointments, and it is as much about judgement as modelling: getting the scope right, not being fooled by a flattering score, reading a misleading pattern in the data correctly, and turning a modest model into a decision that is still clearly better than the alternatives.

## Contents

1. [The business problem](#the-business-problem)
2. [Results at a glance](#results-at-a-glance)
3. [Data](#data)
4. [Approach](#approach)
5. [Results in detail](#results-in-detail)
6. [Limitations](#limitations)
7. [How to run it](#how-to-run-it)
8. [Repository layout](#repository-layout)
9. [What I would do next](#what-i-would-do-next)

## The business problem

When a patient does not turn up, the slot is wasted. The clinician is paid and idle, another patient who needed the slot waited longer, and the patient who missed may go without care. In this dataset, **one in five appointments is missed**.

Clinics have a few ways to respond, and each needs a different thing from a model:

| Action | What it needs |
|---|---|
| **Reminder calls** to the patients most likely to miss | A good *ranking*: staff can only call so many people |
| **Planning the day**: how many slots will be empty tomorrow? | Accurate *probabilities* that add up to the right total |
| **Overbooking** | Both, and a high level of confidence, because the cost of being wrong falls on patients |

**The question for this project:** the day before an appointment, estimate the chance the patient will not come. Use it to build a call list for a clinic with limited staff time, and check whether the probabilities are good enough to forecast daily no-shows.

## Results at a glance

Test set: the **final six clinic days** (1 to 8 June 2016), 17,346 booked-ahead appointments, none of them seen in training.

- **The model is a weak predictor of individuals, and a useful way to prioritise.** ROC-AUC is 0.60. But if the clinic can call 20% of patients, **37% of those the model picks would have missed their appointment, against 26% picked at random**. That is 1,269 no-shows reached instead of about 900.
- **It beats the simple rules a clinic might use instead.** Calling the longest waits first reaches patients with a 30% no-show rate; calling those who missed before, 32%; the model, 37%.
- **The score most people report for this dataset is misleading.** A model on all appointments scores 0.74. Most of that comes from one fact: same-day bookings are almost never missed. Those appointments do not need a reminder. On the appointments that do, the same model scores 0.60.
- **SMS reminders appear to increase no-shows. They do not.** Patients who were sent a text missed 28% of appointments, against 18% for those who were not. But texts were only sent for appointments booked three or more days ahead, which are missed more often anyway. Comparing appointments with similar waits, the no-show rate is lower with a text in every group.
- **The probabilities run high.** The model forecast 4,941 no-shows across the six test days and there were 4,509 (9.6% over). The no-show rate dropped between the training and test periods, and the model could not know that.
- **Logistic regression is almost as good** as gradient boosting (0.599 against 0.604).

## Data

Real appointments at public health clinics in Vitória, Brazil: **110,521 appointments for 62,298 patients over 27 clinic days** (29 April to 8 June 2016), published on Kaggle. The pipeline downloads the file on first run. The column guide is in [`data/README.md`](data/README.md).

Two facts about the data drive the whole project:

![No-show rate by wait](reports/figures/01_no_show_by_lead_time.png)

1. **35% of appointments are booked and attended on the same day**, and only 4.6% of those are missed. Of appointments booked ahead, 28.5% are missed.
2. **The longer the wait, the more are missed**: 23% for a wait of one or two days, 34% for more than two weeks.

## Approach

### 1. Scope: only appointments a call could reach

The model covers appointments **booked at least one day ahead**. A same-day appointment cannot be reminded in advance, and it is rarely missed. Including them would make the model look much better without making it more useful (see Results).

### 2. Split by date

| Part | Dates | Booked-ahead appointments | No-show rate |
|---|---|---|---|
| Train | 29 April to 31 May (21 clinic days) | 54,613 | 29.3% |
| Test | 1 to 8 June (6 clinic days) | 17,346 | 26.0% |

A clinic always predicts tomorrow from the past, so the test period comes after the training period. The two models were first compared on the last week of the training period, then refitted on all of it.

### 3. Features: only what is known the day before

- **The booking:** days between booking and appointment, hour the booking was made, day of the week.
- **The patient:** age, and four health flags (hypertension, diabetes, alcoholism, disability).
- **Reminder:** whether an SMS was sent.
- **The patient's history:** number of earlier appointments, number missed, and the share missed.

The history features are where a mistake is easiest to make. For each appointment, only appointments on **strictly earlier days** are counted. The outcome of an appointment is not known until the day is over, so counting the same day (or, worse, the whole dataset) would give the model the answer. A test covers this, including the case of two appointments on one day.

**Left out on purpose:** sex, welfare enrolment and neighbourhood. They describe who a patient is, not how they behave, and a clinic should be able to defend its call list without them. They are used only to check the results by group.

### 4. Models

- **Logistic regression**, as the baseline.
- **Gradient boosted trees** (scikit-learn's `HistGradientBoostingClassifier`).
- **Two simple rules**, because the real alternative to a model is not random calling but common sense: call the longest waits first, or call the patients who have missed before.

### 5. Measures

- **The call list:** if the clinic calls the top 10%, 20% or 30% by risk, what share of those patients would have missed?
- **ROC-AUC** for overall ranking.
- **Calibration:** do predicted and actual rates agree, by risk group and by clinic day?

## Results in detail

### Why scope matters

| Model trained and tested on | Test ROC-AUC |
|---|---|
| All appointments | 0.735 |
| One rule on all appointments: "booked ahead = risky" | 0.664 |
| Booked-ahead appointments only | **0.604** |

A single yes-or-no rule gets most of the way to the full model's score on all appointments. The 0.735 is real, but it mostly measures the model's ability to tell same-day bookings from the rest, which nobody needs a model for. The honest number for the reminder problem is 0.60.

### The SMS puzzle

![SMS puzzle](reports/figures/02_sms_puzzle.png)

Across all appointments in the training period, patients who were sent a text missed 28% of the time and those who were not missed 18%. Taken at face value, reminders make things worse.

The explanation is in who was sent one. **No texts at all were sent for appointments booked less than three days ahead**, and those are the appointments least likely to be missed. For appointments booked three or more days ahead, about half got a text. Within every band of waiting time, the group that got a text missed less often: 24% against 27% for waits of 3 to 7 days, 30% against 38% for waits over 30 days.

This is a textbook case of confounding (Simpson's paradox). It still does not prove the texts work: the data does not say how the clinic chose who got one. Only a randomised trial would settle it.

### Patient history

![No-show by history](reports/figures/03_no_show_by_history.png)

Patients who missed more than half of their earlier appointments miss 40% of the time, against 27% for patients who attended all of theirs. The signal is real but limited by the data: only 35% of training appointments have any earlier appointment to look at, because the records start on 29 April.

### Model comparison

| | Logistic regression | Gradient boosting |
|---|---|---|
| ROC-AUC, last week of training period | 0.606 | 0.612 |
| ROC-AUC, test | 0.599 | **0.604** |
| Brier score, test (lower is better) | 0.1888 | **0.1883** |

The two are close to tied. Gradient boosting is used for the results below, but logistic regression would be a reasonable choice for a clinic that wants the simplest thing that works.

An ROC-AUC of 0.60 means that most of what decides whether someone turns up (transport, work, feeling better, forgetting) is not in the data. That is typical for this problem.

### The call list

![Call list](reports/figures/04_call_list.png)

Share of called patients who would have missed their appointment (test set; 26.0% if picked at random):

| Clinic can call | Model | Rule: missed before, first | Rule: longest wait first |
|---|---|---|---|
| 10% (1,735 patients) | **39.7%** | 34.1% | 31.6% |
| 20% (3,469 patients) | **36.6%** | 31.6% | 30.1% |
| 30% (5,204 patients) | **34.7%** | 28.9% | 29.4% |

At 20% capacity the model's list contains 1,269 patients who would have missed, against about 900 for a random list and 1,096 for the better of the two rules. The model reaches 28% of all no-shows with 20% of the calls.

So the model is worth having, even though it is weak: staff time goes about 40% further than calling at random, and noticeably further than the rules of thumb.

### Are the probabilities right?

![Calibration](reports/figures/05_calibration.png)

The ordering is right: each risk group has a higher actual rate than the one before, from 15% to 40%. But the model predicts too high across the board, by about 2.5 percentage points on average (28.5% predicted, 26.0% actual).

![Daily forecast](reports/figures/06_daily_forecast.png)

Adding up the probabilities for each clinic day gives a forecast of no-shows. It is too high on all six days: 9.6% over in total, and 17% over on the worst day.

The cause is that the no-show rate fell from 29.3% in the training period to 26.0% in the test period. The model learned the old level. This matters for how the model should be used:

- **For the call list, it does not matter.** Ranking is unaffected by a shift in level.
- **For planning or overbooking, it does.** The forecast would need to be recalibrated on recent weeks and monitored. As it stands, a clinic that overbooked by the forecast would overbook too much.

### What the model relies on

![Feature importance](reports/figures/07_feature_importance.png)

Age and the wait between booking and appointment carry most of the signal, followed by the patient's history of missed appointments. Younger adults miss more; patients over 65 miss least.

### Who ends up on the call list

At 20% capacity, by groups the model does not see as inputs (full table in [`reports/group_report.csv`](reports/group_report.csv)):

| Group | Actual no-show rate | Share called |
|---|---|---|
| Female | 25.7% | 20.1% |
| Male | 26.6% | 19.9% |
| Not enrolled in welfare | 25.5% | 19.2% |
| Enrolled in welfare | 31.4% | 27.9% |
| Age 0-17 | 29.4% | 27.8% |
| Age 18-39 | 31.6% | 35.2% |
| Age 40-64 | 22.3% | 10.2% |
| Age 65+ | 19.4% | 3.6% |

Women and men are called at the same rate. Families on welfare are called more often even though welfare is not an input, because it is related to age and booking patterns. The list leans heavily towards younger patients.

For a reminder call this is acceptable: a call helps the person who receives it. The same list would not be acceptable for an action that penalises patients, such as overbooking their slot or charging a fee, because it would fall unevenly on younger and poorer patients.

## Limitations

- **Weak prediction.** An ROC-AUC of 0.60 supports prioritising calls. It does not support decisions about individual patients.
- **Probabilities run high on the test period** and would need recalibrating before any use in planning.
- **Six weeks of data.** Patient history is short, and there is no way to see seasonal patterns.
- **No evidence that calling works.** The project shows who is likely to miss, not whether a call changes that. The value of the call list depends on that second question.
- **SMS was not randomised**, so the model's use of the SMS flag reflects the clinic's sending policy as much as any effect of the text.
- **Missing information**: appointment time, type of visit, distance to the clinic, how the booking was made.
- **Age is an input.** It is the strongest one, and it is a personal characteristic. A clinic might reasonably decide to leave it out and accept a weaker model.
- **One city's public clinics in 2016.** The method carries over; the numbers do not.

## How to run it

Requires Python 3.10 or later.

```bash
git clone https://github.com/SanfoCodes/appointment-no-show-prediction.git
cd appointment-no-show-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py           # downloads about 10 MB on first run, then takes under a minute
python -m pytest -q              # 8 tests
```

The pipeline rewrites everything under `reports/`.

## Repository layout

```
appointment-no-show-prediction/
├── run_pipeline.py            Runs everything, start to finish
├── src/
│   ├── config.py              Paths, split dates, scope, call capacities
│   ├── data.py                Download, clean, split by date
│   ├── features.py            Booking features and leakage-safe patient history
│   ├── models.py              Logistic regression and gradient boosting
│   ├── metrics.py             Call list, calibration, daily forecast, results by group
│   └── plots.py               All figures
├── tests/test_project.py      Checks on cleaning, history, split and metrics
├── data/README.md             Source, column guide, cleaning decisions
└── reports/
    ├── metrics.json           Every number quoted in this README
    ├── call_list.csv
    ├── calibration.csv
    ├── daily_forecast.csv
    ├── sms_by_lead_time.csv
    ├── feature_importance.csv
    ├── group_report.csv
    ├── MODEL_CARD.md
    └── figures/
```

## What I would do next

1. **Run a trial of the call list.** Call a random half of the high-risk patients and compare attendance. This is the only way to know what the list is worth.
2. **Recalibrate on a rolling window**, so the probabilities follow the current no-show rate, and track forecast error by day.
3. **Get longer history.** A year of records per patient would likely add more than any change of model.
4. **Add appointment details**: time of day, type of visit, clinic.
5. **Test the model without age**, to see how much is lost.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, pytest.
