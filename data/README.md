# Data

## Source

**Medical Appointment No Shows**, published on Kaggle by Joni Hoppen.

- Original: https://www.kaggle.com/datasets/joniarroba/noshowappointments

It contains real appointments at public health clinics in Vitória, Brazil, between 29 April and 8 June 2016: 110,527 appointments for 62,299 patients, with whether each patient came.

The file is **not stored in this repository** (about 10 MB). `python run_pipeline.py` downloads it into `data/raw/` on first run from a public GitHub copy of the Kaggle file (the address is in `src/config.py`). If that copy is ever unavailable, download `KaggleV2-May-2016.csv` from the Kaggle page and place it in `data/raw/`.

The copy matches the published facts about the original: 110,527 rows, 14 columns, 62,299 patients, 22,319 no-shows, no missing values.

## Columns

| Column in the file | Name in this project | Meaning |
|---|---|---|
| `PatientId` | `patient_id` | Identifies the patient. One patient can have many appointments. |
| `AppointmentID` | `appointment_id` | Identifies the appointment. |
| `ScheduledDay` | `booked_at` | Date and time the appointment was booked. |
| `AppointmentDay` | `appointment_day` | Date of the appointment. The time of day is not recorded. |
| `Age` | `age` | Age in years. |
| `Gender` | `sex` | F or M. Not used by the model. |
| `Neighbourhood` | `neighbourhood` | Location of the clinic. Not used by the model. |
| `Scholarship` | `welfare` | 1 if the family is enrolled in the Bolsa Família welfare programme. Not used by the model. |
| `Hipertension` | `hypertension` | 1 if the patient has hypertension. |
| `Diabetes` | `diabetes` | 1 if the patient has diabetes. |
| `Alcoholism` | `alcoholism` | 1 if recorded. |
| `Handcap` | `disability` | Number of disabilities, 0 to 4. Reduced to 1 if any. |
| `SMS_received` | `sms_received` | 1 if a reminder text was sent. |
| `No-show` | `no_show` | "Yes" means the patient did **not** come. Stored as 1. |

The `No-show` column is easy to misread: **Yes = missed, No = attended.**

## Cleaning (`src/data.py`)

| Decision | Why |
|---|---|
| Remove 5 appointments dated before they were booked | Recording errors. |
| Remove 1 appointment with age -1 | Recording error. |

This leaves 110,521 appointments and 62,298 patients.

## What the data cannot tell you

- **Only six weeks.** A patient's history starts on 29 April 2016. Anything they did before that is invisible, so the history features are thin, especially early in the period.
- **No appointment time, clinic type or reason for the visit.** These usually matter for attendance.
- **No record of cancellations or rebookings.**
- **SMS reminders were not sent at random**, so their effect cannot be measured cleanly (see the README).
- **One city's public clinics in 2016.** The numbers do not transfer elsewhere.
