"""Settings shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA_FILE = RAW / "KaggleV2-May-2016.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# A public copy of the Kaggle file (see data/README.md for the original).
SOURCE = "https://media.githubusercontent.com/media/TokoniK/exploratory-data-analysis/main/data/Database_No_show_appointments/noshowappointments-kagglev2-may-2016.csv"

SEED = 42

# Split by appointment date. Everything before TEST_START is used for training.
VALID_START = "2016-05-24"   # last week of training, held back to compare models
TEST_START = "2016-06-01"    # final six clinic days, used once

# A reminder call can only be made for appointments booked at least this many days ahead.
MIN_LEAD_DAYS = 1

# Share of appointments the clinic has capacity to call.
CALL_CAPACITIES = [0.10, 0.20, 0.30]
