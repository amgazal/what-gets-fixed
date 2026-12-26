"""python scripts/web.py path/to/output.json: the rules and rates the web page needs, from the study's own files."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import ESSENTIALS  # noqa: E402
from reports import RULES  # noqa: E402

rates = pd.read_csv(ROOT / "reports/essentials.csv").adjusted
# Three or more is a small group that sits a little below two, within its margin of error. Average the two by size.
table = pd.read_csv(ROOT / "reports/essentials.csv")
top = (table.adjusted * table.reports)[2:].sum() / table.reports[2:].sum()
Path(sys.argv[1]).write_text(json.dumps({"essentials": [RULES[name] for name in ESSENTIALS], "rates": [round(100 * v, 1) for v in (rates[0], rates[1], top)]}) + "\n")
