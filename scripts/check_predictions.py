import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import func, select
from src.data.storage.database import get_session
from src.data.storage.models import Prediction
from src.app.queries import upcoming_with_predictions

with get_session() as s:
    n = s.execute(select(func.count(Prediction.id))).scalar_one()
    print(f"Total predictions in DB : {n}")

with get_session() as s:
    rows = upcoming_with_predictions(s, days=7)

has_pred = [r for r in rows if r["prob_home"] is not None]
no_pred  = [r for r in rows if r["prob_home"] is None]
print(f"Upcoming (next 7 days)  : {len(rows)} matches")
print(f"  With predictions      : {len(has_pred)}")
print(f"  Missing predictions   : {len(no_pred)}")
for r in no_pred:
    print(f"    {r['league']}  {r['home']} v {r['away']}")
