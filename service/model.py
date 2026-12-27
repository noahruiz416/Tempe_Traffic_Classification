"""Load the trained classifier and score crashes."""
import json
from pathlib import Path

from catboost import CatBoostClassifier

from .features import build

ARTIFACTS = Path(__file__).parent / "artifacts"
MODEL_FILE = ARTIFACTS / "model.cbm"
INFO_FILE = ARTIFACTS / "model.json"


def undo_undersampling(score, kept_share):
    """Turn a score learned on balanced classes into a probability at the real fatality rate.

    kept_share is the share of nonfatal crashes that undersampling kept.
    """
    return kept_share * score / (kept_share * score + 1 - score)


class FatalityModel:
    def __init__(self):
        self.info = json.loads(INFO_FILE.read_text())
        self._classifier = CatBoostClassifier().load_model(MODEL_FILE)

    def score(self, crashes):
        scores = self._classifier.predict_proba(build(crashes))[:, 1]
        return [
            {"flagged_high_risk": bool(s >= 0.5), "risk_score": round(float(s), 4),
             "estimated_fatal_probability":
                 round(float(undo_undersampling(s, self.info["nonfatal_kept_share"])), 6)}
            for s in scores]
