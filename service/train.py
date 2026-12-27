"""Retrain on the city's current crash data: python -m service.train [--force]

Stops without saving if the city has added no crashes the model covers, or if the
model got clearly worse. --force saves anyway.
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np
from catboost import CatBoostClassifier
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from .data import all_crashes, to_local_time, utc_years
from .features import CATEGORICAL, build, eligible
from .model import INFO_FILE, MODEL_FILE

SEED = 0
# With this few fatal crashes the score moves a little by chance.
MAX_AUC_DROP = 0.05


def fit(x, y):
    """The original recipe: balance the classes by undersampling, then CatBoost defaults."""
    x_balanced, y_balanced = RandomUnderSampler(random_state=SEED).fit_resample(x, y)
    model = CatBoostClassifier(cat_features=CATEGORICAL, random_seed=SEED, verbose=False,
                               allow_writing_files=False)
    return model.fit(x_balanced, y_balanced)


def cross_validate(x, y):
    """Metrics over held-out folds that keep the real class balance."""
    scores = np.zeros(len(y))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y):
        scores[test] = fit(x.iloc[train], y.iloc[train]).predict_proba(x.iloc[test])[:, 1]
    flagged = scores >= 0.5
    return {
        "recall": round(recall_score(y, flagged), 4),
        "precision": round(precision_score(y, flagged), 4),
        "accuracy": round(accuracy_score(y, flagged), 4),
        "roc_auc": round(roc_auc_score(y, scores), 4),
    }


def check_auc(old, new):
    was, now = old["metrics"]["roc_auc"], new["metrics"]["roc_auc"]
    if now < was - MAX_AUC_DROP:
        raise SystemExit(f"Not saved: ROC AUC fell from {was} to {now}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="save whatever the checks say")
    args = parser.parse_args()

    current = json.loads(INFO_FILE.read_text())
    crashes = all_crashes()
    years = utc_years(crashes)
    crashes = eligible(to_local_time(crashes, years))
    x, y = build(crashes), (crashes["Injuryseverity"] == "Fatal").astype(int)

    fatal = int(y.sum())
    if not args.force and (len(y), fatal) == (current["crashes"], current["fatal_crashes"]):
        print("No new crashes since the last training")
        return
    info = {
        "metrics": cross_validate(x, y),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "City of Tempe 1.08 Crash Data Report (detail)",
        "crash_period": [str(crashes["DateTime"].min().date()), str(crashes["DateTime"].max().date())],
        "crashes": len(y),
        "fatal_crashes": fatal,
        "nonfatal_kept_share": fatal / (len(y) - fatal),
        "utc_years": years,
    }
    if not args.force:
        check_auc(current, info)
    model = fit(x, y)
    info["feature_importance"] = {
        name: round(float(value), 2) for name, value in
        sorted(zip(x.columns, model.feature_importances_), key=lambda pair: -pair[1])}
    model.save_model(MODEL_FILE)
    INFO_FILE.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
