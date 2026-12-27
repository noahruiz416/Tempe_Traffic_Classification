"""Retrain on the city's current crash data: python -m service.train [--force]

Stops without saving if the city has added no crashes the model covers, if the data
looks wrong, or if the model got clearly worse. --force saves anyway.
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
from .features import CATEGORICAL, build, eligible, known_codes
from .model import INFO_FILE, MODEL_FILE, undo_undersampling

SEED = 0
# Share of the crashes, the newest ones, that the check on later crashes holds out.
LATER = 0.3
# With this few fatal crashes the score moves a little by chance.
MAX_AUC_DROP = 0.05
# Stops many small drops from adding up.
MIN_AUC = 0.8
# The city corrects a few old reports, but does not remove them in bulk.
MAX_DATA_LOSS = 0.05


def fit(x, y):
    """The original recipe: balance the classes by undersampling, then CatBoost defaults."""
    x_balanced, y_balanced = RandomUnderSampler(random_state=SEED).fit_resample(x, y)
    model = CatBoostClassifier(cat_features=CATEGORICAL, random_seed=SEED, verbose=False,
                               allow_writing_files=False)
    return model.fit(x_balanced, y_balanced)


def kept_share(y):
    """The share of nonfatal crashes that undersampling keeps."""
    fatal = int(y.sum())
    return fatal / (len(y) - fatal)


def held_out(x, y, train, test):
    """Scores and estimated probabilities for test, from a model that saw only train."""
    scores = fit(x.iloc[train], y.iloc[train]).predict_proba(x.iloc[test])[:, 1]
    return scores, undo_undersampling(scores, kept_share(y.iloc[train]))


def measure(y, scores, probabilities):
    """Metrics, and the range each one takes in 95% of 1000 random redraws of the crashes."""
    y, flagged = np.asarray(y), scores >= 0.5
    draw = np.random.default_rng(SEED)
    redraws = []
    for _ in range(1000):
        rows = draw.integers(0, len(y), len(y))
        redraws.append((recall_score(y[rows], flagged[rows]),
                        precision_score(y[rows], flagged[rows], zero_division=0),
                        roc_auc_score(y[rows], scores[rows])))
    ranges = np.percentile(redraws, [2.5, 97.5], axis=0).T.round(4).tolist()
    return {
        "recall": round(recall_score(y, flagged), 4),
        "precision": round(precision_score(y, flagged, zero_division=0), 4),
        "accuracy": round(accuracy_score(y, flagged), 4),
        "roc_auc": round(roc_auc_score(y, scores), 4),
        "interval_95": dict(zip(("recall", "precision", "roc_auc"), ranges)),
        "fatal_crashes": int(y.sum()),
        # The sum of the probabilities. Near fatal_crashes when they are calibrated.
        "estimated_fatal_crashes": round(float(probabilities.sum()), 1),
    }


def cross_validate(x, y):
    """Metrics over held-out folds that keep the real class balance."""
    scores, probabilities = np.zeros(len(y)), np.zeros(len(y))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y):
        scores[test], probabilities[test] = held_out(x, y, train, test)
    return measure(y, scores, probabilities)


def measure_later(x, y, when):
    """Metrics on the newest crashes, from a model that saw only the older ones."""
    order = np.argsort(when.to_numpy(), kind="stable")
    cut = int(len(y) * (1 - LATER))
    train, test = order[:cut], order[cut:]
    return {"from": str(when.iloc[test[0]].date()), "crashes": len(test),
            **measure(y.iloc[test], *held_out(x, y, train, test))}


def check_data(old, crashes, fatal):
    for name, now in (("crashes", len(crashes)), ("fatal_crashes", int(fatal.sum()))):
        if now < old[name] * (1 - MAX_DATA_LOSS):
            raise SystemExit(f"Not saved: {name} fell from {old[name]} to {now}")
    differ = crashes.loc[fatal != (crashes["Totalfatalities"] > 0), "Incidentid"]
    if len(differ):
        raise SystemExit("Not saved: Injuryseverity and Totalfatalities disagree on whether "
                         f"{len(differ)} crashes were fatal, such as Incidentid "
                         f"{differ.head(5).tolist()}. If Injuryseverity is right, use --force")


def check_auc(old, new):
    was, now = old["metrics"]["roc_auc"], new["metrics"]["roc_auc"]
    if now < max(was - MAX_AUC_DROP, MIN_AUC):
        raise SystemExit(f"Not saved: ROC AUC went from {was} to {now}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="save whatever the checks say")
    args = parser.parse_args()

    current = json.loads(INFO_FILE.read_text())
    crashes = all_crashes()
    years = utc_years(crashes)
    crashes = eligible(to_local_time(crashes, years))
    x, y = build(crashes), (crashes["Injuryseverity"] == "Fatal").astype(int)
    if not args.force:
        check_data(current, crashes, y == 1)

    fatal = int(y.sum())
    if not args.force and (len(y), fatal) == (current["crashes"], current["fatal_crashes"]):
        print("No new crashes since the last training")
        return
    info = {
        "metrics": cross_validate(x, y),
        "metrics_on_later_crashes": measure_later(x, y, crashes["DateTime"]),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "City of Tempe 1.08 Crash Data Report (detail)",
        "crash_period": [str(crashes["DateTime"].min().date()), str(crashes["DateTime"].max().date())],
        "crashes": len(y),
        "fatal_crashes": fatal,
        "nonfatal_kept_share": kept_share(y),
        "utc_years": years,
        "codes": known_codes(crashes),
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
