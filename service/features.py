"""The features from Final_Deliverables/Feature_Engineering.py, for training and serving."""
import pandas as pd

TEXT = ["StreetName", "CrossStreet", "JunctionRelation", "Collisionmanner", "Lightcondition",
        "Weather", "SurfaceCondition", "Traveldirection_One", "Unitaction_One", "Violation1_Drv1",
        "Traveldirection_Two", "Unitaction_Two", "Violation1_Drv2"]
RAW = TEXT + ["DateTime", "Unittype_One", "Unittype_Two", "Age_Drv1", "Age_Drv2",
              "AlcoholUse_Drv1", "AlcoholUse_Drv2", "DrugUse_Drv1", "DrugUse_Drv2"]
# Fields that hold a code from a fixed list, unlike street names.
CODED = [name for name in RAW if name not in
         ("StreetName", "CrossStreet", "DateTime", "Age_Drv1", "Age_Drv2")]
CATEGORICAL = TEXT + ["Car_Involved", "Pedalcyclist_Involved", "Pedestrian_Involved", "Driverless",
                      "drugs_involved", "alcohol_involved", "time_analysis"]
FEATURES = CATEGORICAL + ["median_age"]


def eligible(crashes):
    """Crashes the model covers: two units, both ages known, no undocumented codes."""
    complete = crashes.dropna(subset=RAW)
    keep = (
        ~complete["Lightcondition"].str.contains("51")
        & ~complete["Violation1_Drv1"].str.contains("108|109|49")
        & ~complete["Collisionmanner"].str.contains("10")
        # The city records an unknown age as 255.
        & (complete["Age_Drv1"] < 100) & (complete["Age_Drv2"] < 100)
    )
    return complete[keep]


def code_list(name):
    """Both units use one list, so Unittype_One and Unittype_Two are both under Unittype."""
    return name.rsplit("_", 1)[0]


def known_codes(crashes):
    codes = {}
    for name in CODED:
        codes.setdefault(code_list(name), set()).update(crashes[name].unique())
    return {name: sorted(values) for name, values in codes.items()}


def build(crashes):
    """Expects DateTime in Arizona time."""
    def either(column, value):
        return ((crashes[f"{column}_One"] == value) | (crashes[f"{column}_Two"] == value)).astype(int)

    def either_driver(column, value):
        return ((crashes[f"{column}_Drv1"] == value) | (crashes[f"{column}_Drv2"] == value)).astype(int)

    seconds = (crashes["DateTime"] - crashes["DateTime"].dt.normalize()).dt.total_seconds()
    result = crashes[TEXT].copy()
    result["Car_Involved"] = either("Unittype", "Driver")
    result["Pedalcyclist_Involved"] = either("Unittype", "Pedalcyclist")
    result["Pedestrian_Involved"] = either("Unittype", "Pedestrian")
    result["Driverless"] = either("Unittype", "Driverless")
    result["drugs_involved"] = either_driver("DrugUse", "Drugs")
    result["alcohol_involved"] = either_driver("AlcoholUse", "Alcohol")
    # The original bins left out exactly 00:00:00. It counts as Night here.
    result["time_analysis"] = pd.cut(
        seconds / 3600, [0, 1, 6, 11, 17, 23, 24], include_lowest=True, ordered=False,
        labels=["Night", "Early Morning", "Morning", "Noon", "Evening", "Night"]).astype(str)
    result["median_age"] = (crashes["Age_Drv1"] + crashes["Age_Drv2"]) / 2
    return result[FEATURES]
