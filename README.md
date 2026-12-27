# Tempe Traffic Classification Project Directory
Traffic Classification Model with the Goal of understanding fatal accidents in the City of Tempe through the use of Machine Learning & Statistics. In particular various classification algorithims will be used in order to classify accidents based on whether or not a fatality occured in a given accident. Additionally extensive analysis will be conducted in this project to give Tempe policy makers a better understanding of the progress of the "vision zero" mission.

Quick Summary:
- We find that "median age between drivers", "drug use", "alchol use" and "time category" were key features in classifying an accident as fatal or nonfatal 
- Further we find that a severe imbalance exists within classes, with less than 1% of accidents being fatal 
- Fatalaties have decreased throughout the years, showing "Vision Zero" is going towards the right direction 
- Southern Ave, Baseline Rd, Broadway Rd, University Rd and Scottsdale Rd are the top 5 most frequent fatal streets in the City of Tempe with 4 out of those five also being the most frequent non-fatal accident streets as well
- Our model presents high recall (0.90) a the cost of very low precision (>0.05)

# For Visualizations go To (scroll past summary, to see visuals): 
https://github.com/noahruiz416/Tempe_Traffic_Classification/blob/main/Analytical_Report.md

## Resource Guide:
Within this readme you will find various links, which lead to different files in this repository. 

### Dependencies
Things needed to get this project running on your machine 
- Python 3.9+
- Numpy
- Pandas
- Sklearn
- Seaborn
- Matplotlib
- Catboost
- Imblearn
- Google Collab / Jupyter for Prototypes 

### Analytical Report 
Provides a analysis of the key takeaways and findings of this project and potential next steps + recommendations:
- https://github.com/noahruiz416/Tempe_Traffic_Classification/blob/main/Analytical_Report.md

### Model Card 
Provides a brief overview of the project and various metrics, models and ethical considerations when putting the project together:
- https://github.com/noahruiz416/Tempe_Traffic_Classification/blob/main/Model_Card.md

### Deliverable Files 
Production files for the model:
- Dependencies: Python 3.9+, Numpy, Pandas, Sklearn, Seaborn, Matplotlib, Catboost, Imblearn
- https://github.com/noahruiz416/Tempe_Traffic_Classification/tree/main/Final_Deliverables

### Prototype
Initial Exploratory Notebook Analysis of the dataset itself, treat as a draft and not the final product of this analysis:
- https://github.com/noahruiz416/Tempe_Traffic_Classification/tree/main/Prototypes

### Data:
Dataset used for this analysis, the dataset caputures service usage for traffic accidents  in Maricopa County from January 2012 - December 2020:
- https://github.com/noahruiz416/Tempe_Traffic_Classification/tree/main/Data

### Data Dictionary:
Description of each of the fields in the dataset, good place to start for understanding the project. This link will send you to another site that contains the data dictionary:
- https://gis.tempe.gov/design/data-dictionary/1.08%20Crash%20Data%20(detail)/

## API
The API scores the fatality risk of a crash, using a model that was retrained on the city's current data.

### Run it
```bash
pip install -r requirements.txt
uvicorn service.app:app          # docs at http://localhost:8000/docs
```
Or with Docker: `docker build -t tempe-crash-risk . && docker run -p 8000:8000 tempe-crash-risk`

The trained model is in `service/artifacts`, so the API works without retraining.

Set the environment variable `API_KEY` before exposing the API publicly. After this, every route except `/health` and the docs pages needs the same value in an `X-API-Key` header, and answers 401 without it. However, when `API_KEY` is not set, the API is open and logs a warning at startup.
```bash
docker run -p 8000:8000 -e API_KEY=choose-a-long-random-value tempe-crash-risk
curl -H "X-API-Key: choose-a-long-random-value" http://localhost:8000/model
```

| Route | Purpose |
| --- | --- |
| `POST /predict` | Risk for one crash, using the city's field names. See `/docs` for the fields and `/model` for the codes each one accepts. An unknown code is refused with 422 |
| `GET /live/recent?limit=25` | Scores the city's newest crash reports, which it fetches at most every 5 minutes. Answers 502 when the city's service fails or takes over 10 seconds to respond, and tries again after a minute. A crash with a code that is newer than the model is still scored, and `unknown_codes` names the field |
| `GET /model` | Metrics, training period, known codes and feature importance |
| `GET /health` | Status |

- `risk_score` comes from the balanced training set, so it is not a probability. `flagged_high_risk` means 0.5 or more.
- `estimated_fatal_probability` corrects that score for the balanced training set. However, it runs low: in cross-validation it adds up to 105 fatal crashes where 126 happened, and on crashes since October 2020 it adds up to 36 where 49 happened. Because of this it should be used to compare crashes and not as an exact rate.
- About 1 in 84 flagged crashes is fatal.
- The model describes a crash that has been reported and investigated. It cannot forecast crashes, and alcohol, drugs and violations may be recorded only after the outcome is known.

### How good it is
| Test | Fatal crashes | Recall | Precision | ROC AUC |
| --- | --- | --- | --- | --- |
| 5-fold cross-validation, all years | 126 | 0.79 (0.72 to 0.86) | 0.012 (0.010 to 0.014) | 0.89 (0.86 to 0.92) |
| Trained on older crashes, tested on those since October 2020 | 49 | 0.78 (0.66 to 0.89) | 0.016 (0.011 to 0.021) | 0.88 (0.82 to 0.92) |

The ranges are 95% bootstrap intervals, which show how much each result could move by chance. However, they leave out one source of chance. Training keeps only 126 of the 45,795 nonfatal crashes, and repeating the cross-validation with other random choices moved the ROC AUC by about 0.02. `GET /model` has the current figures.

### Retrain on current data
`python -m service.train` downloads every crash from the [city's live service](https://data.tempe.gov/datasets/0c333bd164d64d62aa0ee6f99b1ccf82_0/explore) (2012 to now), retrains, and rewrites `service/artifacts`. It takes a few minutes.

The `Retrain` workflow does this on the 28th of each month, runs the tests and commits the new model to the default branch. You can also start it from the Actions tab. It skips the commit when the city has added nothing. It fails without replacing the model if the download is still incomplete after three tries, if more than 5% of the crashes or fatal crashes have disappeared, if the severity codes contradict the fatality counts, or if ROC AUC drops by more than 0.05 or below 0.8. Since GitHub pauses scheduled workflows in public repositories after 60 days without activity, re-enable it in the Actions tab if the city goes quiet. Finally, redeploy the API to pick up a new model.

### Differences from the 2022 pipeline
- The city's timestamps are in UTC through 2024 and in Arizona time from 2025. However, the 2022 model read UTC as local time, which made its `time_analysis` feature 7 hours off. Because of this, training now detects which years are in UTC.
- The features and model type are otherwise the same. Only crashes with two units and two known ages are covered, which leaves out single-vehicle crashes.

### Tests
`pip install pytest && python -m pytest tests`
