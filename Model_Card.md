# Model card for City of Tempe Accident Data 

Sections and prompts from the [model cards paper](https://arxiv.org/abs/1810.03993), v2.

Jump to section:

- [Model details](#model-details)
- [Intended use](#intended-use)
- [Metrics](#metrics)
- [Evaluation data](#evaluation-data)
- [Training data](#training-data)
- [Quantitative analyses](#quantitative-analyses)
- [Ethical considerations](#ethical-considerations)
- [Caveats and recommendations](#caveats-and-recommendations)

## Model details

- Person or organization developing model: Noah Ruiz

- Model date: 
  7/25/22
  
- Model version: 
  - 1.0
 
- Final Model type: 
  - Catboost Classification Model

- Information about training algorithms, parameters, fairness constraints or other applied
  approaches, and features:   
  - Data is collected from the City of Tempe public records regarding traffic accidents from 2012 - 2020
  - Around 21 different features are included within the model, with a large majority being engineered in order to reduce dimensionality
  - A high imbalance exists within the dataset for fatal and nonfatal accidents which is most likely due to the rare occurence of such events 
 
- Paper or other resource for more information:
  - Data Source: https://data.tempe.gov/datasets/0c333bd164d64d62aa0ee6f99b1ccf82_0/explore
  - Model Information & Packages: https://catboost.ai

- Where to send questions or comments about the model: 
  - noahruiz416@gmail.com

## Intended use

_Use cases that were envisioned during development._

Review section 4.2 of the [model cards paper](https://arxiv.org/abs/1810.03993).

### Primary intended uses
- Understand features which increase the likelihood of fatal traffic accidents in the City of Tempe 
- Gain a better understanding of fatal traffic accidents in the City of Tempe
- Shed of light on areas of improvement for the City of Tempe's vision zero goal

### Primary intended users
- Maricopa County Officials 
- City of Tempe Policy Makers

### Out-of-scope use cases
- Trying to predict if a person will get into a fatal accident or not (model lacks high precision)

## Evalutation Metrics
- Recall 
- Precision 
- F1 Score 
- Accuracy

### Model performance measures
- The following metrics are standard for classification problems and each evaluate a certain aspect of classification performance 
- In particular Recall was the primary metric for this project, as we wanted a model that was able to maintain a high level of true positives regardless of prediction quality 
- Precision was not as important given the imbalanced nature of this problem
- Because of this our model has an inherent trade-off between precision and recall. 
- In this case we chose to build a model that maximizes Recall at the cost of Precision

### Approaches to uncertainty and variability
- Due to the imbalanced nature 

## Training Data
- Several features were created from the initial dataframe 
- We broke up datetime into various categories in order to add a time element into our feature vector 
- Additionally to reduce dimensionality we create a 'median age' column which captures the median age between the two drivers involved in the accident 
- Further various binary columns were created to measure if drugs, alchol, pedestrians or cyclists were involved in the accident 
- Finally we randomly undersampled the majority class to solve the imbalance problem


### Datasets
- 'https://data.tempe.gov/datasets/0c333bd164d64d62aa0ee6f99b1ccf82_0/explore?location=33.389151%2C-111.927944%2C12.80'

### Motivation
- Understand underlying features behind a fatal traffic accident

### Preprocessing
- Dropped N/A values, led to some data loss
- However before dropping N/A values, the distirbution of classes was checked and by dropping N/A values the underlying shape of the dataset remained the same  


## Quantitative analyses

### Unitary results:
- Catboost Classiifcation Model trained with undersampled data
- Utilized Stratified Cross Fold Validation with 5 folds on a train split 
- Additionally utilized the test sample after cross fold validation
- Evaluation metrics on the cross fold validation:
  - Recall:    0.9285, 0.5714, 0.9230, 0.7857, 0.9285
  - Precision: 0.0116, 0.0164, 0.0212, 0.0106, 0.0165
  - F1 Score:  0.0230, 0.0319, 0.0415, 0.0209, 0.0324
  - Accuracy:  0.7868, 0.9062, 0.8929, 0.8017, 0.8502

- Evaluation metrics on test data:
  - Recall:    0.9
  - Precision: 0.0113
  - F1 Score:  0.0223
  - Accuracy:  0.8783

- Further we conduct cross validation in order to gain a generalized understanding of model performance

## Ethical considerations

### Risks and harms
- Becuase of the imbalaned nature of the dataset and since our model was trained with undersampled data, it is very possible that our model may have some implict bias due to the relative rarity of fatal accidents
- For example with only 0.01% of observations being fatal in the original dataset it is clear that a severe imbalance exists between classes 
- Additionally rare events and imabalnced data is a relatively new field within machine learning that has not been thouroughly examined

## Caveats and recommendations
- Due to the imbalanced nauture of the dataset I recommend that policy makers and model users, instead use the following model to analyze for feature importance for fatal car accidents. Our model was able to determine several features that had high importance during the learning process that could aid policy makers.

## Version 2.0 (December 2026)
The model served by the API in `service`. Same features and algorithm as 1.0, with these changes:
- Trained on 45,921 crashes from January 2012 to May 2026, 126 of them fatal
- Time of day uses Arizona time. Version 1.0 read UTC timestamps as local time
- Reports a probability corrected for undersampling

5-fold cross validation: recall 0.79, precision 0.012, accuracy 0.82, ROC AUC 0.89 (95% interval 0.86 to 0.92)

Both versions were compared on 13,519 crashes from 2021 on (48 fatal), with version 2.0 refit on earlier crashes only. ROC AUC was 0.87 for 2.0 and 0.84 for 1.0. With so few fatal crashes, that gap is uncertain. In addition, repeating the test with ten random undersamples, with the years split in Arizona time, gave version 2.0 a ROC AUC between 0.84 and 0.88.

The alcohol, drug and violation fields may be filled in after the outcome is known, which could give the model information it should not have. However, without them the ROC AUC on crashes from 2021 on fell from 0.85 to 0.83 (cross-validation: 0.89 to 0.87), so the model gains only a little from them.

The estimated probabilities also run low. In five cross-validation runs they added up to between 83 and 110 fatal crashes, while 126 actually happened.
