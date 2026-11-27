# Titanic Survival Classifier


A binary classififcation project that predicts whether a passenger survived the Titanic disaster. It follows the workflow from *Hands-On Machine Learning*: load data, engineer features, build a preprocessing pipeline, compare several models and tune a Random Forest with grid search.

## Dataset

Data comes from the Titanic dataset in the [handson-ml2](https://github.com/ageron/handson-ml2/tree/master/datasets/titanic) repository. 'classifier.py' downloads 'train.csv' and 'test.csv' automatically into 'datasets/titanic/'.

|||
|---|---|
| Training rows  | 891 |
| Target | Survived ( 0 = died, 1 = survived) |
| Class balance | 549 died (61.6%),342 survived (38.4%) |

**Missing values (training set):**
 - Age -177
 - Cabin 687


'test.csv' has no 'Survived' column, so all evaluation in this project uses cross-validation on the training set.
## Approach

### Features

| Type | Columns |
|---|---|
| Numeric | AgeBucket, Family, Fare |
| Categorical | Pclass, Sex, Cabinn, Embarked, Title |

**Engineered features:**

- **Title** : extracted from 'Name' and grouped into Mr,Mrs,Miss,Master and Rare(Mlle and Ms map to Miss,Mme maps to Mrs)

- **Family** = SibSp + Parch

- **Cabinn**: It takes only the recorded unique values
- **AgeBucket**: This contains ages into 15-year groups(0,15,30....). The missing ages stay missing and are filled by the imputer 

### Preprocessing
A *ColumnTransformer* with two pipelines:
- **Numeric:** median imputation, then StandardScaler
- **Categorical:** most-frequent imputation,then OneHotEncoder

### Models compared
- **Logistic Regression** 
- **Support Vector Classifier**( *SVC, gamma=auto*)
- **Random Forest**(default, 100 trees)
- **Constrained Random Forest** ( max_depth=6, max_leaf_nodes = 6, max_features = "sqrt" )
- **Random Forest tuned with GridSearchCV**

All models are scored with 10-fold cross-validation accuracy.
## Results

### Final model comparison
| Model | CV accuracy |
|---|---|
| Random Forest(default) | 0.8070 |
| Constrained Random Forest | 0.8237|
| Logistic Regression | 0.8350 |
| SVC | 0.8373 |
| Random Forest, grid-searched("best_score") | 0.8384|


Best parameters in the latest run :
`grid_search.best_params:  {'max_depth': None, 'max_features': 0.5, 'min_samples_leaf': 5, 'n_estimators': 400}`

### Classification report 

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 (died) | 0.83 | 0.89 | 0.86 | 549 |
| 1 (survived) | 0.81 | 0.71 | 0.76 | 342 |
| *Accuracy* |  |  | 0.82 | 891 |

The model is better at identifying who died than who survived: it still misses about 3 in 10 survivors (recall 0.71)

### How the features changed the scores
| Stage | Forest | SVC | Logistic Reg. |
|---|---|---|---|
| Baseline (Age, SibSp, Parch, Fare, Pclass, Sex, Embarked) | 0.8138 | 0.8249 | 0.7991 |
| SibSp + Parch combined into Family | 0.8138 | 0.8227 | 0.8002 |
| + Cabinn | 0.8070 | 0.8216 | 0.8036 |
| + Title | 0.8126 | 0.8384 | 0.8350 |
| Age replaced by AgeBucket (current) | 0.8070 | 0.8373 | 0.8350 |

### Precision-recall tradeoff
![Precision and recall vs threshold](precisions_recall.png)

## Findings
- Title is the most useful feature,so it stays. Comparing the runs with  and without it, Logistics Regression rose from 0.8036 to 0.8350 and the SVC from 0.8216 to 0.8384. 
-The cabin and age bucketing made no significant difference.
- Tuning the hyperparameter change the result. The grid-searched forest increased to 0.8384 which is about 0.03 above default forest (0.8070).
- Combining SibSp and Parch changed almost nothing. 
- On unseen data on Kaggle the model scored 0.76315 which is 0.07525 lower than the grid-search score (0.83840)

## Limitations
- best_score is optimistic. It is the best of 36 candidates, all scored on the same folds.
- Class imbalance: The model that always predicts "died" already scores which is about 62%
## How to run
Requirements: Python 3.9+, pandas,scikit-learn 1.2 or later 

```bash
pip install pandas scikit-learn
python classifier.py
```

## Possible next steps
- Fill missing 'Age' values using median age per 'Title' instead of the overall median
- Run nested cross-validation for the unbiased score for the tuned model
- Try gradient boosting
- Improve the recall for survivors, using the precision-recall graph
