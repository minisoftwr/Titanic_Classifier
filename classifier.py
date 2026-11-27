import os
import urllib.request
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.model_selection import cross_val_score,cross_val_predict
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

import pandas as pd

TITANIC_PATH = os.path.join("datasets", "titanic")
DOWNLOAD_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/titanic/"

def fetch_titanic_data(url=DOWNLOAD_URL, path=TITANIC_PATH):
    if not os.path.isdir(path):
        os.makedirs(path)
    for filename in ("train.csv", "test.csv"):
        filepath = os.path.join(path, filename)
        if not os.path.isfile(filepath):
            print("Downloading", filename)
            urllib.request.urlretrieve(url + filename, filepath)

def load_titanic_data(filename,titanic_path = TITANIC_PATH):
    csv_path = os.path.join(titanic_path,filename)
    return pd.read_csv(csv_path)

fetch_titanic_data()

train_data = load_titanic_data("train.csv")
test_data = load_titanic_data("test.csv")

def extract_title(name):
    title = name.split(",")[1].split(".")[0].strip()
    if title in ("Mlle","Ms"):
        return("Miss")
    if title == "Mme":
        return "Mrs"
    if title in ("Mr","Mrs","Miss","Master"):
        return title
    return "Rare"

for df in (train_data,test_data):
    df["Family"] = df["SibSp"] + df["Parch"]
    df["Cabinn"] = df["Cabin"].notna().astype(int)
    df["Title"] = df["Name"].apply(extract_title)
    df["AgeBucket"] = df["Age"] // 15 * 15


print(train_data.head())
print(train_data["Survived"].value_counts())# Checking if the target is 0 and 1
print(train_data["Pclass"].value_counts())
print(train_data["Sex"].value_counts())
print(train_data["Embarked"].value_counts())

#Preprocessing pipelines
num_attrib = ["AgeBucket","Family","Fare"]
cat_attrib = [ "Pclass","Sex","Cabinn","Embarked","Title"]


num_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler())
])
cat_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("cat_encoder", OneHotEncoder(sparse_output=False)),
])

preprocess_pipeline  = ColumnTransformer([
    ("num",num_pipeline,num_attrib),
    ("cat",cat_pipeline,cat_attrib),
])

X_train = preprocess_pipeline.fit_transform(train_data[num_attrib + cat_attrib])
y_train = train_data["Survived"]

forest_clf = RandomForestClassifier(n_estimators=100, random_state=42)
svm_clf = SVC(gamma="auto")
Log_reg = LogisticRegression(max_iter=1000)
Forest = RandomForestClassifier(
    n_estimators=100,
    max_features= "sqrt",
    max_depth= 6,
    max_leaf_nodes=6,
    random_state=42
)

forest_scores = cross_val_score(forest_clf, X_train, y_train, cv=10).mean()
svc_scores = cross_val_score(svm_clf, X_train, y_train, cv=10).mean()
log_scores = cross_val_score(Log_reg, X_train, y_train, cv=10).mean()
Forest_score = cross_val_score(Forest, X_train, y_train, cv=10).mean()

y_cv_pred = cross_val_predict(Forest,X_train,y_train,cv=10)

param_grid= [{
    "n_estimators": [200,400],
    "max_depth":[None,5,10],
    "min_samples_leaf":[1,3,5],
    "max_features":["sqrt",0.5]
}]

grid_search = GridSearchCV(forest_clf,param_grid,cv=10,n_jobs=-1,verbose=1)
grid_search.fit(X_train,y_train)


print("Forest: ",forest_scores)
print("SVC: ",svc_scores)
print("Log: ",log_scores)
print("Random_Forest", Forest_score)
print(classification_report(y_train,y_cv_pred))
print("grid_search.best_params: ",grid_search.best_params_)
print("grid_search.best_score: ",grid_search.best_score_)

y_scores = cross_val_predict(Forest, X_train, y_train, cv=10, method="predict_proba")[:, 1]
precisions,recalls,thresholds = precision_recall_curve(y_train,y_scores)
plt.figure(figsize=(8,4))
plt.plot(thresholds,precisions[:-1],"b--",label="Precison",linewidth=2)
plt.plot(thresholds,recalls[:-1],"g-",label="Recall",linewidth=2)
plt.xlabel("Threshold")
plt.legend(loc="center left")
plt.grid(True)
plt.savefig("precisions_recall.png",dpi=150)
plt.show()

X_test = preprocess_pipeline.fit_transform(test_data[num_attrib + cat_attrib])
y_pred = grid_search.best_estimator_.predict(X_test)

submission = pd.DataFrame({
    "PassengerId": test_data["PassengerId"],
    "Survived": y_pred
})
submission.to_csv("Submission.csv", index = False)



