import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier


# Loading training data
X = pd.read_csv("data/titanic/train.csv")
X_test = pd.read_csv("data/titanic/test.csv")


# Assigning target variable to y
y = X.Survived.copy()

# Dropping columns that are not useful to train my model
X.drop(["Survived", "Name", "Ticket", "PassengerId"], axis=1, inplace=True)

# Replacing Cabin code with only first letter and replacing missing values with N
X.Cabin = X.Cabin.str[0]
X.Cabin = X.Cabin.fillna("N")

#Preserving Passenger Id so we can later descide whether that passenger survived or not and preparing testing data set
test_ids = X_test["PassengerId"]
X_test.drop(["Name", "Ticket", "PassengerId"], axis=1, inplace=True)
X_test["Cabin"] = X_test["Cabin"].str[0].fillna("N")

#saving categoral and numerical columns for preprocessing
cat_col = X.select_dtypes(include=["object", "string", "str"]).columns.tolist()
num_col = X.select_dtypes(include=["number"]).columns.tolist()

#Splitting data for training and testing
X_train, X_valid, y_train, y_valid = train_test_split(X, y, train_size=0.8, test_size=0.2, random_state=0, stratify=y)

#Creating the preprocessor
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_col),
    ("num", SimpleImputer(), num_col),
])

# fit on TRAIN ONLY, then transform everything
X_train_t = preprocessor.fit_transform(X_train)
X_valid_t = preprocessor.transform(X_valid)
X_test_t  = preprocessor.transform(X_test)

model = XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        early_stopping_rounds=20,
        eval_metric="logloss",
    )

model.fit(
    X_train_t, y_train,
    eval_set=[(X_valid_t, y_valid)],   # ← required for early stopping
    verbose=False,
)

preds = model.predict(X_test_t)
submission = pd.DataFrame({"PassengerId": test_ids, "Survived": preds.astype(int)})

#Saving the results
submission.to_csv("data/gender_submission.csv", index=False)
print("File saved successfully, ready to upload!")