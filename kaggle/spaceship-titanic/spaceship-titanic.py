# %%
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

# %%
df = pd.read_csv("data/spaceship-titanic/train.csv")

X = df.drop(columns=["Transported"]).copy()
y = df["Transported"].astype(int)

# %%
cabin_parts = X["Cabin"].str.split("/", expand=True)
X["Deck"] = cabin_parts[0]
X["CabinNum"] = pd.to_numeric(cabin_parts[1],errors="coerce")
X["Side"] = cabin_parts[2]

X.head()

X = X.drop(columns=["Cabin", "PassengerId", "Name"])

# %%
spending_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

X["TotalSpent"] = X[spending_cols].sum(axis=1)
X.head()

# %%
cat_cols = X.select_dtypes(include=["str", "object"]).columns.to_list()
num_cols = X.select_dtypes(include=["int", "float64"]).columns.to_list()


# %%
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ('scaler', StandardScaler())
]
)

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ('num_process', num_pipeline, num_cols),
    ('cat_process', cat_pipeline, cat_cols)
])

# %%
model = XGBClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=2,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

# %%
X_train_t = preprocessor.fit_transform(X)


# %%
model.fit(X_train_t, y)


X_test = pd.read_csv("data/spaceship-titanic/train.csv")
passengers = X_test["PassengerId"]
X_test = X_test.drop(["Name", "PassengerId"], axis=1)


cabin_parts = X_test["Cabin"].str.split("/", expand=True)

X_test["Deck"] = cabin_parts[0]
X_test["CabinNum"] = pd.to_numeric(cabin_parts[1],errors="coerce")
X_test["Side"] = cabin_parts[2]
X_test["TotalSpent"] = X[spending_cols].sum(axis=1)

X_test = preprocessor.transform(X_test)

y_test = model.predict(X_test)

results = pd.DataFrame({"PassengerId": list(passengers.iloc[:]), "Transported": list(map(bool,y_test))})


passengers.to_csv("data/spaceship-titanic/results.csv",index=False)