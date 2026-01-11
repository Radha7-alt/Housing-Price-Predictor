import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from joblib import dump


def load_data():
    return pd.read_csv("Data.csv")


def split_data(housing):
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_index, test_index in split.split(housing, housing["CHAS"]):
        train_set = housing.loc[train_index]
        test_set = housing.loc[test_index]
    return train_set, test_set


def create_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])


def train_model(housing, labels):
    pipeline = create_pipeline()
    housing_prepared = pipeline.fit_transform(housing)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, labels)

    return model, pipeline, housing_prepared


def evaluate_model(model, housing_prepared, labels):
    scores = cross_val_score(
        model,
        housing_prepared,
        labels,
        scoring="neg_mean_squared_error",
        cv=10
    )
    rmse_scores = np.sqrt(-scores)
    print("Cross-validation RMSE scores:", rmse_scores)
    print("Mean RMSE:", rmse_scores.mean())


def main():
    housing = load_data()
    train_set, test_set = split_data(housing)

    housing_features = train_set.drop("MEDV", axis=1)
    housing_labels = train_set["MEDV"].copy()

    model, pipeline, housing_prepared = train_model(
        housing_features, housing_labels
    )

    evaluate_model(model, housing_prepared, housing_labels)

    # Save model and pipeline
    dump(model, "Dragon.joblib")
    dump(pipeline, "pipeline.joblib")

    # Final evaluation on test set
    X_test = test_set.drop("MEDV", axis=1)
    y_test = test_set["MEDV"].copy()
    X_test_prepared = pipeline.transform(X_test)

    final_predictions = model.predict(X_test_prepared)
    final_rmse = np.sqrt(mean_squared_error(y_test, final_predictions))
    print("Final RMSE on test set:", final_rmse)


if __name__ == "__main__":
    main()
