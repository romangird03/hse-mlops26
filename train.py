import os
import pickle
from pathlib import Path
import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

def prepare_data(data):
    return data.drop_duplicates()

def build_pipeline(features, n_estimators=100):
    categorical = ["neighbourhood_cleansed", "property_type", "room_type"]
    numeric = features.columns.drop(categorical).tolist()
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])

    return Pipeline([
        ("preprocess", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )),
    ])

def main():
    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
    )
    response = s3.get_object(
        Bucket="mlops26-course-bucket",
        Key="prepared/listings.csv",
    )
    with response["Body"] as body:
        df = prepare_data(pd.read_csv(body, dtype={"listing_id": "string"}))

    print(df["snapshot_date"].value_counts().sort_index())
    train = df.loc[df["snapshot_date"] == "2026-03-21"]
    valid = df.loc[df["snapshot_date"] == "2026-06-19"]
    test = df.loc[df["snapshot_date"] == "2026-09-17"]
    median_price = train["price"].median()
    baseline_mae = (valid["price"] - median_price).abs().mean()
    print(f"Медиана цены на train: {median_price}")
    print(f"Базовый MAE на validation: {baseline_mae}")
    excluded = ["price", "listing_id", "snapshot_date"]
    X_train = train.drop(columns=excluded)
    X_test = test.drop(columns=excluded)

    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, train["price"])
    predictions = pipeline.predict(X_test)
    print(f"MAE на сентябре: {mean_absolute_error(test['price'], predictions)}")

    model_path = Path(os.getenv("MODEL_PATH", "model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    with model_path.open("rb") as file:
        loaded_pipeline = pickle.load(file)
    np.testing.assert_allclose(loaded_pipeline.predict(X_test), predictions)
    print("Прогнозы после загрузки совпадают")

if __name__ == "__main__":
    main()