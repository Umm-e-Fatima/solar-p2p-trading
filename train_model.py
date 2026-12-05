import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")  # save charts without opening windows
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

GEN_PATH = "data/Plant_1_Generation_Data.csv"
WEA_PATH = "data/Plant_1_Weather_Sensor_Data.csv"
FEATURES = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "hour"]
TARGET = "AC_POWER"
MIN_INVERTERS = 18   # keep timestamps where at least 18 of 22 inverters reported

def load_and_clean():
    """Phase 1: read, merge and clean the two files."""
    gen = pd.read_csv(GEN_PATH)
    wea = pd.read_csv(WEA_PATH)
    print("Loaded generation:", gen.shape, "| weather:", wea.shape)

    # The two files use different date formats
    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format="%d-%m-%Y %H:%M")
    wea["DATE_TIME"] = pd.to_datetime(wea["DATE_TIME"])

    # One power value per timestamp: mean across the inverters that reported
    gen_ts = gen.groupby("DATE_TIME").agg(
        AC_POWER=("AC_POWER", "mean"),
        n_inverters=("SOURCE_KEY", "nunique"),
    ).reset_index()
    gen_ts = gen_ts[gen_ts["n_inverters"] >= MIN_INVERTERS].reset_index(drop=True)

    # Merge with weather (inner = only timestamps present in both files)
    wea_small = wea[["DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]]
    df = pd.merge(gen_ts, wea_small, on="DATE_TIME", how="inner")
    df = df.sort_values("DATE_TIME").reset_index(drop=True)
    print("Rows after merge:", len(df))

    # Remove night-time rows (no sunlight, nothing to learn)
    df = df[df["IRRADIATION"] > 0].reset_index(drop=True)
    print("Rows after removing night:", len(df))

    # Feature: time of day as a decimal hour
    df["hour"] = df["DATE_TIME"].dt.hour + df["DATE_TIME"].dt.minute / 60
    return df


def split_data(df):
    """Time-based split: first 80% for training, last 20% for testing (no shuffling)."""
    df = df.sort_values("DATE_TIME").reset_index(drop=True)
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    print("Train:", train.shape, train["DATE_TIME"].min(), "to", train["DATE_TIME"].max())
    print("Test: ", test.shape, test["DATE_TIME"].min(), "to", test["DATE_TIME"].max())
    return train, test


def train_models(X_train, y_train):
    """Phase 2: train Random Forest and Linear Regression (with scaling)."""
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    lr = make_pipeline(StandardScaler(), LinearRegression())
    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)
    return rf, lr


def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "Model": name,
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }


def save_charts(test, y_test, pred):
    plt.figure(figsize=(12, 4))
    plt.plot(test["DATE_TIME"], y_test, label="Actual")
    plt.plot(test["DATE_TIME"], pred, label="Predicted (Random Forest)")
    plt.legend()
    plt.title("Actual vs predicted AC power (test set)")
    plt.savefig("figures/actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, pred, s=10)
    plt.plot([0, y_test.max()], [0, y_test.max()], "r--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.savefig("figures/scatter_pred_actual.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    os.makedirs("figures", exist_ok=True)

    df = load_and_clean()
    train, test = split_data(df)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    rf, lr = train_models(X_train, y_train)

    results = pd.DataFrame([
        evaluate("Random Forest", rf, X_test, y_test),
        evaluate("Linear Regression", lr, X_test, y_test),
    ])
    print("\nResults on the test set:")
    print(results.round(3).to_string(index=False))
    results.round(3).to_csv("figures/results.csv", index=False)

    # Overfitting check for the Random Forest
    print("\nRandom Forest R2 -> train:", round(r2_score(y_train, rf.predict(X_train)), 3),
          "| test:", round(r2_score(y_test, rf.predict(X_test)), 3))

    save_charts(test, y_test, rf.predict(X_test))

    # Pick the best model by RMSE and save it for the Streamlit app
    best_name = results.sort_values("RMSE").iloc[0]["Model"]
    best_model = rf if best_name == "Random Forest" else lr
    joblib.dump(best_model, "model.pkl")
    joblib.dump(FEATURES, "features.pkl")
    print("\nBest model:", best_name, "-> saved model.pkl and features.pkl")


if __name__ == "__main__":
    main()