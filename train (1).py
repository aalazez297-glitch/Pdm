"""Train RUL models on NASA C-MAPSS FD001."""
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
CAP = 125  # RUL values above this are treated as equally healthy


def load(path):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df.columns = COLS
    return df


def main():
    train, test = load("train_FD001.txt"), load("test_FD001.txt")
    truth = pd.read_csv("RUL_FD001.txt", header=None)[0]
    train = train.dropna()
    last = train.groupby("unit")["cycle"].transform("max")
    y = (last - train["cycle"]).clip(upper=CAP)
    feats = [c for c in COLS[2:] if train[c].std() > 1e-4]  # drop constant sensors
    test_last = test.groupby("unit").tail(1)
    y_test = truth.clip(upper=CAP).values

    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1),
    }
    results = {}
    for name, m in models.items():
        m.fit(train[feats], y)
        p = m.predict(test_last[feats])
        results[name] = {"RMSE": float(np.sqrt(mean_squared_error(y_test, p))),
                         "MAE": float(mean_absolute_error(y_test, p))}
    table = pd.DataFrame(results).T
    best = table["RMSE"].idxmin()
    table.to_csv("results.csv")
    joblib.dump({"model": models[best], "features": feats, "name": best}, "model.joblib")
    print(table.round(2), "\nBest model:", best)


if __name__ == "__main__":
    main()
