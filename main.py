# --- 1. BRING IN OUR TOOLS ---
import io
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

app = FastAPI(title="Retail Sales Forecasting API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class NaiveLag1Regressor(BaseEstimator, RegressorMixin):
    """Trivial baseline: predicts the prior observed sales value (yesterday_sales)."""

    def __init__(self, fallback_col: str = "yesterday_sales"):
        self.fallback_col = fallback_col
        self.mean_value_: float = 0.0

    def fit(self, X, y):
        if hasattr(y, "mean"):
            self.mean_value_ = float(y.mean())
        else:
            self.mean_value_ = float(np.mean(y))
        return self

    def predict(self, X):
        if isinstance(X, pd.DataFrame) and self.fallback_col in X.columns:
            return pd.to_numeric(X[self.fallback_col], errors="coerce").fillna(self.mean_value_).to_numpy()
        arr = np.asarray(X)
        if arr.ndim == 2 and arr.shape[1] >= 4:
            return arr[:, 3]
        return np.full(len(arr), self.mean_value_)


@app.get("/")
def home():
    return {"message": "Sales Forecasting App Backend is Awake and Running!"}


@app.get("/health")
def health():
    return {"status": "ok"}


def build_models(n_train_rows: int) -> dict:
    numeric_features = ["month", "day_of_week", "is_weekend", "yesterday_sales", "last_week_avg"]
    categorical_features = ["store"]

    linear_preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_features,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    tree_preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="passthrough",
    )

    n_neighbors = max(1, min(5, n_train_rows))

    return {
        "Naive Baseline (Lag-1)": NaiveLag1Regressor(fallback_col="yesterday_sales"),
        "Linear Regression": Pipeline([
            ("prep", linear_preprocess),
            ("model", LinearRegression()),
        ]),
        "k-NN": Pipeline([
            ("prep", linear_preprocess),
            ("model", KNeighborsRegressor(n_neighbors=n_neighbors)),
        ]),
        "Decision Tree": Pipeline([
            ("prep", tree_preprocess),
            ("model", DecisionTreeRegressor(random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("prep", tree_preprocess),
            ("model", RandomForestRegressor(n_estimators=50, random_state=42)),
        ]),
        "XGBoost": Pipeline([
            ("prep", tree_preprocess),
            ("model", XGBRegressor(n_estimators=50, random_state=42)),
        ]),
    }


@app.post("/forecast")
async def forecast_sales(file: UploadFile = File(...)):
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        table = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV file: {exc}")

    table.columns = [str(col).strip().lower() for col in table.columns]

    if "date" not in table.columns:
        raise HTTPException(status_code=400, detail="CSV must include a 'date' column.")

    for candidate in ("weekly_sales", "amount", "sales"):
        if candidate in table.columns:
            target_col = candidate
            break
    else:
        raise HTTPException(
            status_code=400,
            detail="CSV must include 'weekly_sales', 'amount', or 'sales'.",
        )

    table["date"] = pd.to_datetime(table["date"], dayfirst=True, errors="coerce")
    table[target_col] = pd.to_numeric(table[target_col], errors="coerce")
    table = table.dropna(subset=["date", target_col]).sort_values("date").reset_index(drop=True)

    if "store" not in table.columns:
        table["store"] = 1
    table["store"] = table["store"].fillna(1).astype(str)

    table["month"] = table["date"].dt.month
    table["day_of_week"] = table["date"].dt.dayofweek
    table["is_weekend"] = (table["day_of_week"] >= 5).astype(int)
    table["yesterday_sales"] = table[target_col].shift(1)
    table["last_week_avg"] = table[target_col].rolling(7).mean().shift(1)

    table = table.dropna().reset_index(drop=True)

    if len(table) < 10:
        raise HTTPException(
            status_code=400,
            detail="Not enough usable rows after cleaning (need at least 10 valid rows).",
        )

    categorical_features = ["store"]
    numeric_features = ["month", "day_of_week", "is_weekend", "yesterday_sales", "last_week_avg"]
    clues = categorical_features + numeric_features

    X = table[clues]
    y = table[target_col]
    dates = table["date"]

    split_point = int(len(table) * 0.70)
    if split_point < 1 or split_point >= len(table):
        raise HTTPException(status_code=400, detail="Dataset is too small for a 70/30 split.")

    X_study, y_study = X.iloc[:split_point], y.iloc[:split_point]
    X_exam, y_exam = X.iloc[split_point:], y.iloc[split_point:]

    train_start = dates.iloc[0].strftime("%Y-%m-%d")
    train_end = dates.iloc[split_point - 1].strftime("%Y-%m-%d")
    exam_start = dates.iloc[split_point].strftime("%Y-%m-%d")
    exam_end = dates.iloc[-1].strftime("%Y-%m-%d")

    n_splits = min(4, max(2, len(X_study) // 20))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    cv_summary = {}
    models_for_cv = build_models(max(1, len(X_study) // (n_splits + 1)))
    for name, model in models_for_cv.items():
        fold_mae, fold_rmse, fold_r2 = [], [], []
        for tr_idx, va_idx in tscv.split(X_study):
            model.fit(X_study.iloc[tr_idx], y_study.iloc[tr_idx])
            preds = model.predict(X_study.iloc[va_idx])
            fold_mae.append(mean_absolute_error(y_study.iloc[va_idx], preds))
            fold_rmse.append(root_mean_squared_error(y_study.iloc[va_idx], preds))
            if len(va_idx) >= 2 and np.var(y_study.iloc[va_idx]) > 0:
                fold_r2.append(r2_score(y_study.iloc[va_idx], preds))

        cv_summary[name] = {
            "folds": n_splits,
            "mae_mean": round(float(np.mean(fold_mae)), 2),
            "mae_std": round(float(np.std(fold_mae)), 2),
            "rmse_mean": round(float(np.mean(fold_rmse)), 2),
            "rmse_std": round(float(np.std(fold_rmse)), 2),
            "r2_mean": round(float(np.mean(fold_r2)), 4) if fold_r2 else None,
            "r2_std": round(float(np.std(fold_r2)), 4) if fold_r2 else None,
        }

    models = build_models(len(X_study))
    leaderboard = []
    best_model = None
    best_model_name = ""
    lowest_error = float("inf")

    for name, model in models.items():
        model.fit(X_study, y_study)
        guesses = model.predict(X_exam)

        mae = round(float(mean_absolute_error(y_exam, guesses)), 2)
        rmse = round(float(root_mean_squared_error(y_exam, guesses)), 2)
        r2 = round(float(r2_score(y_exam, guesses)), 4)

        leaderboard.append({
            "model": name,
            "is_baseline": name.startswith("Naive Baseline"),
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "cv": cv_summary[name],
            "is_winner": False,
        })

        if mae < lowest_error:
            lowest_error = mae
            best_model = model
            best_model_name = name

    leaderboard.sort(key=lambda item: item["mae"])
    leaderboard[0]["is_winner"] = True

    next_sales_prediction = round(float(best_model.predict(X.iloc[[-1]])[0]), 2)

    # Step 6: Recursive 7-step forecast trajectory
    horizon = 7
    step_days = 7
    if len(dates) >= 2:
        median_gap = int(dates.diff().dt.days.dropna().median())
        if 1 <= median_gap <= 3:
            step_days = 1

    forecast_series = []
    sim_row = X.iloc[[-1]].copy()
    last_date = dates.iloc[-1]
    recent_sales = list(y.tail(7).astype(float))

    for step in range(1, horizon + 1):
        pred = float(best_model.predict(sim_row)[0])
        pred_rounded = round(pred, 2)
        next_date = last_date + pd.Timedelta(days=step_days * step)

        forecast_series.append({
            "step": step,
            "date": next_date.strftime("%Y-%m-%d"),
            "forecast": pred_rounded,
        })

        recent_sales.append(pred)
        recent_sales = recent_sales[-7:]
        if "yesterday_sales" in sim_row.columns:
            sim_row["yesterday_sales"] = pred
        if "last_week_avg" in sim_row.columns:
            sim_row["last_week_avg"] = float(np.mean(recent_sales))
        if "month" in sim_row.columns:
            sim_row["month"] = next_date.month
        if "day_of_week" in sim_row.columns:
            sim_row["day_of_week"] = next_date.dayofweek
        if "is_weekend" in sim_row.columns:
            sim_row["is_weekend"] = int(next_date.dayofweek >= 5)

    return {
        "total_rows_used": len(table),
        "study_rows": len(X_study),
        "exam_rows": len(X_exam),
        "date_ranges": {
            "study": f"{train_start} to {train_end}",
            "exam": f"{exam_start} to {exam_end}",
        },
        "cv_folds": n_splits,
        "winning_model": best_model_name,
        "next_sales_forecast": next_sales_prediction,
        "forecast_series": forecast_series,
        "leaderboard": leaderboard,
    }
