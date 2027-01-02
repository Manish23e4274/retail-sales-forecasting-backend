# --- 1. BRING IN OUR TOOLS ---
import io
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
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

# Allow requests from apps/browsers without CORS blocks
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
    # Step A: Read uploaded CSV safely
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        table = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV file: {exc}")

    # Step B: Normalize column names
    table.columns = [str(col).strip().lower() for col in table.columns]

    if "date" not in table.columns:
        raise HTTPException(status_code=400, detail="CSV must include a 'date' column.")

    # Step C: Pick the sales column
    for candidate in ("weekly_sales", "amount", "sales"):
        if candidate in table.columns:
            target_col = candidate
            break
    else:
        raise HTTPException(
            status_code=400,
            detail="CSV must include 'weekly_sales', 'amount', or 'sales'.",
        )

    # Step D: Clean dates, numbers, and sort chronologically
    table["date"] = pd.to_datetime(table["date"], dayfirst=True, errors="coerce")
    table[target_col] = pd.to_numeric(table[target_col], errors="coerce")
    table = table.dropna(subset=["date", target_col]).sort_values("date").reset_index(drop=True)

    if "store" not in table.columns:
        table["store"] = 1
    table["store"] = table["store"].fillna(1).astype(str)

    # Step E: Build calendar, lag, and rolling features (no future peeking)
    table["month"] = table["date"].dt.month
    table["day_of_week"] = table["date"].dt.dayofweek
    table["is_weekend"] = (table["day_of_week"] >= 5).astype(int)
    table["yesterday_sales"] = table[target_col].shift(1)
    table["last_week_avg"] = table[target_col].rolling(7).mean().shift(1)

    table = table.dropna().reset_index(drop=True)

    # Step F: Guard against tiny CSVs that leave no train/exam rows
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

    # Step G: Rolling-origin / expanding-window time-series CV (up to 4 folds)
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

    # Step H: Train, grade, and rank the 5 models on the 70/30 chronological split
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
        "leaderboard": leaderboard,
    }
