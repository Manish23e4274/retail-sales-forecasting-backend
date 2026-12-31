# --- 1. BRING IN OUR TOOLS ---
import io
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

# 5 Machine Learning models for regression (predicting numbers)
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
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

    clues = ["store", "month", "day_of_week", "is_weekend", "yesterday_sales", "last_week_avg"]
    X = table[clues]
    y = table[target_col]

    split_point = int(len(table) * 0.70)
    if split_point < 1 or split_point >= len(table):
        raise HTTPException(status_code=400, detail="Dataset is too small for a 70/30 split.")

    X_study, y_study = X.iloc[:split_point], y.iloc[:split_point]
    X_exam, y_exam = X.iloc[split_point:], y.iloc[split_point:]

    # Step G: Train, grade, and rank the 5 models
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=50, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=50, random_state=42),
        "k-NN": KNeighborsRegressor(n_neighbors=min(5, len(X_study))),
    }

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
        "winning_model": best_model_name,
        "next_sales_forecast": next_sales_prediction,
        "leaderboard": leaderboard,
    }
        
