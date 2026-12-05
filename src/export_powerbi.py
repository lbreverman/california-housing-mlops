import json
from pathlib import Path
import joblib
import pandas as pd

EXPORT_DIR = Path("powerbi_exports")
EXPORT_DIR.mkdir(exist_ok=True)


def export_star_schema():
    # 1. Load prepared dataset & trained model
    df = pd.read_csv("data/california_housing.csv")
    model = joblib.load("models/random_forest_model.joblib")

    # 2. Build Dim_Income_Tier (1-to-many dimension table)
    unique_tiers = sorted(df["IncomeCategory"].dropna().unique())
    tier_lookup = {tier: idx + 1 for idx, tier in enumerate(unique_tiers)}

    dim_income = pd.DataFrame([
        {
            "Income_Category_ID": tier_lookup[tier],
            "Income_Category_Name": tier,
            "Sort_Order": tier_lookup[tier],
        }
        for tier in unique_tiers
    ])
    dim_income.to_csv(EXPORT_DIR / "Dim_Income_Tier.csv", index=False)

    # 3. Build Fact_Predictions (20,640 housing blocks)
    feature_cols = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude",
        "IncomeCategory"
    ]
    preds = model.predict(df[feature_cols])

    # Match the 70% Reference / 30% Current split from monitor_drift.py
    split_idx = int(len(df) * 0.70)
    dataset_split = ["Reference (70%)" if i < split_idx else "Current (30%)" for i in range(len(df))]

    fact_predictions = pd.DataFrame({
        "Block_ID": range(1, len(df) + 1),
        "Income_Category_ID": df["IncomeCategory"].map(tier_lookup),
        "Dataset_Split": dataset_split,
        "Latitude": df["Latitude"],
        "Longitude": df["Longitude"],
        "HouseAge": df["HouseAge"],
        "AveRooms": df["AveRooms"],
        "AveBedrms": df["AveBedrms"],
        "Population": df["Population"],
        "AveOccup": df["AveOccup"],
        "MedInc": df["MedInc"],
        "Actual_Price_100k": df["MedHouseValue"],
        "Predicted_Price_100k": preds.round(4),
        "Residual_Error": (df["MedHouseValue"] - preds).round(4),
        "Abs_Error": (df["MedHouseValue"] - preds).abs().round(4),
    })
    fact_predictions.to_csv(EXPORT_DIR / "Fact_Predictions.csv", index=False)

    # 4. Build Fact_Model_Experiments (Deduplicated MLflow runs + Baseline models)
    with open("reports/model_comparison.json", "r") as f:
        comp_data = json.load(f)

    comp_df = pd.DataFrame(comp_data).drop_duplicates(
        subset=["params.model_type", "params.n_estimators", "params.max_depth"]
    )

    exp_rows = []
    for _, row in comp_df.iterrows():
        n_est = row.get("params.n_estimators", "N/A")
        depth = row.get("params.max_depth", "None")
        exp_rows.append({
            "Run_ID": row["run_id"][:8],
            "Model_Variant": f"Random Forest (trees={n_est}, depth={depth})",
            "Model_Family": "Random Forest",
            "Num_Trees": str(n_est),
            "Max_Depth": str(depth),
            "MAE": round(float(row["metrics.mae"]), 4),
            "RMSE": round(float(row["metrics.rmse"]), 4),
            "R2_Score": round(float(row["metrics.r2"]), 4),
            "Source": "MLflow Experiment",
        })

    baselines = [
        ("baseline_dt", "Decision Tree (Baseline)", "Decision Tree", "N/A", "None", 0.4558, 0.7152, 0.6097, "Baseline Benchmark"),
        ("baseline_lr", "Linear Regression (Baseline)", "Linear Regression", "N/A", "N/A", 0.5344, 0.7413, 0.5806, "Baseline Benchmark"),
    ]
    for b in baselines:
        exp_rows.append({
            "Run_ID": b[0],
            "Model_Variant": b[1],
            "Model_Family": b[2],
            "Num_Trees": b[3],
            "Max_Depth": b[4],
            "MAE": b[5],
            "RMSE": b[6],
            "R2_Score": b[7],
            "Source": b[8],
        })

    fact_experiments = pd.DataFrame(exp_rows).sort_values(by="R2_Score", ascending=False)
    fact_experiments["Is_Best_Model"] = fact_experiments["R2_Score"] == fact_experiments["R2_Score"].max()
    fact_experiments.to_csv(EXPORT_DIR / "Fact_Model_Experiments.csv", index=False)

    # 5. Build Fact_Data_Drift (From reports/drift_report.json)
    with open("reports/drift_report.json", "r") as f:
        drift_data = json.load(f)

    sig_level = drift_data.get("significance_level", 0.05)
    drift_rows = []
    for feature, stats in drift_data["feature_results"].items():
        drift_rows.append({
            "Feature_Name": feature,
            "KS_Statistic": round(float(stats["ks_statistic"]), 4),
            "P_Value": float(stats["p_value"]),
            "Significance_Threshold": sig_level,
            "Drift_Detected": bool(stats["drift_detected"]),
            "Drift_Status": "Drift Detected" if stats["drift_detected"] else "Stable",
        })

    fact_drift = pd.DataFrame(drift_rows).sort_values(by="KS_Statistic", ascending=False)
    fact_drift.to_csv(EXPORT_DIR / "Fact_Data_Drift.csv", index=False)

    print("Exported 4 Star Schema tables to 'powerbi_exports/':")
    for csv_file in sorted(EXPORT_DIR.glob("*.csv")):
        print(f"  - {csv_file.name}")


if __name__ == "__main__":
    export_star_schema()