"""Prediksi risiko attrition karyawan Jaya Jaya Maju.

Cara pakai:
    python prediction.py [berkas_input.csv] [berkas_output.csv]

Contoh:
    python prediction.py data/employee_data.csv output/prediction_result.csv

Berkas input harus memiliki kolom yang sama dengan data/employee_data.csv
(kolom Attrition, EmployeeId, dan kolom konstan boleh ada atau tidak).
"""
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = Path("model/attrition_model.joblib")
TRAIN_DATA = Path("data/employee_data.csv")
RANDOM_STATE = 42
BEST_C = 0.1          # parameter terbaik dari notebook
BEST_THRESHOLD = 0.55  # ambang keputusan dari notebook
DROP_COLS = ["EmployeeId", "EmployeeCount", "StandardHours", "Over18", "Attrition"]


def train_model():
    """Melatih ulang model dengan konfigurasi yang sama seperti di notebook.

    Dipakai jika berkas model belum ada atau tidak cocok dengan versi library yang terpasang.
    """
    data = pd.read_csv(TRAIN_DATA).dropna(subset=["Attrition"])
    y = data["Attrition"].astype(int)
    X = data.drop(columns=DROP_COLS)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    model = Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(C=BEST_C, max_iter=2000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)
    bundle = {"model": model, "threshold": BEST_THRESHOLD, "features": X.columns.tolist()}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def load_model():
    if MODEL_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # versi library berbeda -> dianggap tidak cocok
                return joblib.load(MODEL_PATH)
        except Exception as exc:  # noqa: BLE001
            print(f"Model tersimpan tidak dapat dipakai ({type(exc).__name__}). Melatih ulang...")
    else:
        print("Berkas model belum ada. Melatih model dari data/employee_data.csv...")
    return train_model()


def main():
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else TRAIN_DATA
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("output/prediction_result.csv")

    data = pd.read_csv(input_path)
    bundle = load_model()
    features = bundle["features"]

    missing = [c for c in features if c not in data.columns]
    if missing:
        sys.exit(f"Kolom berikut tidak ada pada berkas input: {missing}")

    proba = bundle["model"].predict_proba(data[features])[:, 1]
    result = pd.DataFrame({
        "EmployeeId": data["EmployeeId"] if "EmployeeId" in data.columns else range(1, len(data) + 1),
        "attrition_probability": proba.round(3),
        "predicted_attrition": (proba >= bundle["threshold"]).astype(int),
    })
    result["risk_label"] = result["predicted_attrition"].map({1: "Berisiko keluar", 0: "Cenderung bertahan"})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    n_risk = int(result["predicted_attrition"].sum())
    print(f"Total karyawan: {len(result)} | berisiko keluar: {n_risk} ({n_risk / len(result):.1%})")
    print(f"Ambang keputusan: {bundle['threshold']}")
    print(f"Hasil disimpan di: {output_path}")
    print(result.sort_values("attrition_probability", ascending=False).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
