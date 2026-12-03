"""第二步：讀取清理後的 CSV，訓練並儲存隨機森林分類模型。"""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from prepare_data import BASE_DIR, CSV_PATH, FEATURES, TARGET

MODEL_PATH = BASE_DIR / "models" / "titanic_random_forest.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
RANDOM_STATE = 42


def csv_digest(path: Path = CSV_PATH) -> str:
    """讓介面能確認模型與 CSV 來自同一版本。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_pipeline() -> Pipeline:
    # 只在 fit 時學習年齡中位數；另加缺值指標，保留原本年齡未知的訊息。
    preprocess = ColumnTransformer(
        transformers=[
            ("age", SimpleImputer(missing_values=-1, strategy="median", add_indicator=True), ["age"]),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["pclass", "sex", "embarked"]),
            ("numeric", "passthrough", ["sibsp", "parch", "fare"]),
        ]
    )
    forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocess), ("classifier", forest)])


def train_model(
    csv_path: Path = CSV_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict:
    if not csv_path.exists():
        raise FileNotFoundError("找不到清理後的 CSV，請先執行 python prepare_data.py。")
    data = pd.read_csv(csv_path)
    if not set(FEATURES + [TARGET]).issubset(data.columns):
        raise ValueError("CSV 欄位不完整，請重新執行 prepare_data.py。")
    if data[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("CSV 含有未處理的缺值，請重新執行 prepare_data.py。")
    if set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("標籤必須同時包含未生存（0）與生存（1）。")

    # 分層抽樣，讓訓練集與測試集維持相近的生存比例。
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2,
        random_state=RANDOM_STATE, stratify=data[TARGET],
    )
    model = build_pipeline()
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    survival_index = list(model.classes_).index(1)
    probability = model.predict_proba(x_test)[:, survival_index]
    metrics = {
        "total_rows": len(data),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        "random_state": RANDOM_STATE,
        "csv_sha256": csv_digest(csv_path),
        "sklearn_version": sklearn.__version__,
    }
    # 儲存完整 Pipeline，確保網頁推論與訓練使用相同的轉換。
    # 保留以 80% 資料訓練的模型，介面指標對應的就是此模型。
    artifact = {"model": model, "features": FEATURES, "metrics": metrics}
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"訓練集：{len(x_train)} 筆；測試集：{len(x_test)} 筆")
    print(f"測試準確率：{metrics['accuracy']:.2%}；ROC AUC：{metrics['roc_auc']:.3f}")
    print(f"模型已儲存：{model_path}")
    return artifact


if __name__ == "__main__":
    train_model()
