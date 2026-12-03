"""第一步：載入 seaborn Titanic，清理、轉換後輸出 CSV。"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "titanic_cleaned.csv"
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
TARGET = "survived"
SEX_CODES = {"male": 0, "female": 1}
PORT_CODES = {"S": 0, "C": 1, "Q": 2}


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """只做不依賴整體統計的轉換，避免將測試資料資訊帶進訓練。"""
    # alive 與答案相同；class / embark_town 是重複資訊；deck 缺值過多。
    # 使用白名單欄位，亦排除 who、adult_male、alone 等衍生欄位。
    data = raw[FEATURES + [TARGET]].copy()
    numeric = ["pclass", "age", "sibsp", "parch", "fare", TARGET]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # 沒有標籤、必要數值不合法的列無法用於監督式訓練。
    valid = (
        data[TARGET].isin([0, 1])
        & data["pclass"].isin([1, 2, 3])
        & data["sex"].isin(SEX_CODES)
        & data["sibsp"].between(0, 20)
        & data["parch"].between(0, 20)
        & data["sibsp"].mod(1).eq(0)
        & data["parch"].mod(1).eq(0)
        & data["fare"].between(0, 10000)
    )
    data = data.loc[valid].copy()
    # 年齡缺值或不合理值先用 -1 標記；訓練時才以訓練集的中位數補值。
    data["age"] = data["age"].where(data["age"].between(0, 120), -1.0)
    data["sex"] = data["sex"].map(SEX_CODES).astype(int)
    # -1 代表未知登船港口，保留為獨立類別。
    data["embarked"] = data["embarked"].map(PORT_CODES).astype("float64").fillna(-1).astype(int)
    for column in ["pclass", "sibsp", "parch", TARGET]:
        data[column] = data[column].astype(int)
    # 不以欄位相同為由刪除乘客：不同乘客可能擁有完全相同的特徵。
    if data.empty:
        raise ValueError("清理後沒有可用的乘客資料，請檢查來源資料。")
    return data.reset_index(drop=True)


def prepare_data(output_path: Path = CSV_PATH) -> pd.DataFrame:
    """首次下載需要網路；將 seaborn 快取放在專案資料夾。"""
    # 網頁推論不需要 seaborn，延後匯入以縮短介面的啟動時間。
    import seaborn as sns

    cache_dir = BASE_DIR / "data" / "seaborn_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = sns.load_dataset("titanic", data_home=str(cache_dir))
    cleaned = clean_data(raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"原始資料：{len(raw)} 筆；清理後：{len(cleaned)} 筆")
    print(f"CSV 已儲存：{output_path}")
    return cleaned


if __name__ == "__main__":
    prepare_data()
