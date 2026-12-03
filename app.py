"""鐵達尼號生存預測：執行 python -m streamlit run app.py。"""

import joblib
import pandas as pd
import sklearn
import streamlit as st

from prepare_data import CSV_PATH, FEATURES
from train_model import MODEL_PATH, csv_digest

st.set_page_config(page_title="鐵達尼號｜生存預測實驗室", page_icon="🚢", layout="wide")

# 只調整視覺樣式，保留 Streamlit 原生表單的鍵盤操作與響應式配置。
st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2.5rem;}
    h1, h2, h3 {letter-spacing: -.025em;}
    .hero {background: #102d46; color: #f5f8fc; padding: 2rem;
           border-radius: 18px; margin-bottom: 1.5rem; border-top: 5px solid #20b8aa;}
    .hero .eyebrow {color: #73dace; letter-spacing: .16em; font-size: .875rem;}
    .hero h1 {color: white; font-size: clamp(1.8rem, 4vw, 2.8rem); padding: .6rem 0;}
    .hero p {color: #d9e5ed; max-width: 48rem; margin: 0; font-size: 1rem;}
    [data-testid="stMetric"] {background: white; border: 1px solid #dce6ee;
                              border-radius: 12px; padding: 1rem;}
    </style>
    <div class="hero">
      <div class="eyebrow">TITANIC · 1912 · MACHINE LEARNING</div>
      <h1>鐵達尼號生存預測實驗室</h1>
      <p>從一份乘客資料，認識機器學習。設定乘客條件，讓隨機森林模型估計生存機率。</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifact(model_timestamp: int, data_hash: str) -> dict:
    """以檔案版本作為快取鍵；重新訓練或更新 CSV 時自動重新載入。"""
    # 僅載入本專案自行訓練的模型，不接受使用者上傳的 joblib 檔案。
    artifact = joblib.load(MODEL_PATH)
    if artifact["metrics"]["csv_sha256"] != data_hash:
        raise ValueError("CSV 已更新，請重新執行 python train_model.py，讓模型與資料一致。")
    if artifact["metrics"]["sklearn_version"] != sklearn.__version__:
        raise ValueError("scikit-learn 版本已變更，請重新執行 python train_model.py。")
    if artifact["features"] != FEATURES:
        raise ValueError("模型欄位版本不符，請重新執行 python train_model.py。")
    return artifact


if not CSV_PATH.exists() or not MODEL_PATH.exists():
    st.info("請先完成資料清理與模型訓練，再重新整理此頁面。")
    st.code("python prepare_data.py\npython train_model.py", language="bash")
    st.stop()

try:
    artifact = load_artifact(MODEL_PATH.stat().st_mtime_ns, csv_digest())
except Exception as error:
    st.error(f"模型載入失敗：{error}")
    st.code("python train_model.py", language="bash")
    st.stop()

model = artifact["model"]
metrics = artifact["metrics"]
stats = st.columns(3)
stats[0].metric("歷史乘客資料", f"{metrics['total_rows']:,} 筆")
stats[1].metric("測試集準確率", f"{metrics['accuracy']:.1%}")
stats[2].metric("獨立測試資料", f"{metrics['test_rows']} 筆")
st.caption("準確率來自未參與訓練的 20% 測試集，並不代表單一乘客的生存機率。")

prediction_tab, details_tab = st.tabs(["乘客生存預測", "資料與模型說明"])
with prediction_tab:
    form_column, result_column = st.columns([1.25, 1], gap="large")
    with form_column:
        st.subheader("設定乘客資料")
        st.write("填入以下七項條件，按下按鈕即可查看模型預測。")
        # 表單將所有欄位一次送出，只在按下按鈕後進行預測。
        with st.form("passenger_form"):
            left, right = st.columns(2)
            pclass = left.selectbox("船艙等級", [1, 2, 3], index=2,
                                   format_func=lambda value: {1: "一等艙", 2: "二等艙", 3: "三等艙"}[value])
            sex = right.selectbox("性別（歷史資料分類）", [0, 1],
                                  format_func=lambda value: {0: "男性", 1: "女性"}[value])
            age = left.number_input("年齡（歲）", min_value=0.0, max_value=100.0, value=30.0, step=0.5,
                                    help="未滿一歲可輸入小數，例如 0.5 代表六個月。")
            fare = right.number_input("票價（當年英鎊）", min_value=0.0, max_value=600.0, value=32.0, step=0.5,
                                      help="使用資料中的船票金額，不換算成今日幣值。")
            sibsp = left.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=8, value=0, step=1)
            parch = right.number_input("同行父母／子女人數", min_value=0, max_value=6, value=0, step=1)
            embarked = st.selectbox("登船港口", [0, 1, 2, -1], format_func=lambda value: {
                0: "南安普敦 Southampton（S）", 1: "瑟堡 Cherbourg（C）",
                2: "皇后鎮 Queenstown（Q）", -1: "未知",
            }[value])
            age_unknown = st.checkbox("年齡未知（使用訓練集年齡中位數）")
            submitted = st.form_submit_button("預測生存機率", type="primary", width="stretch")

    with result_column:
        st.subheader("預測結果")
        if submitted:
            passenger = pd.DataFrame([{
                "pclass": pclass, "sex": sex, "age": -1.0 if age_unknown else age,
                "sibsp": sibsp, "parch": parch, "fare": fare, "embarked": embarked,
            }], columns=FEATURES)
            probability = float(model.predict_proba(passenger)[0, list(model.classes_).index(1)])
            prediction = int(model.predict(passenger)[0])
            # 保留上一次已送出的結果；切換分頁不會遺失。
            st.session_state["prediction"] = (probability, prediction, passenger)
        if "prediction" in st.session_state:
            probability, prediction, passenger = st.session_state["prediction"]
            with st.container(border=True):
                st.caption("最近一次送出的乘客資料")
                st.metric("模型估計生存機率", f"{probability:.1%}")
                st.progress(probability)
                if prediction == 1:
                    st.success("分類結果：較可能生存")
                else:
                    st.warning("分類結果：較可能未生存")
                st.caption("採用模型機率最高的類別；生存機率超過 50% 時分類為生存，恰為 50% 時分類為未生存。")
                row = passenger.iloc[0]
                age_text = "年齡未知" if row["age"] == -1 else f"{row['age']:g} 歲"
                st.write(f"{int(row['pclass'])} 等艙 · {'女性' if row['sex'] == 1 else '男性'} · {age_text}")
                st.write(f"票價 £{row['fare']:.2f} · 同行親屬 {int(row['sibsp'] + row['parch'])} 人")
                st.caption("修改條件後，請再次按下預測按鈕更新結果。")
        else:
            with st.container(border=True):
                st.markdown("### 等待您的乘客資料")
                st.write("完成左側表單並按下「預測生存機率」，這裡會顯示估計機率與分類結果。")
                st.caption("可以調整船艙、年齡或同行人數，觀察模型預測如何改變。")
        st.info("這是歷史資料的機器學習教學示範。模型機率尚未校準，不代表歷史人物的實際命運，也不能解釋因果關係。")

with details_tab:
    st.subheader("從原始資料到預測")
    st.markdown("""
1. **清理並輸出 CSV**：透過 `seaborn.load_dataset("titanic")` 載入資料，保留七項乘客特徵及生存標籤，轉換類別並處理缺值。
2. **讀取 CSV 訓練**：依生存標籤分層抽樣，80% 訓練、20% 測試，固定亂數種子為 42。
3. **建立隨機森林**：僅用訓練集學習年齡中位數與類別獨熱編碼，再訓練 300 棵決策樹（最大深度 8、葉節點至少 2 筆）。
4. **輸入並預測**：網頁載入已儲存的完整 Pipeline，以相同轉換處理輸入資料，按下按鈕才執行預測。
    """)
    st.write("年齡缺值在 CSV 以 -1 表示，模型會補入訓練集年齡中位數；港口缺值以 -1 表示未知類別。不同乘客可能具有相同特徵，因此不任意刪除看似重複的列。")
    st.write("已排除直接揭露答案的 alive、重複的 class／embark_town、缺值過多的 deck，以及其他非必要衍生欄位。survived 僅用作標籤，不送入特徵。")
    with st.expander("CSV 欄位對照"):
        st.dataframe(pd.DataFrame({
            "欄位": FEATURES + ["survived"],
            "中文說明": ["船艙等級：1／2／3", "性別：男性 0、女性 1", "年齡（歲）；未知 -1",
                         "兄弟姊妹／配偶人數", "父母／子女人數", "票價（英鎊）",
                         "港口：S=0、C=1、Q=2、未知=-1", "標籤：未生存 0、生存 1"],
        }), hide_index=True, width="stretch")
    st.subheader("測試集評估")
    columns = st.columns(3)
    columns[0].metric("精確率 Precision", f"{metrics['precision']:.1%}")
    columns[1].metric("召回率 Recall", f"{metrics['recall']:.1%}")
    columns[2].metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
    st.caption("精確率：預測生存者中真正生存的比例。召回率：真正生存者中被正確找出的比例。ROC AUC：模型區分兩類的能力。")
    st.dataframe(pd.DataFrame(metrics["confusion_matrix"],
                              index=["實際未生存", "實際生存"],
                              columns=["預測未生存", "預測生存"]), width="stretch")
    st.caption("評估使用單次資料切分；不同切分可能得到不同分數，同行家庭成員也可能分布於兩個資料集。")
    st.download_button("下載清理後的 CSV", data=CSV_PATH.read_bytes(),
                       file_name="titanic_cleaned.csv", mime="text/csv")
    st.markdown("資料來源：[seaborn Titanic 範例資料](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)")

st.divider()
st.caption("TITANIC LAB ｜ Python · Streamlit · Random Forest ｜ 歷史資料探索與機器學習教學")
