"""執行 python -m unittest -v，驗證資料清理、補值隔離與網頁預測。"""

import unittest

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from prepare_data import BASE_DIR, CSV_PATH, FEATURES, clean_data
from train_model import MODEL_PATH, build_pipeline, csv_digest


class DataTests(unittest.TestCase):
    def test_cleaning_preserves_passengers_and_excludes_answer(self):
        raw = pd.DataFrame({
            "pclass": [3, 3, 1], "sex": ["male", "male", "female"],
            "age": [None, None, 25], "sibsp": [0, 0, 1], "parch": [0, 0, 0],
            "fare": [7.25, 7.25, 80], "embarked": [None, None, "C"],
            "survived": [0, 0, 1], "alive": ["no", "no", "yes"],
        })
        cleaned = clean_data(raw)
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(list(cleaned.columns), FEATURES + ["survived"])
        self.assertFalse(cleaned.isna().any().any())
        self.assertEqual(cleaned.loc[0, "age"], -1)
        self.assertEqual(cleaned.loc[0, "embarked"], -1)
        self.assertEqual(cleaned.loc[2, "sex"], 1)
        self.assertEqual(cleaned.loc[2, "embarked"], 1)

    def test_age_imputation_uses_training_rows_only(self):
        training = pd.DataFrame({
            "pclass": [1, 2, 3], "sex": [0, 1, 0], "age": [10, 20, -1],
            "sibsp": [0, 0, 0], "parch": [0, 0, 0], "fare": [10, 20, 30],
            "embarked": [0, 1, 2],
        })
        pipeline = build_pipeline()
        pipeline.fit(training, [0, 1, 0])
        imputer = pipeline.named_steps["preprocess"].named_transformers_["age"]
        self.assertEqual(imputer.statistics_[0], 15)
        test = training.iloc[[0]].copy()
        test["age"] = 90
        pipeline.predict_proba(test)
        self.assertEqual(imputer.statistics_[0], 15)
        test["age"] = -1
        transformed = pipeline.named_steps["preprocess"].transform(test)
        self.assertEqual(transformed[0, 0], 15)


class ArtifactTests(unittest.TestCase):
    def test_saved_model_matches_exported_csv(self):
        artifact = joblib.load(MODEL_PATH)
        data = pd.read_csv(CSV_PATH)
        self.assertEqual(len(data), 891)
        self.assertEqual(artifact["metrics"]["csv_sha256"], csv_digest())
        self.assertEqual(artifact["metrics"]["train_rows"] + artifact["metrics"]["test_rows"], len(data))
        self.assertNotIn("survived", artifact["features"])
        probabilities = artifact["model"].predict_proba(data[FEATURES])
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        self.assertTrue(abs(probabilities.sum(axis=1) - 1).max() < 1e-10)


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=30).run()

    def test_initial_page_waits_for_submission(self):
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(len(self.app.error), 0)
        self.assertNotIn("prediction", self.app.session_state)

    def test_submit_and_change_passenger(self):
        self.app.button[0].click().run()
        self.assertEqual(len(self.app.exception), 0)
        first_probability = self.app.session_state["prediction"][0]
        self.app.selectbox[0].select(1)
        self.app.selectbox[1].select(1)
        self.app.number_input[0].set_value(25.0)
        self.app.button[0].click().run()
        self.assertEqual(len(self.app.exception), 0)
        probability, prediction, passenger = self.app.session_state["prediction"]
        self.assertTrue(0 <= probability <= 1)
        self.assertIn(prediction, [0, 1])
        self.assertEqual(passenger.iloc[0]["pclass"], 1)
        self.assertEqual(passenger.iloc[0]["sex"], 1)
        self.assertNotEqual(first_probability, probability)

    def test_unknown_age_port_and_boundary_inputs(self):
        self.app.checkbox[0].check()
        self.app.selectbox[2].select(-1)
        self.app.number_input[0].set_value(0.0)
        self.app.number_input[1].set_value(600.0)
        self.app.number_input[2].set_value(8)
        self.app.number_input[3].set_value(6)
        self.app.button[0].click().run()
        self.assertEqual(len(self.app.exception), 0)
        probability, _, passenger = self.app.session_state["prediction"]
        self.assertTrue(0 <= probability <= 1)
        self.assertEqual(passenger.iloc[0]["age"], -1)
        self.assertEqual(passenger.iloc[0]["embarked"], -1)


if __name__ == "__main__":
    unittest.main()
