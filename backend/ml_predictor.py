"""Machine learning placement prediction module (leakage-free)."""

from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from backend.data_cleaner import count_skills


# Strictly pre-placement features; Company and Package_LPA are excluded to avoid data leakage.
PRE_PLACEMENT_FEATURES = ["CGPA", "Internship_Flag", "Skill_Count", "Department"]


@dataclass
class ModelEvaluation:
    """Evaluation metrics for a trained classification model."""

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list[list[int]]


class PlacementPredictor:
    """Trains and compares Logistic Regression and Decision Tree models for placement prediction."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.models: dict[str, Pipeline] = {}
        self.evaluations: dict[str, ModelEvaluation] = {}
        self.is_trained: bool = False
        self.train_size: int = 0
        self.test_size: int = 0

    @staticmethod
    def _prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        features = pd.DataFrame(
            {
                "CGPA": df["CGPA"].astype(float),
                "Internship_Flag": (df["Internship"] == "Yes").astype(int),
                "Skill_Count": df["Skill_Count"].astype(int),
                "Department": df["Department"].astype(str),
            }
        )
        target = (df["Placement_Status"] == "Placed").astype(int)
        return features, target

    def _build_preprocessor(self) -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), ["CGPA", "Internship_Flag", "Skill_Count"]),
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["Department"]),
            ]
        )

    def train(self, df: pd.DataFrame, test_ratio: float = 0.2) -> dict[str, ModelEvaluation]:
        """Split dataset and train Logistic Regression & Decision Tree pipelines."""
        if len(df) < 20 or df["Placement_Status"].nunique() < 2:
            raise ValueError("Need at least 20 records with both Placed and Unplaced classes to train ML models.")

        X, y = self._prepare_features(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_ratio,
            random_state=self.random_state,
            stratify=y,
        )
        self.train_size = len(X_train)
        self.test_size = len(X_test)

        candidates: dict[str, Any] = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=self.random_state),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=self.random_state),
        }

        self.models.clear()
        self.evaluations.clear()

        for name, estimator in candidates.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", self._build_preprocessor()),
                    ("classifier", estimator),
                ]
            )
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            self.models[name] = pipeline
            self.evaluations[name] = ModelEvaluation(
                model_name=name,
                accuracy=round(float(accuracy_score(y_test, y_pred)) * 100, 2),
                precision=round(float(precision_score(y_test, y_pred, zero_division=0)) * 100, 2),
                recall=round(float(recall_score(y_test, y_pred, zero_division=0)) * 100, 2),
                f1_score=round(float(f1_score(y_test, y_pred, zero_division=0)) * 100, 2),
                confusion_matrix=confusion_matrix(y_test, y_pred).tolist(),
            )

        self.is_trained = True
        return self.evaluations

    def comparison_table(self) -> pd.DataFrame:
        """Return model comparison metrics as a DataFrame."""
        if not self.is_trained:
            return pd.DataFrame()
        rows = [
            {
                "Model": ev.model_name,
                "Accuracy (%)": ev.accuracy,
                "Precision (%)": ev.precision,
                "Recall (%)": ev.recall,
                "F1 Score (%)": ev.f1_score,
            }
            for ev in self.evaluations.values()
        ]
        return pd.DataFrame(rows).sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)

    def predict_student(
        self,
        department: str,
        cgpa: float,
        internship: str,
        technical_skills: str | list[str],
        model_name: str = "Logistic Regression",
    ) -> dict[str, Any]:
        """Predict placement likelihood for a single student profile."""
        if not self.is_trained:
            raise RuntimeError("Models must be trained before making predictions.")
        if model_name not in self.models:
            raise ValueError(f"Unknown model '{model_name}'. Available: {list(self.models.keys())}")

        skills_text = ", ".join(technical_skills) if isinstance(technical_skills, list) else str(technical_skills)
        sample = pd.DataFrame(
            [
                {
                    "CGPA": float(np.clip(cgpa, 0.0, 10.0)),
                    "Internship_Flag": 1 if str(internship).strip().lower() == "yes" else 0,
                    "Skill_Count": count_skills(skills_text),
                    "Department": str(department).strip().upper(),
                }
            ]
        )

        pipeline = self.models[model_name]
        pred_label = int(pipeline.predict(sample)[0])
        probs = pipeline.predict_proba(sample)[0]
        placed_prob = round(float(probs[1]) * 100, 2)

        return {
            "model_used": model_name,
            "predicted_status": "Placed" if pred_label == 1 else "Unplaced",
            "placement_probability": placed_prob,
            "unplaced_probability": round(100.0 - placed_prob, 2),
        }
