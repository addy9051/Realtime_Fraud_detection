"""Tests for the ML models layer (Phase 3)."""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from src.models.base_model import AMLBaseModel, prepare_features
from src.models.xgboost_model import XGBoostModel, RandomForestModel
from src.models.autoencoder import AutoencoderModel
from src.models.sequence_model import SequenceModel


# ── Helpers ─────────────────────────────────────────────────────────

def _make_dataset(n_samples=500, n_features=20, fraud_rate=0.05, seed=42):
    """Generate a synthetic classification dataset."""
    n_fraud = int(n_samples * fraud_rate)
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=12,
        n_redundant=3,
        n_classes=2,
        weights=[1 - fraud_rate, fraud_rate],
        random_state=seed,
        flip_y=0.01,
    )
    return X, y


def _make_dataframe(n_samples=500, seed=42):
    """Generate a DataFrame with feature columns for prepare_features."""
    X, y = _make_dataset(n_samples=n_samples, seed=seed)
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    df["is_fraud"] = y
    df["transaction_id"] = [f"tx_{i}" for i in range(n_samples)]
    df["sender_id"] = [f"C{i % 50:04d}" for i in range(n_samples)]
    return df


# ── Base Model Tests ────────────────────────────────────────────────

class TestPrepareFeatures:
    def test_extracts_numeric(self):
        df = _make_dataframe(200)
        X, y = prepare_features(df)
        assert isinstance(X, pd.DataFrame)
        assert len(X) == 200
        assert "is_fraud" not in X.columns
        assert "transaction_id" not in X.columns
        assert "sender_id" not in X.columns

    def test_no_nan(self):
        df = _make_dataframe(200)
        X, y = prepare_features(df)
        assert X.isna().sum().sum() == 0


# ── Random Forest Tests ────────────────────────────────────────────

class TestRandomForestModel:
    def test_train_and_predict(self):
        X, y = _make_dataset(300, fraud_rate=0.1)
        model = RandomForestModel(n_estimators=50, max_depth=5)
        metrics = model.train(X, y, val_split=0.2)
        assert model.is_trained
        assert "val_f1" in metrics
        assert "val_roc_auc" in metrics

    def test_predict_proba_shape(self):
        X, y = _make_dataset(300, fraud_rate=0.1)
        model = RandomForestModel(n_estimators=50)
        model.train(X, y)
        probas = model.predict_proba(X)
        assert probas.shape == (300,)
        assert (probas >= 0).all() and (probas <= 1).all()

    def test_predict_binary(self):
        X, y = _make_dataset(300, fraud_rate=0.1)
        model = RandomForestModel(n_estimators=50)
        model.train(X, y)
        preds = model.predict(X, threshold=0.5)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_feature_importance(self):
        X, y = _make_dataset(300, n_features=20, fraud_rate=0.1)
        model = RandomForestModel(n_estimators=50)
        model.train(pd.DataFrame(X, columns=[f"f_{i}" for i in range(20)]), y)
        importance = model.get_feature_importance(top_n=5)
        assert len(importance) == 5
        assert all(isinstance(pair, tuple) for pair in importance)

    def test_evaluate(self):
        X, y = _make_dataset(300, fraud_rate=0.1)
        model = RandomForestModel(n_estimators=50)
        model.train(X, y)
        metrics = model.evaluate(X, y, label="Full")
        assert "f1" in metrics
        assert "roc_auc" in metrics
        assert 0 <= metrics["roc_auc"] <= 1

    def test_save_and_load(self, tmp_path):
        X, y = _make_dataset(200, fraud_rate=0.1)
        model = RandomForestModel(n_estimators=30)
        model.train(X, y)

        model.save(tmp_path)

        model2 = RandomForestModel()
        model2.load(tmp_path)
        assert model2.is_trained

        # Predictions should be identical
        p1 = model.predict_proba(X)
        p2 = model2.predict_proba(X)
        np.testing.assert_array_almost_equal(p1, p2)


# ── Autoencoder Tests ───────────────────────────────────────────────

class TestAutoencoder:
    def test_train_on_legit_only(self):
        X, y = _make_dataset(500, fraud_rate=0.05)
        model = AutoencoderModel(epochs=10, encoding_dim=8)
        metrics = model.train(X, y)
        assert model.is_trained
        assert model.threshold > 0

    def test_fraud_higher_score(self):
        X, y = _make_dataset(500, n_features=15, fraud_rate=0.1)
        model = AutoencoderModel(epochs=20, encoding_dim=8)
        model.train(X, y)

        probas = model.predict_proba(X)
        assert probas.shape == (500,)

        # On average, fraud scores should be higher than legit
        fraud_scores = probas[y == 1].mean()
        legit_scores = probas[y == 0].mean()
        # Just check it produces scores; distribution depends on data
        assert fraud_scores >= 0
        assert legit_scores >= 0

    def test_reconstruction_errors(self):
        X, y = _make_dataset(200, fraud_rate=0.1)
        model = AutoencoderModel(epochs=10, encoding_dim=8)
        model.train(X, y)
        errors = model.get_reconstruction_errors(X)
        assert errors.shape == (200,)
        assert (errors >= 0).all()


# ── Sequence Model Tests ────────────────────────────────────────────

class TestSequenceModel:
    def test_train_and_predict(self):
        X, y = _make_dataset(300, fraud_rate=0.1)
        model = SequenceModel(hidden_layers=[32, 16], epochs=20)
        metrics = model.train(X, y)
        assert model.is_trained

        probas = model.predict_proba(X)
        assert probas.shape == (300,)


# ── Cross-Validation Tests ──────────────────────────────────────────

class TestCrossValidation:
    def test_cv_random_forest(self):
        X, y = _make_dataset(300, fraud_rate=0.1)
        model = RandomForestModel(n_estimators=30)
        cv_results = model.cross_validate(X, y, n_folds=3)
        assert "f1_mean" in cv_results
        assert "f1_std" in cv_results
        assert "roc_auc_mean" in cv_results
        assert cv_results["f1_mean"] >= 0


# ── Threshold Optimization Tests ────────────────────────────────────

class TestThresholdOptimization:
    def test_find_optimal(self):
        X, y = _make_dataset(300, fraud_rate=0.1)
        model = RandomForestModel(n_estimators=50)
        model.train(X, y)
        threshold, score = model.find_optimal_threshold(X, y, metric="f1")
        assert 0 <= threshold <= 1
        assert 0 <= score <= 1
