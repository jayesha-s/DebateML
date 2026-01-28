import os
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "debate_model.joblib")
META_PATH = os.path.join(MODEL_DIR, "model_meta.joblib")


def _build_classifier(params=None):
    default_params = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "eval_metric": "logloss",
        "use_label_encoder": False,
    }
    if params:
        default_params.update(params)

    # try xgboost first, fall back to sklearn if not installed
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(**default_params)
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        sk_params = {
            k: v for k, v in default_params.items()
            if k in {"n_estimators", "max_depth", "learning_rate", "subsample", "random_state"}
        }
        return GradientBoostingClassifier(**sk_params)


def train(X_train, y_train, params=None):
    model = _build_classifier(params)
    model.fit(X_train, y_train)
    return model


def predict_proba(model, X):
    return model.predict_proba(X)[:, 1]


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = predict_proba(model, X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_prob),
        "report": classification_report(y_test, y_pred, output_dict=True),
    }


def get_feature_importance(model, feature_names, top_k=20):
    importances = model.feature_importances_
    paired = list(zip(feature_names, importances))
    paired.sort(key=lambda x: x[1], reverse=True)
    return paired[:top_k]


def save_model(model, feature_names):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump({"feature_names": feature_names}, META_PATH)


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"No trained model at {MODEL_PATH}. Run train.py first.")
    model = joblib.load(MODEL_PATH)
    meta = joblib.load(META_PATH)
    return model, meta["feature_names"]
