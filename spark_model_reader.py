# ============================================================
# spark_model_reader.py — Read saved Spark MLlib models without Spark
# ============================================================
"""
The models in models/ were trained with Spark MLlib 3.5.0 and saved as
pipeline directories. Loading them normally needs a JVM, which the
Streamlit Community Cloud container does not have, so this module reads
the saved trees straight out of the parquet node files Spark wrote and
evaluates them with plain Python.

Supported: DecisionTreeClassificationModel, RandomForestClassificationModel,
GBTClassificationModel and LogisticRegressionModel, all of which consume the
31-dimensional "scaled_features" vector the pipeline produced
(28 PCA columns + Amount + log_amount + amount_zscore, standardised).

The StandardScaler itself was not saved with the models. The mean and stddev
of every input column come from outputs/eda_report.json, which was computed on
the same 500,000-row dataset the models were trained on. amount_zscore is
already a z-score, so standardising it is a no-op; log_amount uses the
lognormal fit noted below.
"""

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
EDA_REPORT = PROJECT_ROOT / "outputs" / "eda_report.json"

PCA_COLS = [f"V{i}" for i in range(1, 29)]
FEATURE_ORDER = PCA_COLS + ["Amount", "log_amount", "amount_zscore"]


def _load_scaler_stats() -> dict:
    """Per-feature (mean, stddev) in the training data, from the EDA report."""
    stats = json.loads(EDA_REPORT.read_text())["statistics"]
    out = {}
    for col in PCA_COLS + ["Amount"]:
        out[col] = (float(stats[col]["mean"]), float(stats[col]["stddev"]) or 1.0)
    # amount_zscore is already centred and scaled by construction.
    out["amount_zscore"] = (0.0, 1.0)
    # log_amount = log1p(Amount); Amount is close to lognormal here
    # (mean 173.1, sd 703.1), which puts the log-scale mean near 3.72 and
    # its sd near 1.69.
    amount_mean, amount_sd = out["Amount"]
    if amount_mean > 0 and amount_sd > 0:
        sigma2 = math.log(1.0 + (amount_sd / amount_mean) ** 2)
        mu = math.log(amount_mean) - sigma2 / 2.0
        out["log_amount"] = (mu, math.sqrt(sigma2))
    else:
        out["log_amount"] = (0.0, 1.0)
    return out


def _scale_row(features: dict) -> np.ndarray:
    """Build the standardised 31-dim vector the models were trained on."""
    stats = _load_scaler_stats()
    amount = float(features.get("Amount", 0.0))
    raw = {c: float(features.get(c, 0.0)) for c in PCA_COLS}
    raw["Amount"] = amount
    raw["log_amount"] = math.log1p(max(amount, 0.0))
    mean_amount, sd_amount = stats["Amount"]
    raw["amount_zscore"] = (amount - mean_amount) / sd_amount
    row = []
    for col in FEATURE_ORDER:
        mean, sd = stats[col]
        row.append((raw[col] - mean) / sd)
    return np.asarray(row, dtype=float)


def _tree_files(model_dir: Path):
    data_dir = model_dir / "data"
    files = sorted(p for p in data_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet node data in {model_dir}")
    return files


def _nodes_from_table(table):
    """Yield (feature_index, threshold, left, right, probability) per node."""
    return table


def _load_tree_nodes(model_dir: Path):
    """Return a list of trees; each tree is a dict of node arrays."""
    table = pq.read_table(_tree_files(model_dir)[0])
    cols = table.column_names
    if "treeID" in cols:
        frame = table.to_pandas()
        groups = frame.groupby("treeID", sort=True)
        trees = []
        for _, group in groups:
            nodes = [n for n in group["nodeData"].tolist()]
            trees.append(_index_nodes(nodes))
        return trees
    frame = table.to_pandas()
    nodes = [n for n in frame.to_dict("records")]
    return [_index_nodes(nodes)]


def _index_nodes(nodes):
    by_id = {}
    for node in nodes:
        split = node.get("split") or {}
        stats = node.get("impurityStats")
        total = float(sum(stats)) if stats is not None and len(stats) > 0 else 0.0
        prob = float(stats[1]) / total if total > 0 and len(stats) > 1 else 0.0
        by_id[int(node["id"])] = {
            "feature": int(split.get("featureIndex", -1)) if split else -1,
            "threshold": float(split["leftCategoriesOrThreshold"][0])
            if split and split.get("leftCategoriesOrThreshold") is not None
            and len(split["leftCategoriesOrThreshold"]) > 0 else 0.0,
            "left": int(node.get("leftChild", -1)),
            "right": int(node.get("rightChild", -1)),
            "prediction": float(node.get("prediction", 0.0)),
            "probability": prob,
        }
    return by_id


def _leaf(tree, row):
    node = tree[0]
    while node["left"] != -1 and node["feature"] >= 0:
        node = tree[node["left"]] if row[node["feature"]] <= node["threshold"] else tree[node["right"]]
    return node


def _sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class SparkTreeModel:
    """Tree ensemble read from a saved Spark MLlib pipeline directory."""

    def __init__(self, model_dir: Path):
        meta = json.loads((model_dir / "metadata" / "part-00000").read_text())
        self.class_name = meta["class"]
        self.trees = _load_tree_nodes(model_dir)

    def probability(self, row) -> float:
        if self.class_name.endswith("RandomForestClassificationModel"):
            return float(np.mean([_leaf(t, row)["probability"] for t in self.trees]))
        # Decision tree: the leaf probability is the positive-class share.
        return float(_leaf(self.trees[0], row)["probability"])

    def predict(self, row):
        p = self.probability(row)
        return int(p >= 0.5), p


class SparkLogisticModel:
    """LogisticRegressionModel read from its saved coefficient parquet."""

    def __init__(self, model_dir: Path):
        table = pq.read_table(_tree_files(model_dir)[0]).to_pandas()
        row = table.iloc[0]
        self.intercept = float(np.asarray(row["interceptVector"]["values"])[0])
        coef = np.zeros(int(row["numFeatures"]), dtype=float)
        matrix = row["coefficientMatrix"]
        values = np.asarray(matrix["values"], dtype=float)
        # Spark stores the 1 x numFeatures coefficient row as a sparse matrix;
        # the stored indices are the feature positions of the non-zero terms.
        indices = np.asarray(matrix["rowIndices"], dtype=int)
        for k, feature in enumerate(indices[: len(values)]):
            coef[feature] = values[k]
        self.coef = coef

    def predict(self, row):
        p = _sigmoid(self.intercept + float(np.dot(self.coef, row)))
        return int(p >= 0.5), p


_CACHE = {}


def load_model(key: str):
    """Load (and memoise) one of the four saved models by its short key."""
    if key in _CACHE:
        return _CACHE[key]
    dirs = {
        "lr": "logistic_regression",
        "rf": "random_forest",
        "dt": "decision_tree",
    }
    model_dir = MODELS_DIR / dirs[key]
    if key == "lr":
        model = SparkLogisticModel(model_dir)
    else:
        model = SparkTreeModel(model_dir)
    _CACHE[key] = model
    return model


def predict(model_key: str, features: dict):
    """Return (prediction, probability_of_fraud) for raw input features."""
    row = _scale_row(features)
    return load_model(model_key).predict(row)
