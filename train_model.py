import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ============================================================
# 1. FILE PATHS
# ============================================================

TRAIN_FILE = "data/KDDTrain+.txt"
TEST_FILE = "data/KDDTest+.txt"
MODEL_FILE = "data/ids_model.joblib"

print("=" * 60)
print("ML-BASED INTRUSION DETECTION SYSTEM")
print("=" * 60)

# ============================================================
# 2. KDD DATASET COLUMN NAMES
# ============================================================

columns = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]

# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

print("\n[1] Loading KDDTrain+ dataset...")

train_data = pd.read_csv(
    TRAIN_FILE,
    header=None,
    names=columns
)

print("Training rows:", len(train_data))
print("Training columns:", len(train_data.columns))

# ============================================================
# 4. LOAD TEST DATA
# ============================================================

print("\n[2] Loading KDDTest+ dataset...")

test_data = pd.read_csv(
    TEST_FILE,
    header=None,
    names=columns
)

print("Testing rows:", len(test_data))
print("Testing columns:", len(test_data.columns))

# ============================================================
# 5. REMOVE DIFFICULTY COLUMN
# ============================================================

train_data = train_data.drop(columns=["difficulty"])
test_data = test_data.drop(columns=["difficulty"])

# ============================================================
# 6. CONVERT LABEL INTO BINARY CLASS
# normal = 0
# attack = 1
# ============================================================

train_data["label"] = (
    train_data["label"]
    .astype(str)
    .str.strip()
    .str.lower()
    .apply(lambda x: 0 if x == "normal" else 1)
)

test_data["label"] = (
    test_data["label"]
    .astype(str)
    .str.strip()
    .str.lower()
    .apply(lambda x: 0 if x == "normal" else 1)
)

# ============================================================
# 7. SEPARATE FEATURES AND TARGET
# ============================================================

X_train = train_data.drop(columns=["label"])
y_train = train_data["label"]

X_test = test_data.drop(columns=["label"])
y_test = test_data["label"]

# ============================================================
# 8. FIND CATEGORICAL AND NUMERICAL FEATURES
# ============================================================

categorical_features = [
    "protocol_type",
    "service",
    "flag"
]

numerical_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

print("\nCategorical features:", categorical_features)
print("Numerical features:", len(numerical_features))

# ============================================================
# 9. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# ============================================================
# 10. IMPROVED RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# ============================================================
# 11. CREATE PIPELINE
# ============================================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ]
)

# ============================================================
# 12. TRAIN MODEL
# ============================================================

print("\n[3] Training improved ML model...")
print("Please wait...")

pipeline.fit(X_train, y_train)

print("Training completed successfully!")

# ============================================================
# 13. GET PROBABILITY SCORES
# ============================================================

print("\n[4] Testing model...")

probabilities = pipeline.predict_proba(X_test)[:, 1]

# ============================================================
# 14. THRESHOLD TUNING
# ============================================================
# Lower threshold = detects more attacks
# 0.50 = normal default
# 0.40 = more sensitive IDS

THRESHOLD = 0.40

y_pred = (probabilities >= THRESHOLD).astype(int)

# ============================================================
# 15. CALCULATE PERFORMANCE
# ============================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

# ============================================================
# 16. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("IMPROVED MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall : {recall * 100:.2f}%")
print(f"F1-Score : {f1 * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)

# ============================================================
# 17. SAVE MODEL
# ============================================================

print("\n[5] Saving improved trained model...")

joblib.dump(
    {
        "pipeline": pipeline,
        "threshold": THRESHOLD
    },
    MODEL_FILE
)

print("Model saved successfully!")
print("Saved at:", MODEL_FILE)

print("\n" + "=" * 60)
print("ML-Based IDS training and testing completed!")
print("=" * 60)