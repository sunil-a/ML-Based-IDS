import joblib
import pandas as pd

# ============================================================
# 1. MODEL FILE
# ============================================================

MODEL_FILE = "data/ids_model.joblib"

print("=" * 60)
print("ML-BASED INTRUSION DETECTION SYSTEM")
print("LIVE PREDICTION")
print("=" * 60)

# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

print("\nLoading trained model...")

saved_model = joblib.load(MODEL_FILE)

pipeline = saved_model["pipeline"]
threshold = saved_model["threshold"]

print("Model loaded successfully!")
print("Detection threshold:", threshold)

# ============================================================
# 3. KDD FEATURE NAMES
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
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]

# ============================================================
# 4. GET INPUT FROM USER
# ============================================================

print("\nEnter network connection details.")
print("For this demonstration, you can use values from KDDTest+.")
print()

# Default example connection
sample = {
    "duration": 0,
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF",
    "src_bytes": 181,
    "dst_bytes": 5450,
    "land": 0,
    "wrong_fragment": 0,
    "urgent": 0,
    "hot": 0,
    "num_failed_logins": 0,
    "logged_in": 1,
    "num_compromised": 0,
    "root_shell": 0,
    "su_attempted": 0,
    "num_root": 0,
    "num_file_creations": 0,
    "num_shells": 0,
    "num_access_files": 0,
    "num_outbound_cmds": 0,
    "is_host_login": 0,
    "is_guest_login": 0,
    "count": 1,
    "srv_count": 1,
    "serror_rate": 0.0,
    "srv_serror_rate": 0.0,
    "rerror_rate": 0.0,
    "srv_rerror_rate": 0.0,
    "same_srv_rate": 1.0,
    "diff_srv_rate": 0.0,
    "srv_diff_host_rate": 0.0,
    "dst_host_count": 1,
    "dst_host_srv_count": 1,
    "dst_host_same_srv_rate": 1.0,
    "dst_host_diff_srv_rate": 0.0,
    "dst_host_same_src_port_rate": 1.0,
    "dst_host_srv_diff_host_rate": 0.0,
    "dst_host_serror_rate": 0.0,
    "dst_host_srv_serror_rate": 0.0,
    "dst_host_rerror_rate": 0.0,
    "dst_host_srv_rerror_rate": 0.0
}

# ============================================================
# 5. CREATE DATAFRAME
# ============================================================

input_data = pd.DataFrame([sample], columns=columns)

# ============================================================
# 6. PREDICT
# ============================================================

probability = pipeline.predict_proba(input_data)[0][1]

prediction = 1 if probability >= threshold else 0

# ============================================================
# 7. DISPLAY RESULT
# ============================================================

print("\n" + "=" * 60)
print("INTRUSION DETECTION RESULT")
print("=" * 60)

print(f"Attack probability : {probability * 100:.2f}%")

if prediction == 1:
    print("Prediction : ATTACK")
    print("⚠ WARNING: Suspicious network activity detected!")
else:
    print("Prediction : NORMAL")
    print("✓ Network connection appears normal.")

print("=" * 60)
print("Prediction completed successfully!")
print("=" * 60)