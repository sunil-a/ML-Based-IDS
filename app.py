import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="ML-Based Intrusion Detection System",
    page_icon="🛡️",
    layout="wide"
)

# ============================================================
# TITLE
# ============================================================

st.title("🛡️ ML-Based Intrusion Detection System")

st.markdown(
    "### Machine Learning Based Network Traffic Classification"
)

st.markdown("---")

# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "data",
    "ids_model.joblib"
)

TEST_PATH = os.path.join(
    BASE_DIR,
    "data",
    "KDDTest+.txt"
)

# ============================================================
# NSL-KDD FEATURES
# ============================================================

FEATURE_NAMES = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate"
]

ALL_COLUMNS = FEATURE_NAMES + [
    "label",
    "difficulty"
]

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None, None

    model_data = joblib.load(MODEL_PATH)

    # Your saved model contains pipeline + threshold
    if isinstance(model_data, dict):

        pipeline = model_data.get("pipeline")

        threshold = model_data.get(
            "threshold",
            0.5
        )

        return pipeline, threshold

    # If model was saved directly
    return model_data, 0.5


# ============================================================
# LOAD TEST DATA
# ============================================================

@st.cache_data
def load_test_data():

    if not os.path.exists(TEST_PATH):
        return None

    data = pd.read_csv(
        TEST_PATH,
        header=None,
        names=ALL_COLUMNS
    )

    # Normal = 0
    # Anything else = Attack = 1

    data["target"] = (
        data["label"]
        .astype(str)
        .str.lower()
        .apply(
            lambda x: 0 if x == "normal" else 1
        )
    )

    return data


# ============================================================
# CALCULATE PERFORMANCE
# ============================================================

@st.cache_data
def get_metrics():

    pipeline, threshold = load_model()

    if pipeline is None:
        return None

    data = load_test_data()

    if data is None:
        return None

    X_test = data[FEATURE_NAMES]

    y_test = data["target"]

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cm": cm
    }


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🛡️ IDS Dashboard")

algorithm = st.sidebar.selectbox(
    "Select Machine Learning Algorithm",
    [
        "Random Forest",
        "SVM",
        "Logistic Regression"
    ]
)

st.sidebar.markdown("---")

st.sidebar.write("**Dataset:** NSL-KDD")

st.sidebar.write("**Classification:**")

st.sidebar.write("Normal / Attack")

st.sidebar.markdown("---")

st.sidebar.info(
    "The currently trained model is Random Forest."
)

# ============================================================
# MODEL STATUS
# ============================================================

pipeline, threshold = load_model()

if pipeline is None:

    st.error(
        "❌ ids_model.joblib was not found!"
    )

    st.write(
        "Make sure ids_model.joblib is inside:"
    )

    st.code(
        "ML-Based-IDS/data/ids_model.joblib"
    )

    st.stop()

# ============================================================
# ALGORITHM STATUS
# ============================================================

if algorithm == "Random Forest":

    st.success(
        "✅ Random Forest model is ready."
    )

else:

    st.warning(
        f"⚠️ {algorithm} is displayed in the menu, "
        "but your currently saved model is Random Forest."
    )

# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.header("📊 Model Performance")

metrics = get_metrics()

if metrics is not None:

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{metrics['precision'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{metrics['recall'] * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{metrics['f1'] * 100:.2f}%"
    )

else:

    st.warning(
        "Performance data could not be loaded."
    )

# ============================================================
# TRAFFIC INPUT
# ============================================================

st.markdown("---")

st.header("🌐 Network Traffic Input")

sample_type = st.selectbox(
    "Choose Traffic Example",
    [
        "Custom Traffic",
        "Normal Traffic Example",
        "Suspicious Traffic Example"
    ]
)

# ============================================================
# DEFAULT VALUES
# ============================================================

if sample_type == "Normal Traffic Example":

    values = {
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
        "count": 8,
        "srv_count": 8,
        "serror_rate": 0.0,
        "srv_serror_rate": 0.0,
        "rerror_rate": 0.0,
        "srv_rerror_rate": 0.0,
        "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0,
        "srv_diff_host_rate": 0.0,
        "dst_host_count": 9,
        "dst_host_srv_count": 9,
        "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0,
        "dst_host_same_src_port_rate": 0.11,
        "dst_host_srv_diff_host_rate": 0.0,
        "dst_host_serror_rate": 0.0,
        "dst_host_srv_serror_rate": 0.0,
        "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0
    }

elif sample_type == "Suspicious Traffic Example":

    values = {
        "duration": 0,
        "protocol_type": "tcp",
        "service": "private",
        "flag": "S0",
        "src_bytes": 0,
        "dst_bytes": 0,
        "land": 0,
        "wrong_fragment": 0,
        "urgent": 0,
        "hot": 0,
        "num_failed_logins": 0,
        "logged_in": 0,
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
        "count": 100,
        "srv_count": 100,
        "serror_rate": 1.0,
        "srv_serror_rate": 1.0,
        "rerror_rate": 0.0,
        "srv_rerror_rate": 0.0,
        "same_srv_rate": 1.0,
        "diff_srv_rate": 0.0,
        "srv_diff_host_rate": 0.0,
        "dst_host_count": 255,
        "dst_host_srv_count": 255,
        "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0,
        "dst_host_same_src_port_rate": 0.0,
        "dst_host_srv_diff_host_rate": 0.0,
        "dst_host_serror_rate": 1.0,
        "dst_host_srv_serror_rate": 1.0,
        "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0
    }

else:

    values = {
        feature: 0
        for feature in FEATURE_NAMES
    }

    values["protocol_type"] = "tcp"
    values["service"] = "http"
    values["flag"] = "SF"

# ============================================================
# INPUT FORM
# ============================================================

with st.form("network_form"):

    st.subheader("Basic Connection")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        duration = st.number_input(
            "Duration",
            min_value=0,
            value=int(values["duration"])
        )

    with col2:

        protocol_type = st.selectbox(
            "Protocol",
            ["tcp", "udp", "icmp"],
            index=["tcp", "udp", "icmp"].index(
                values["protocol_type"]
            )
        )

    with col3:

        services = [
            "http",
            "private",
            "ftp",
            "ftp_data",
            "smtp",
            "domain",
            "eco_i",
            "other"
        ]

        service_value = values["service"]

        if service_value not in services:
            service_value = "http"

        service = st.selectbox(
            "Service",
            services,
            index=services.index(
                service_value
            )
        )

    with col4:

        flags = [
            "SF",
            "S0",
            "REJ",
            "RSTR",
            "RSTO",
            "SH",
            "S1",
            "S2",
            "S3",
            "OTH"
        ]

        flag_value = values["flag"]

        if flag_value not in flags:
            flag_value = "SF"

        flag = st.selectbox(
            "Flag",
            flags,
            index=flags.index(
                flag_value
            )
        )

    st.subheader("Traffic Information")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        src_bytes = st.number_input(
            "Source Bytes",
            min_value=0,
            value=int(values["src_bytes"])
        )

    with col2:

        dst_bytes = st.number_input(
            "Destination Bytes",
            min_value=0,
            value=int(values["dst_bytes"])
        )

    with col3:

        count = st.number_input(
            "Connection Count",
            min_value=0,
            value=int(values["count"])
        )

    with col4:

        srv_count = st.number_input(
            "Service Count",
            min_value=0,
            value=int(values["srv_count"])
        )

    st.subheader("Security Information")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        logged_in = st.selectbox(
            "Logged In",
            [0, 1],
            index=int(values["logged_in"])
        )

    with col2:

        failed_logins = st.number_input(
            "Failed Logins",
            min_value=0,
            value=int(values["num_failed_logins"])
        )

    with col3:

        compromised = st.number_input(
            "Compromised",
            min_value=0,
            value=int(values["num_compromised"])
        )

    with col4:

        hot = st.number_input(
            "Hot",
            min_value=0,
            value=int(values["hot"])
        )

    st.subheader("Error Rates")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        serror_rate = st.slider(
            "SYN Error Rate",
            0.0,
            1.0,
            float(values["serror_rate"])
        )

    with col2:

        srv_serror_rate = st.slider(
            "Service SYN Error Rate",
            0.0,
            1.0,
            float(values["srv_serror_rate"])
        )

    with col3:

        rerror_rate = st.slider(
            "REJ Error Rate",
            0.0,
            1.0,
            float(values["rerror_rate"])
        )

    with col4:

        srv_rerror_rate = st.slider(
            "Service REJ Error Rate",
            0.0,
            1.0,
            float(values["srv_rerror_rate"])
        )

    st.subheader("Network Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        same_srv_rate = st.slider(
            "Same Service Rate",
            0.0,
            1.0,
            float(values["same_srv_rate"])
        )

    with col2:

        diff_srv_rate = st.slider(
            "Different Service Rate",
            0.0,
            1.0,
            float(values["diff_srv_rate"])
        )

    with col3:

        dst_host_count = st.number_input(
            "Destination Host Count",
            min_value=0,
            value=int(values["dst_host_count"])
        )

    with col4:

        dst_host_srv_count = st.number_input(
            "Destination Host Service Count",
            min_value=0,
            value=int(values["dst_host_srv_count"])
        )

    st.subheader("Host Statistics")

    col1, col2, col3 = st.columns(3)

    with col1:

        dst_host_same_srv_rate = st.slider(
            "Host Same Service Rate",
            0.0,
            1.0,
            float(values["dst_host_same_srv_rate"])
        )

    with col2:

        dst_host_diff_srv_rate = st.slider(
            "Host Different Service Rate",
            0.0,
            1.0,
            float(values["dst_host_diff_srv_rate"])
        )

    with col3:

        land = st.selectbox(
            "Land",
            [0, 1],
            index=int(values["land"])
        )

    st.markdown("---")

    check = st.form_submit_button(
        "🔍 CHECK NETWORK TRAFFIC"
    )

# ============================================================
# PREDICTION
# ============================================================

if check:

    if algorithm != "Random Forest":

        st.warning(
            "Please select Random Forest. "
            "Your currently trained model is Random Forest."
        )

    else:

        # Start with all default features
        input_values = values.copy()

        # Update values entered by user
        input_values["duration"] = duration
        input_values["protocol_type"] = protocol_type
        input_values["service"] = service
        input_values["flag"] = flag

        input_values["src_bytes"] = src_bytes
        input_values["dst_bytes"] = dst_bytes

        input_values["land"] = land
        input_values["hot"] = hot

        input_values["logged_in"] = logged_in

        input_values[
            "num_failed_logins"
        ] = failed_logins

        input_values[
            "num_compromised"
        ] = compromised

        input_values["count"] = count
        input_values["srv_count"] = srv_count

        input_values[
            "serror_rate"
        ] = serror_rate

        input_values[
            "srv_serror_rate"
        ] = srv_serror_rate

        input_values[
            "rerror_rate"
        ] = rerror_rate

        input_values[
            "srv_rerror_rate"
        ] = srv_rerror_rate

        input_values[
            "same_srv_rate"
        ] = same_srv_rate

        input_values[
            "diff_srv_rate"
        ] = diff_srv_rate

        input_values[
            "dst_host_count"
        ] = dst_host_count

        input_values[
            "dst_host_srv_count"
        ] = dst_host_srv_count

        input_values[
            "dst_host_same_srv_rate"
        ] = dst_host_same_srv_rate

        input_values[
            "dst_host_diff_srv_rate"
        ] = dst_host_diff_srv_rate

        # Create dataframe
        input_data = pd.DataFrame(
            [
                [
                    input_values[feature]
                    for feature in FEATURE_NAMES
                ]
            ],
            columns=FEATURE_NAMES
        )

        try:

            # Probability
            attack_probability = pipeline.predict_proba(
                input_data
            )[0][1]

            # Apply saved threshold
            prediction = (
                attack_probability >= threshold
            )

            attack_percent = (
                attack_probability * 100
            )

            normal_percent = (
                100 - attack_percent
            )

            st.markdown("---")

            st.header("🚨 Detection Result")

            # =================================================
            # ATTACK
            # =================================================

            if prediction:

                st.error(
                    "🚨 ATTACK DETECTED"
                )

                st.metric(
                    "Attack Probability",
                    f"{attack_percent:.2f}%"
                )

                st.warning(
                    "The machine learning model "
                    "considers this traffic suspicious."
                )

            # =================================================
            # NORMAL
            # =================================================

            else:

                st.success(
                    "✅ NORMAL TRAFFIC"
                )

                st.metric(
                    "Attack Probability",
                    f"{attack_percent:.2f}%"
                )

                st.success(
                    "The network connection appears normal."
                )

            # =================================================
            # PROBABILITY
            # =================================================

            st.subheader(
                "📈 Prediction Probability"
            )

            probability_data = pd.DataFrame(
                {
                    "Class": [
                        "Normal",
                        "Attack"
                    ],
                    "Probability": [
                        normal_percent,
                        attack_percent
                    ]
                }
            )

            st.bar_chart(
                probability_data.set_index(
                    "Class"
                )
            )

            # =================================================
            # PROBABILITY TABLE
            # =================================================

            col1, col2 = st.columns(2)

            col1.metric(
                "Normal",
                f"{normal_percent:.2f}%"
            )

            col2.metric(
                "Attack",
                f"{attack_percent:.2f}%"
            )

            # =================================================
            # SHOW INPUT
            # =================================================

            with st.expander(
                "🔎 View Network Features"
            ):

                st.dataframe(
                    input_data,
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                "❌ Prediction error occurred."
            )

            st.exception(error)

# ============================================================
# PERFORMANCE GRAPH
# ============================================================

if metrics is not None:

    st.markdown("---")

    st.header(
        "📊 Performance Graph"
    )

    performance = pd.DataFrame(
        {
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],
            "Score": [
                metrics["accuracy"] * 100,
                metrics["precision"] * 100,
                metrics["recall"] * 100,
                metrics["f1"] * 100
            ]
        }
    )

    st.bar_chart(
        performance.set_index(
            "Metric"
        )
    )

# ============================================================
# CONFUSION MATRIX
# ============================================================

if metrics is not None:

    st.header(
        "🧩 Confusion Matrix"
    )

    cm = metrics["cm"]

    cm_table = pd.DataFrame(
        cm,
        index=[
            "Actual Normal",
            "Actual Attack"
        ],
        columns=[
            "Predicted Normal",
            "Predicted Attack"
        ]
    )

    st.dataframe(
        cm_table,
        use_container_width=True
    )

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "ML-Based Intrusion Detection System | NSL-KDD Dataset"
)

# python -m streamlit run app.py this cmd use for run the app.py file in stramlit