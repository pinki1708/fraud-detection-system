# =========================
# Secure Fraud Detection API - app.py
# =========================
from flask import Flask, request, jsonify
import joblib
import json
from cryptography.fernet import Fernet
import bcrypt
import smtplib
from email.mime.text import MIMEText
import os
from datetime import datetime
from csv import DictWriter
from threading import Lock
import csv

app = Flask(__name__)

# ========= Load Artifacts (defensive) =========
MODEL_PATH = os.getenv("MODEL_PATH", "rf_smote_model.joblib")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.joblib")
FEATURES_PATH = os.getenv("FEATURES_PATH", "feature_names.json")

model = joblib.load(MODEL_PATH)

# scaler is optional: only load if present
scaler = None
if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)

with open(FEATURES_PATH) as f:
    FEATURE_NAMES = json.load(f)

def order_features(features):
    # Supports list (already ordered) or dict keyed by feature name
    if isinstance(features, dict):
        return [features[name] for name in FEATURE_NAMES]
    if isinstance(features, list):
        if len(features) != len(FEATURE_NAMES):
            raise ValueError("features list length mismatch.")
        return features
    raise ValueError("features must be list or dict.")

# ========= Encryption Key (robust) =========
KEY_PATH = os.getenv("FERNET_KEY_PATH", "secret.key")

def load_or_create_key():
    try:
        if os.path.exists(KEY_PATH):
            with open(KEY_PATH, "rb") as f:
                k = f.read().strip()
            try:
                Fernet(k)  # validate existing
                return k
            except Exception:
                app.logger.warning("Invalid Fernet key found. Regenerating a new key.")
        # create a new valid key
        k = Fernet.generate_key()
        # best-effort path creation
        os.makedirs(os.path.dirname(KEY_PATH) or ".", exist_ok=True)
        with open(KEY_PATH, "wb") as f:
            f.write(k)
        return k
    except Exception as e:
        app.logger.exception("Key handling failed: %s", e)
        return Fernet.generate_key()

key = load_or_create_key()
cipher = Fernet(key)

# ========= Admin Auth =========
ADMIN_HASH_ENV = os.getenv("ADMIN_PASSWORD_HASH")
if not ADMIN_HASH_ENV:
    raise RuntimeError("Set ADMIN_PASSWORD_HASH env var with bcrypt hash.")
ADMIN_PASSWORD_HASH = ADMIN_HASH_ENV.encode()

def check_admin(password: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), ADMIN_PASSWORD_HASH)
    except Exception:
        return False

# ========= Email Alert =========
SEND_ALERTS = os.getenv("SEND_ALERTS", "false").lower() == "true"
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))
SMTP_USER = os.getenv("SMTP_USER")
SMTP_PASS = os.getenv("SMTP_PASS")
ALERT_TO = os.getenv("ALERT_TO", "admin@example.com")

def try_send_email(to_email: str, message: str) -> bool:
    # explicit grouping avoids precedence pitfalls
    if (not SEND_ALERTS) or (not (SMTP_USER and SMTP_PASS)):
        return False
    try:
        msg = MIMEText(message)
        msg["Subject"] = "Fraud Alert"
        msg["From"] = SMTP_USER
        msg["To"] = to_email
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as server:
            server.login(SMTP_USER, SMTP_PASS)
            server.send_message(msg)
        return True
    except Exception as e:
        app.logger.exception("Email send failed: %s", e)
        return False

# ========= Logging =========
LOG_FILE = os.getenv("LOG_FILE", "transaction_log.csv")
log_lock = Lock()

def append_log(row: dict):
    header = ["timestamp", "encrypted_card", "features", "prediction", "probability", "alert_sent"]
    os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
    file_exists = os.path.exists(LOG_FILE)
    with log_lock, open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        w = DictWriter(f, fieldnames=header, quoting=csv.QUOTE_MINIMAL)
        if not file_exists or os.path.getsize(LOG_FILE) == 0:
            w.writeheader()
        w.writerow(row)

# ========= Routes =========
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    card_number = data.get("card_number", "")
    features = data.get("features")
    if features is None:
        return jsonify({"error": "features required"}), 400

    # Ensure correct order
    feats = order_features(features)  # list length should match FEATURE_NAMES

    # Copy and selectively scale only Time and Amount (as in training)
    X_row = feats[:]
    if scaler is not None:
        try:
            t_idx = FEATURE_NAMES.index("Time") if "Time" in FEATURE_NAMES else None
            a_idx = FEATURE_NAMES.index("Amount") if "Amount" in FEATURE_NAMES else None
            if t_idx is not None and a_idx is not None:
                ta = [[X_row[t_idx], X_row[a_idx]]]  # shape (1, 2)
                ta_scaled = scaler.transform(ta)[0]  # shape (2,)
                X_row[t_idx] = float(ta_scaled[0])
                X_row[a_idx] = float(ta_scaled[1])
            # else: columns not present, skip scaling
        except Exception as e:
            app.logger.exception("Scaling failed: %s", e)
            return jsonify({"error": "scaling failed"}), 500

    X = [X_row]

    # Probability with safe fallbacks
    try:
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(X)[0, 1])
        elif hasattr(model, "decision_function"):
            score = float(model.decision_function(X)[0])
            proba = 1.0 / (1.0 + (2.718281828459045 ** (-score)))  # simple sigmoid
        else:
            pred_label = int(model.predict(X)[0])
            proba = 0.5 if pred_label == 0 else 0.5
    except Exception as e:
        app.logger.exception("Prediction failed: %s", e)
        return jsonify({"error": "prediction failed"}), 500

    threshold = float(data.get("threshold", 0.5))
    pred = int(proba >= threshold)

    # Encrypt card if provided
    encrypted_card = ""
    try:
        if card_number:
            encrypted_card = cipher.encrypt(card_number.encode()).decode()
    except Exception as e:
        app.logger.exception("Encryption failed: %s", e)

    alert_sent = False
    if pred == 1:
        alert_sent = try_send_email(ALERT_TO, f"Suspicious transaction probability: {proba:.2f}")

    try:
        append_log({
            "timestamp": datetime.now().isoformat(),
            "encrypted_card": encrypted_card,
            "features": json.dumps(feats),
            "prediction": pred,
            "probability": proba,
            "alert_sent": alert_sent
        })
    except Exception as e:
        app.logger.exception("Log append failed: %s", e)

    return jsonify({
        "prediction": pred,
        "probability": proba,
        "alert_sent": alert_sent,
        "threshold": threshold
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/admin/login", methods=["POST"])
def admin_login():
    data = request.get_json(force=True)
    password = data.get("password", "")
    return jsonify({"ok": check_admin(password)})

if __name__ == "__main__":
    debug = os.getenv("DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")), debug=debug)
