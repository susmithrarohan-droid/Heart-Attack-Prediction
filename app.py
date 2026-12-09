
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, make_response, abort
from werkzeug.security import generate_password_hash, check_password_hash
from pathlib import Path
from datetime import datetime
import os
import hmac
import json
import pickle
import numpy as np
import pandas as pd
import traceback

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "Rohan")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD")

# All five model files are in the same folder as app.py
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "app_data.json"

FEATURES = [
    "Age",
    "Gender",
    "Diabetes",
    "Smoking",
    "Alcohol_Consumption",
    "Physical_Activity",
    "Cholesterol_Level",
    "LDL_Level",
    "HDL_Level",
    "Diastolic_BP",
    "Family_History",
    "Heart_Attack_History"
]

MODEL_FILES = {
    "Decision Tree": "d_model.pkl",
    "SVM": "s_model.pkl",
    "Logistic Regression": "l_model.pkl",
    "KNN": "k_model.pkl",
    "Random Forest": "r_model.pkl"
}

models = {}
model_load_errors = {}


# LOAD ALL FIVE MODELS
def load_models():

    models.clear()
    model_load_errors.clear()

    for model_name, filename in MODEL_FILES.items():

        model_path = BASE_DIR / filename

        if not model_path.is_file():
            model_load_errors[model_name] = (
                f"File not found: {model_path}"
            )
            print("[MISSING]", model_path)
            continue

        try:
            with open(model_path, "rb") as file:
                model = pickle.load(file)

            expected_count = getattr(
                model, "n_features_in_", None
            )

            if expected_count is not None:
                if expected_count != len(FEATURES):
                    raise ValueError(
                        f"Expected {expected_count} features, "
                        f"but Flask supplies {len(FEATURES)}."
                    )

            expected_names = getattr(
                model, "feature_names_in_", None
            )

            if expected_names is not None:
                if list(expected_names) != FEATURES:
                    raise ValueError(
                        "Feature names or order do not match."
                    )

            models[model_name] = model

            print("[LOADED]", model_name)

        except Exception as error:

            model_load_errors[model_name] = repr(error)

            print("[LOAD ERROR]", model_name, error)
            traceback.print_exc()


load_models()


def format_prediction_label(value):
    """Map numeric class predictions (0/1) to human-readable risk labels."""
    try:
        numeric_value = int(float(value))
        if numeric_value == 1:
            return "Heart Attack Possibility"
        if numeric_value == 0:
            return "No Heart Attack Possibility"
    except (ValueError, TypeError):
        pass

    text = str(value).strip().lower()
    if text in ("1", "positive", "heart attack possibility"):
        return "Heart Attack Possibility"
    if text in ("0", "negative", "no heart attack possibility"):
        return "No Heart Attack Possibility"

    return str(value)


def load_app_data():
    """Load persisted prediction logs, registered users, and login activity."""
    if not DATA_FILE.is_file():
        return {"predictions": [], "messages": [], "users": [], "login_logs": []}
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"predictions": [], "messages": [], "users": [], "login_logs": []}
        data.setdefault("predictions", [])
        data.setdefault("messages", [])
        data.setdefault("users", [])
        data.setdefault("login_logs", [])
        return data
    except Exception:
        return {"predictions": [], "messages": [], "users": [], "login_logs": []}


def save_app_data(data):
    """Persist prediction logs and user accounts to disk."""
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_user_predictions(app_data, username):
    """Return only active (non-cleared) predictions submitted by the specified user."""
    if not username:
        return []
    target = username.strip().lower()
    return [
        p for p in app_data.get("predictions", [])
        if (p.get("username") or "").strip().lower() == target
        and not p.get("cleared_by_user", False)
    ]


# HOME PAGE
@app.route("/")
def home():
    return render_template("home.html", active_page="home")


# ASK TO FILL / PREDICTION FORM PAGE
@app.route("/predict-form")
def predict_form():
    if not session.get("user_logged_in"):
        session["user_auth_info"] = "Please login or create a username and password to fill the patient form."
        return redirect(url_for("user_login"))
    current_user = session.get("username", "")
    user_predictions = get_user_predictions(load_app_data(), current_user)
    return render_template(
        "predict.html",
        active_page="predict",
        current_user=current_user,
        user_predictions=user_predictions,
    )


# USER PERSONAL HISTORY PAGE
@app.route("/history")
def user_history():
    if not session.get("user_logged_in"):
        session["user_auth_info"] = "Please login to view your previous predictions."
        return redirect(url_for("user_login"))
    current_user = session.get("username", "")
    user_predictions = get_user_predictions(load_app_data(), current_user)
    high_risk = sum(
        1 for p in user_predictions if p.get("consensus") == "Heart Attack Possibility"
    )
    low_risk = sum(
        1 for p in user_predictions if p.get("consensus") == "No Heart Attack Possibility"
    )
    return render_template(
        "history.html",
        active_page="history",
        current_user=current_user,
        user_predictions=user_predictions,
        stats={
            "total": len(user_predictions),
            "high_risk": high_risk,
            "low_risk": low_risk,
        },
    )


@app.route("/history/clear", methods=["POST"])
def clear_user_history():
    if not session.get("user_logged_in"):
        return redirect(url_for("user_login"))
    target = (session.get("username") or "").strip().lower()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    app_data = load_app_data()
    for p in app_data.get("predictions", []):
        if (p.get("username") or "").strip().lower() == target and not p.get("cleared_by_user", False):
            p["cleared_by_user"] = True
            p["cleared_at"] = now_str
    save_app_data(app_data)
    return redirect(url_for("user_history"))


@app.route("/api/my-predictions")
def api_my_predictions():
    if not session.get("user_logged_in"):
        return jsonify({"success": False, "predictions": []}), 401
    current_user = session.get("username", "")
    user_predictions = get_user_predictions(load_app_data(), current_user)
    return jsonify({"success": True, "predictions": user_predictions})


# ABOUT PAGE
@app.route("/about")
def about():
    return render_template("about.html", active_page="about")


# CONTACT PAGE
@app.route("/contact")
def contact():
    return render_template("contact.html", active_page="contact")


# USER CREATE ACCOUNT (REGISTER)
@app.route("/register", methods=["GET", "POST"])
def user_register():
    if session.get("user_logged_in"):
        return redirect(url_for("predict_form"))

    error_message = None
    form_username = ""

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""
        form_username = username

        if len(username) < 3:
            error_message = "Username must be at least 3 characters."
        elif " " in username:
            error_message = "Username cannot contain spaces."
        elif len(password) < 4:
            error_message = "Password must be at least 4 characters."
        elif password != confirm_password:
            error_message = "Passwords do not match."
        else:
            app_data = load_app_data()
            existing = any(
                u.get("username", "").lower() == username.lower()
                for u in app_data["users"]
            )
            if existing or username.lower() == ADMIN_USERNAME.lower():
                error_message = "Username is already taken. Please choose another."
            else:
                app_data["users"].append({
                    "username": username,
                    "password_hash": generate_password_hash(password),
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "last_login": None,
                    "login_count": 0,
                })
                save_app_data(app_data)
                session["user_auth_success"] = f"Account '{username}' created! Please login below."
                session["user_prefill_username"] = username
                return redirect(url_for("user_login"))

    return render_template(
        "user_register.html",
        active_page="register",
        error_message=error_message,
        form_username=form_username,
    )


# USER & ADMIN LOGIN (SINGLE LOGIN PAGE)
@app.route("/login", methods=["GET", "POST"])
def user_login():
    if session.get("admin_logged_in"):
        return redirect(url_for("admin"))
    if session.get("user_logged_in"):
        return redirect(url_for("predict_form"))

    error_message = None
    success_message = session.pop("user_auth_success", None)
    info_message = session.pop("user_auth_info", None)
    prefill_username = session.pop("user_prefill_username", "")

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        if ADMIN_PASSWORD and hmac.compare_digest(username.casefold(), ADMIN_USERNAME.casefold()) and hmac.compare_digest(password, ADMIN_PASSWORD):
            session.clear()
            session.permanent = False
            session["admin_logged_in"] = True
            session["admin_username"] = ADMIN_USERNAME
            session["user_logged_in"] = True
            session["username"] = ADMIN_USERNAME
            return redirect(url_for("admin"))

        prefill_username = username
        app_data = load_app_data()
        matched_user = next(
            (u for u in app_data["users"] if u.get("username", "").lower() == username.lower()),
            None,
        )

        if matched_user and check_password_hash(matched_user.get("password_hash", ""), password):
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            matched_user["last_login"] = now_str
            matched_user["login_count"] = int(matched_user.get("login_count", 0)) + 1
            app_data["login_logs"].insert(0, {
                "timestamp": now_str,
                "username": matched_user["username"],
            })
            app_data["login_logs"] = app_data["login_logs"][:100]
            save_app_data(app_data)

            session["user_logged_in"] = True
            session["username"] = matched_user["username"]
            return redirect(url_for("predict_form"))

        error_message = "Invalid username or password."

    resp = make_response(render_template(
        "user_login.html",
        active_page="login",
        error_message=error_message,
        success_message=success_message,
        info_message=info_message,
        prefill_username=prefill_username,
    ))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    return resp


@app.route("/logout", methods=["POST"])
def user_logout():
    session.pop("user_logged_in", None)
    session.pop("username", None)
    session.pop("admin_logged_in", None)
    session.pop("admin_username", None)
    return redirect(url_for("home"))


# PRIVATE ADMIN PAGE (NOT SHOWN IN PUBLIC NAVBAR; ASKS ADMIN CREDENTIALS WHEN VISITED DIRECTLY)
@app.route("/admin", methods=["GET", "POST"])
def admin():
    error_message = "Unauthorized access. Please sign in with administrator credentials."

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        if ADMIN_PASSWORD and hmac.compare_digest(username.casefold(), ADMIN_USERNAME.casefold()) and hmac.compare_digest(password, ADMIN_PASSWORD):
            session.clear()
            session.permanent = False
            session["admin_logged_in"] = True
            session["admin_username"] = ADMIN_USERNAME
            session["user_logged_in"] = True
            session["username"] = ADMIN_USERNAME
            return redirect(url_for("admin"))

        error_message = "Unauthorized access. Invalid administrator username or password."

    if not session.get("admin_logged_in"):
        resp = make_response(render_template(
            "admin_login.html",
            active_page="admin",
            error_message=error_message,
        ), 401)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        return resp

    app_data = load_app_data()
    predictions = app_data["predictions"]
    login_logs = app_data["login_logs"]

    pred_counts = {}
    cleared_counts = {}
    for p in predictions:
        uname = p.get("username")
        if uname:
            pred_counts[uname] = pred_counts.get(uname, 0) + 1
            if p.get("cleared_by_user"):
                cleared_counts[uname] = cleared_counts.get(uname, 0) + 1

    registered_users = [
        {
            "username": u.get("username", ""),
            "created_at": u.get("created_at", ""),
            "last_login": u.get("last_login"),
            "login_count": int(u.get("login_count", 0)),
            "prediction_count": pred_counts.get(u.get("username", ""), 0),
            "cleared_count": cleared_counts.get(u.get("username", ""), 0),
        }
        for u in app_data["users"]
    ]

    high_risk_count = sum(
        1 for p in predictions if p.get("consensus") == "Heart Attack Possibility"
    )

    model_status_list = [
        {
            "name": model_name,
            "filename": filename,
            "loaded": model_name in models,
            "features": len(FEATURES),
        }
        for model_name, filename in MODEL_FILES.items()
    ]

    stats = {
        "total_users": len(registered_users),
        "total_logins": len(login_logs),
        "total_predictions": len(predictions),
        "high_risk_count": high_risk_count,
        "loaded_models": len(models),
        "expected_models": len(MODEL_FILES),
    }

    resp = make_response(render_template(
        "admin.html",
        active_page="admin",
        admin_username=session.get("admin_username", ADMIN_USERNAME),
        stats=stats,
        model_status_list=model_status_list,
        predictions=predictions,
        users=registered_users,
        login_logs=login_logs,
    ))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    return resp


@app.route("/admin/delete-user/<username>", methods=["POST"])
def admin_delete_user(username):
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin"))
    target = username.strip().lower()
    app_data = load_app_data()
    app_data["users"] = [
        u for u in app_data["users"]
        if u.get("username", "").strip().lower() != target
    ]
    app_data["predictions"] = [
        p for p in app_data["predictions"]
        if (p.get("username") or "").strip().lower() != target
    ]
    app_data["login_logs"] = [
        log for log in app_data["login_logs"]
        if (log.get("username") or "").strip().lower() != target
    ]
    save_app_data(app_data)
    return redirect(url_for("admin"))


@app.route("/admin/clear-predictions", methods=["POST"])
def admin_clear_predictions():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin"))
    app_data = load_app_data()
    app_data["predictions"] = []
    save_app_data(app_data)
    return redirect(url_for("admin"))


@app.route("/admin/clear-logins", methods=["POST"])
def admin_clear_logins():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin"))
    app_data = load_app_data()
    app_data["login_logs"] = []
    save_app_data(app_data)
    return redirect(url_for("admin"))


# MODEL STATUS
@app.route("/models")
def model_status():

    return jsonify({
        "app_file": str(Path(__file__).resolve()),
        "model_directory": str(BASE_DIR),
        "loaded_models": list(models.keys()),
        "total_loaded": len(models),
        "expected_models": list(MODEL_FILES.keys()),
        "load_errors": model_load_errors
    })


# PREDICTION ROUTE
@app.route("/predict", methods=["POST"])
def predict():

    if not session.get("user_logged_in"):
        return jsonify({
            "success": False,
            "message": "Please login first to run a prediction."
        }), 401

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "success": False,
            "message": "Invalid JSON request."
        }), 400

    # Check missing inputs
    missing = [
        feature for feature in FEATURES
        if feature not in data
        or data[feature] is None
        or str(data[feature]).strip() == ""
    ]

    if missing:
        return jsonify({
            "success": False,
            "message": "Missing values: " + ", ".join(missing)
        }), 400

    # Convert inputs to numbers
    try:
        values = [
            float(data[feature])
            for feature in FEATURES
        ]

    except (ValueError, TypeError):
        return jsonify({
            "success": False,
            "message": "All inputs must be numeric."
        }), 400

    if not np.isfinite(values).all():
        return jsonify({
            "success": False,
            "message": "Invalid numeric values."
        }), 400

    if not 1 <= values[0] <= 120:
        return jsonify({
            "success": False,
            "message": "Age must be between 1 and 120."
        }), 400

    binary_fields = [
        "Gender",
        "Diabetes",
        "Smoking",
        "Alcohol_Consumption",
        "Physical_Activity",
        "Family_History",
        "Heart_Attack_History"
    ]

    for field in binary_fields:

        if float(data[field]) not in (0, 1):
            return jsonify({
                "success": False,
                "message": f"{field} must be 0 or 1."
            }), 400

    # Create input DataFrame in exact training order
    input_df = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    results = {}

    # RUN ALL FIVE MODELS
    for model_name, filename in MODEL_FILES.items():

        model = models.get(model_name)

        if model is None:

            results[model_name] = {
                "prediction": None,
                "probability": None,
                "error": model_load_errors.get(
                    model_name,
                    "Model not loaded."
                )
            }

            continue

        try:

            prediction = model.predict(input_df)[0]

            if isinstance(prediction, np.generic):
                prediction = prediction.item()

            probability = None

            if hasattr(model, "predict_proba"):

                try:

                    probabilities = model.predict_proba(
                        input_df
                    )[0]

                    classes = getattr(
                        model,
                        "classes_",
                        range(len(probabilities))
                    )

                    probability = {
                        str(label): round(float(prob), 6)
                        for label, prob in zip(
                            classes,
                            probabilities
                        )
                    }

                except Exception as probability_error:

                    print(
                        "[PROBABILITY WARNING]",
                        model_name,
                        probability_error
                    )

            elif hasattr(model, "decision_function"):

                try:

                    decision_val = float(
                        np.ravel(model.decision_function(input_df))[0]
                    )
                    clipped = float(np.clip(decision_val, -60.0, 60.0))
                    pos_prob = 1.0 / (1.0 + float(np.exp(-clipped)))
                    neg_prob = 1.0 - pos_prob

                    classes = getattr(model, "classes_", [0, 1])

                    if len(classes) == 2:
                        probability = {
                            str(classes[0]): round(neg_prob, 6),
                            str(classes[1]): round(pos_prob, 6),
                        }

                except Exception as decision_error:

                    print(
                        "[DECISION PROBABILITY WARNING]",
                        model_name,
                        decision_error
                    )

            prediction_label = format_prediction_label(prediction)

            results[model_name] = {
                "prediction": prediction_label,
                "prediction_code": prediction,
                "probability": probability,
                "error": None
            }

            print(
                "[PREDICTION SUCCESS]",
                model_name,
                prediction,
                "->",
                prediction_label
            )

        except Exception as error:

            print(
                "[PREDICTION ERROR]",
                model_name,
                error
            )

            traceback.print_exc()

            results[model_name] = {
                "prediction": None,
                "probability": None,
                "error": str(error)
            }

    total_loaded = len(models)

    total_predicted = sum(
        1
        for result in results.values()
        if result.get("prediction") is not None
    )

    if total_predicted > 0:
        positive_votes = sum(
            1 for r in results.values() if r.get("prediction") == "Heart Attack Possibility"
        )
        negative_votes = sum(
            1 for r in results.values() if r.get("prediction") == "No Heart Attack Possibility"
        )
        consensus = (
            "Heart Attack Possibility"
            if positive_votes > negative_votes
            else "No Heart Attack Possibility"
        )
        try:
            app_data = load_app_data()
            formatted_inputs = {
                "Age": int(values[0]),
                "Gender": "Male" if int(values[1]) == 1 else "Female",
                "Diabetes": "Yes" if int(values[2]) == 1 else "No",
                "Smoking": "Yes" if int(values[3]) == 1 else "No",
                "Alcohol_Consumption": "Yes" if int(values[4]) == 1 else "No",
                "Physical_Activity": "Yes" if int(values[5]) == 1 else "No",
                "Cholesterol_Level": round(float(values[6]), 2),
                "LDL_Level": round(float(values[7]), 2),
                "HDL_Level": round(float(values[8]), 2),
                "Diastolic_BP": round(float(values[9]), 2),
                "Family_History": "Yes" if int(values[10]) == 1 else "No",
                "Heart_Attack_History": "Yes" if int(values[11]) == 1 else "No",
            }
            model_results = {
                m_name: (m_res.get("prediction") or m_res.get("error") or "N/A")
                for m_name, m_res in results.items()
            }
            submitted_by = session.get("username") or "Guest"
            app_data["predictions"].insert(0, {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "username": submitted_by,
                "age": int(values[0]),
                "gender": "Male" if int(values[1]) == 1 else "Female",
                "cholesterol": round(float(values[6]), 1),
                "diastolic_bp": round(float(values[9]), 1),
                "positive_votes": positive_votes,
                "negative_votes": negative_votes,
                "consensus": consensus,
                "inputs": formatted_inputs,
                "model_results": model_results,
                "cleared_by_user": False,
                "cleared_at": None,
            })
            app_data["predictions"] = app_data["predictions"][:200]
            save_app_data(app_data)
        except Exception as log_err:
            print("[LOG WARNING]", log_err)

    return jsonify({
        "success": total_predicted > 0,
        "message": (
            "Predictions completed."
            if total_predicted > 0
            else "No model generated a prediction."
        ),
        "total_loaded": total_loaded,
        "total_predicted": total_predicted,
        "results": results,
        "load_errors": model_load_errors
    })


# RUN FLASK
if __name__ == "__main__":

    print("\n========== HEART ATTACK PREDICTION ==========")

    print("APP FILE:", Path(__file__).resolve())
    print("MODEL DIRECTORY:", BASE_DIR)

    print("TOTAL MODELS:", len(models))
    print("LOADED MODELS:", list(models.keys()))

    print("MODEL ERRORS:", model_load_errors)

    port = int(os.environ.get("PORT", 8080))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"

    print(f"\nOpen http://{host}:{port}")

    app.run(
        host=host,
        port=port,
        debug=False,
        use_reloader=False
    )
