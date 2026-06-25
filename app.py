import os
import glob
import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# ── Load model & scaler ───────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_artifact(path):
    with open(path, "rb") as f:
        return pickle.load(f)

# Auto-detect the best_model_*.pkl file
model_files = glob.glob(os.path.join(BASE_DIR, "best_model_*.pkl"))
if not model_files:
    raise FileNotFoundError("No best_model_*.pkl found. Run the notebook first.")

MODEL_PATH  = model_files[0]
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

model  = load_artifact(MODEL_PATH)
scaler = load_artifact(SCALER_PATH)

MODEL_NAME = (
    os.path.basename(MODEL_PATH)
    .replace("best_model_", "")
    .replace(".pkl", "")
    .replace("_", " ")
    .title()
)

# Feature order MUST match the training order
FEATURE_ORDER = [
    "crime_rate", "residential_land", "industrial_acres", "charles_river",
    "nitric_oxide", "avg_rooms", "old_units_ratio", "employment_dist",
    "highway_access", "property_tax", "pupil_teacher_ratio",
    "black_proportion", "lower_status_pct",
    "rooms_per_crime", "tax_per_room", "industry_pollution",
]

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", model_name=MODEL_NAME)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        # Fences for capping (Winsorization)
        fences = {
            'crime_rate': (-5.31051125, 9.06963875),
            'residential_land': (-18.75, 31.25),
            'industrial_acres': (-14.175, 37.465),
            'nitric_oxide': (0.1865, 0.8865),
            'avg_rooms': (4.7785, 7.7305),
            'old_units_ratio': (-28.55, 167.65),
            'employment_dist': (-2.5322, 9.8208),
            'highway_access': (-26.0, 54.0),
            'property_tax': (-301.5, 1246.5),
            'pupil_teacher_ratio': (13.2, 24.4),
            'black_proportion': (344.10625, 427.49625),
            'lower_status_pct': (-8.0575, 31.9625)
        }

        # Skewed features to apply log1p
        skewed_feats = {'crime_rate', 'residential_land', 'employment_dist', 'highway_access', 'pupil_teacher_ratio', 'black_proportion', 'lower_status_pct'}

        processed = {}

        # 1. Cap and log transform primary features
        for col in fences:
            val = float(data[col])
            # Cap
            low, high = fences[col]
            val = max(low, min(high, val))
            # Log transform if skewed
            if col in skewed_feats:
                val = np.log1p(val)
            processed[col] = val

        # charles_river is binary, not capped or log-transformed
        processed['charles_river'] = float(data['charles_river'])

        # 2. Engineered features (using the processed variables!)
        processed['rooms_per_crime'] = processed['avg_rooms'] / (processed['crime_rate'] + 1e-6)
        processed['tax_per_room'] = processed['property_tax'] / (processed['avg_rooms'] + 1e-6)
        processed['industry_pollution'] = processed['industrial_acres'] * processed['nitric_oxide']

        # Feature vector order MUST match training
        feature_order = [
            "crime_rate", "residential_land", "industrial_acres", "charles_river",
            "nitric_oxide", "avg_rooms", "old_units_ratio", "employment_dist",
            "highway_access", "property_tax", "pupil_teacher_ratio",
            "black_proportion", "lower_status_pct",
            "rooms_per_crime", "tax_per_room", "industry_pollution"
        ]

        feature_vector = np.array([[processed[col] for col in feature_order]])

        scaled = scaler.transform(feature_vector)
        price  = model.predict(scaled)[0]

        # Confidence band ± 10 % (heuristic)
        low  = round(float(price) * 0.90, 2)
        high = round(float(price) * 1.10, 2)

        return jsonify({
            "success"   : True,
            "price"     : round(float(price), 2),
            "price_low" : low,
            "price_high": high,
            "model"     : MODEL_NAME,
        })

    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME})


if __name__ == "__main__":
    print(f"Model loaded  : {MODEL_NAME}")
    print(f"Model path    : {MODEL_PATH}")
    app.run(debug=True, host="0.0.0.0", port=5000)