
from flask import Flask, render_template, request, jsonify
from datetime import datetime
from threading import Timer
import webbrowser
import math
import numpy as np

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score

app = Flask(__name__)

# =========================
# PARKING CONFIGURATION
# =========================

TOTAL_SLOTS = 20
RATE_PER_HOUR = 30

slots = {
    f"P-{i:02d}": None
    for i in range(1, TOTAL_SLOTS + 1)
}

vehicles = {}
total_revenue = 0

TYPE_CODES = {
    "Bike": 0,
    "Car": 1,
    "SUV": 2
}

# =========================
# MACHINE LEARNING TRAINING
# =========================

def train_ml_models():

    rng = np.random.default_rng(42)

    # ---------------------------------
    # MODEL 1: SLOT CLASSIFICATION
    # ---------------------------------

    X_slot = []
    y_slot = []

    for _ in range(12000):

        vehicle_code = int(rng.integers(0, 3))
        slot_number = int(rng.integers(1, TOTAL_SLOTS + 1))
        occupancy_percent = float(rng.uniform(0, 100))
        nearby_occupied = int(rng.integers(0, 3))

        # Simulated layout preferences:
        # Bike -> lower-number slots
        # Car -> central slots
        # SUV -> outer slots

        if vehicle_code == 0:
            position_score = 1 - (slot_number - 1) / 19

        elif vehicle_code == 1:
            position_score = 1 - abs(slot_number - 10.5) / 9.5

        else:
            position_score = abs(slot_number - 10.5) / 9.5

        score = (
            position_score
            - 0.12 * nearby_occupied
            - 0.08 * (occupancy_percent / 100)
            + rng.normal(0, 0.16)
        )

        suitable = int(score > 0.48)

        X_slot.append([
            vehicle_code,
            slot_number,
            occupancy_percent,
            nearby_occupied
        ])

        y_slot.append(suitable)

    X_train, X_test, y_train, y_test = train_test_split(
        X_slot,
        y_slot,
        test_size=0.2,
        random_state=42,
        stratify=y_slot
    )

    slot_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        random_state=42,
        class_weight="balanced"
    )

    slot_model.fit(X_train, y_train)

    slot_accuracy = accuracy_score(
        y_test,
        slot_model.predict(X_test)
    )

    # ---------------------------------
    # MODEL 2: OCCUPANCY REGRESSION
    # ---------------------------------

    X_demand = []
    y_demand = []

    for _ in range(12000):

        hour = int(rng.integers(0, 24))
        weekday = int(rng.integers(0, 7))
        current_occupancy = float(rng.uniform(0, 100))

        morning_peak = 25 * np.exp(
            -((hour - 9) ** 2) / 8
        )

        evening_peak = 30 * np.exp(
            -((hour - 18) ** 2) / 10
        )

        weekend_effect = 8 if weekday >= 5 else 0

        target = (
            15
            + morning_peak
            + evening_peak
            + weekend_effect
            + 0.40 * current_occupancy
            + rng.normal(0, 6)
        )

        target = float(np.clip(target, 0, 100))

        X_demand.append([
            hour,
            weekday,
            current_occupancy
        ])

        y_demand.append(target)

    X_train, X_test, y_train, y_test = train_test_split(
        X_demand,
        y_demand,
        test_size=0.2,
        random_state=42
    )

    demand_model = RandomForestRegressor(
        n_estimators=120,
        max_depth=14,
        random_state=42,
        n_jobs=-1
    )

    demand_model.fit(X_train, y_train)

    demand_r2 = r2_score(
        y_test,
        demand_model.predict(X_test)
    )

    # ---------------------------------
    # MODEL 3: PARKING DURATION
    # ---------------------------------

    X_duration = []
    y_duration = []

    for _ in range(10000):

        vehicle_code = int(rng.integers(0, 3))
        hour = int(rng.integers(0, 24))
        weekday = int(rng.integers(0, 7))
        occupancy_percent = float(rng.uniform(0, 100))

        base_duration = [1.2, 2.0, 2.7][vehicle_code]

        peak_effect = (
            0.5 if 8 <= hour <= 11 or 16 <= hour <= 20
            else 0
        )

        weekend_effect = 0.4 if weekday >= 5 else 0

        duration = (
            base_duration
            + peak_effect
            + weekend_effect
            + 0.006 * occupancy_percent
            + rng.normal(0, 0.5)
        )

        duration = float(np.clip(duration, 0.5, 8))

        X_duration.append([
            vehicle_code,
            hour,
            weekday,
            occupancy_percent
        ])

        y_duration.append(duration)

    X_train, X_test, y_train, y_test = train_test_split(
        X_duration,
        y_duration,
        test_size=0.2,
        random_state=42
    )

    duration_model = RandomForestRegressor(
        n_estimators=120,
        max_depth=14,
        random_state=42,
        n_jobs=-1
    )

    duration_model.fit(X_train, y_train)

    duration_r2 = r2_score(
        y_test,
        duration_model.predict(X_test)
    )

    metrics = {
        "slot_accuracy": round(float(slot_accuracy), 3),
        "occupancy_r2": round(float(demand_r2), 3),
        "duration_r2": round(float(duration_r2), 3)
    }

    return slot_model, demand_model, duration_model, metrics


slot_model, demand_model, duration_model, ml_metrics = (
    train_ml_models()
)


# =========================
# LIVE PARKING FEATURES
# =========================

def get_occupancy_percent():

    occupied = sum(
        1 for value in slots.values()
        if value is not None
    )

    return (occupied / TOTAL_SLOTS) * 100


# =========================
# ML OCCUPANCY PREDICTION
# =========================

def predict_occupancy():

    now = datetime.now()

    features = [[
        now.hour,
        now.weekday(),
        get_occupancy_percent()
    ]]

    prediction = demand_model.predict(features)[0]

    return round(float(np.clip(prediction, 0, 100)), 1)


# =========================
# ML DURATION PREDICTION
# =========================

def predict_duration(vehicle_type):

    now = datetime.now()

    vehicle_code = TYPE_CODES.get(vehicle_type, 1)

    features = [[
        vehicle_code,
        now.hour,
        now.weekday(),
        get_occupancy_percent()
    ]]

    prediction = duration_model.predict(features)[0]

    return round(float(np.clip(prediction, 0.5, 8)), 1)


# =========================
# HOME
# =========================

@app.route("/")
def home():
    return render_template("parking.html")


# =========================
# PARKING STATE
# =========================

@app.get("/api/state")
def get_state():

    slot_data = {}

    for slot_name, data in slots.items():

        if data is None:
            slot_data[slot_name] = None

        else:
            slot_data[slot_name] = {
                "vehicle": data["vehicle"],
                "type": data["type"],
                "owner": data["owner"],
                "entry": data["entry"].strftime("%I:%M %p")
            }

    occupied = sum(
        1 for value in slots.values()
        if value is not None
    )

    return jsonify({
        "total": TOTAL_SLOTS,
        "available": TOTAL_SLOTS - occupied,
        "occupied": occupied,
        "revenue": total_revenue,
        "slots": slot_data,
        "ml_prediction": predict_occupancy()
    })


# =========================
# ML SMART SLOT SELECTION
# =========================

def find_smart_slot(vehicle_type):

    available = [
        slot for slot, value in slots.items()
        if value is None
    ]

    if not available:
        return None, None

    vehicle_code = TYPE_CODES.get(vehicle_type, 1)
    occupancy_percent = get_occupancy_percent()

    candidates = []

    for slot in available:

        slot_number = int(slot.split("-")[1])

        nearby_occupied = sum(
            1
            for number in (
                slot_number - 1,
                slot_number + 1
            )
            if 1 <= number <= TOTAL_SLOTS
            and slots[f"P-{number:02d}"] is not None
        )

        features = [[
            vehicle_code,
            slot_number,
            occupancy_percent,
            nearby_occupied
        ]]

        probabilities = slot_model.predict_proba(features)[0]

        suitable_index = list(
            slot_model.classes_
        ).index(1)

        confidence = float(probabilities[suitable_index])

        candidates.append((slot, confidence))

    best_slot, confidence = max(
        candidates,
        key=lambda item: item[1]
    )

    return best_slot, round(confidence * 100, 1)


# =========================
# VEHICLE ENTRY
# =========================

@app.post("/api/entry")
def vehicle_entry():

    data = request.get_json() or {}

    vehicle = data.get("vehicle", "").strip().upper()
    vehicle_type = data.get("type", "Car")
    owner = data.get("owner", "").strip()

    if not vehicle:
        return jsonify({
            "success": False,
            "message": "Please enter vehicle number."
        }), 400

    if vehicle in vehicles:
        return jsonify({
            "success": False,
            "message": "This vehicle is already parked."
        }), 400

    slot, slot_confidence = find_smart_slot(vehicle_type)

    if slot is None:
        return jsonify({
            "success": False,
            "message": "Parking area is full."
        }), 400

    # ML estimate is informational, not the final fee
    estimated_duration = predict_duration(vehicle_type)

    estimated_fee = (
        math.ceil(estimated_duration) * RATE_PER_HOUR
    )

    now = datetime.now()

    record = {
        "vehicle": vehicle,
        "type": vehicle_type,
        "owner": owner or "Guest",
        "slot": slot,
        "entry": now,
        "estimated_duration": estimated_duration
    }

    slots[slot] = record
    vehicles[vehicle] = record

    return jsonify({
        "success": True,
        "vehicle": vehicle,
        "slot": slot,
        "entry": now.strftime("%I:%M %p"),
        "message": f"Vehicle successfully parked in {slot}.",

        # Additional ML outputs; old frontend can ignore these
        "ml_slot_confidence": slot_confidence,
        "estimated_duration_hours": estimated_duration,
        "estimated_fee": estimated_fee
    })


# =========================
# ACTUAL PARKING FEE
# =========================

def calculate_fee(entry_time):

    now = datetime.now()

    seconds = max(
        0,
        (now - entry_time).total_seconds()
    )

    hours = max(
        1,
        int((seconds + 3599) // 3600)
    )

    fee = hours * RATE_PER_HOUR

    return hours, fee


# =========================
# VEHICLE EXIT
# =========================

@app.post("/api/exit")
def vehicle_exit():

    global total_revenue

    data = request.get_json() or {}

    vehicle = data.get("vehicle", "").strip().upper()

    if not vehicle:
        return jsonify({
            "success": False,
            "message": "Please enter vehicle number."
        }), 400

    record = vehicles.get(vehicle)

    if record is None:
        return jsonify({
            "success": False,
            "message": "Vehicle is not currently parked."
        }), 404

    hours, fee = calculate_fee(record["entry"])
    exit_time = datetime.now()
    slot = record["slot"]

    slots[slot] = None
    del vehicles[vehicle]
    total_revenue += fee

    return jsonify({
        "success": True,
        "vehicle": vehicle,
        "slot": slot,
        "type": record["type"],
        "owner": record["owner"],
        "entry": record["entry"].strftime("%I:%M %p"),
        "exit": exit_time.strftime("%I:%M %p"),
        "hours": hours,
        "fee": fee,

        # Informational ML estimate
        "estimated_duration_hours": record.get(
            "estimated_duration"
        )
    })


# =========================
# SEARCH VEHICLE
# =========================

@app.get("/api/search")
def search_vehicle():

    vehicle = request.args.get(
        "vehicle", ""
    ).strip().upper()

    if not vehicle:
        return jsonify({
            "success": False,
            "message": "Enter vehicle number."
        }), 400

    record = vehicles.get(vehicle)

    if record is None:
        return jsonify({
            "success": False,
            "message": "Vehicle not found in parking."
        }), 404

    hours, fee = calculate_fee(record["entry"])

    return jsonify({
        "success": True,
        "vehicle": record["vehicle"],
        "type": record["type"],
        "owner": record["owner"],
        "slot": record["slot"],
        "entry": record["entry"].strftime("%I:%M %p"),
        "duration": hours,
        "current_fee": fee,

        # ML estimate for comparison
        "estimated_duration_hours": record.get(
            "estimated_duration"
        )
    })


# =========================
# ML PREDICTION API
# =========================

@app.get("/api/prediction")
def ml_prediction():

    duration_estimates = {
        vehicle_type: predict_duration(vehicle_type)
        for vehicle_type in ("Bike", "Car", "SUV")
    }

    return jsonify({
        "success": True,
        "predicted_occupancy_percent": predict_occupancy(),
        "estimated_duration_hours": duration_estimates,
        "model_evaluation": ml_metrics,
        "training_data": "synthetic_demo_data"
    })


# =========================
# AUTOMATIC BROWSER
# =========================

def open_browser():
    webbrowser.open("http://127.0.0.1:5000")


# =========================
# START
# =========================

if __name__ == "__main__":

    Timer(1, open_browser).start()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
