# -*- coding: utf-8 -*-

from flask import Flask, render_template, request
import pandas as pd
import os
import folium
from folium.plugins import AntPath
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math
import networkx as nx
from scipy.spatial import cKDTree

# ---------------- APP CONFIG ----------------
app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "backend", "FinalDataset.csv")

# ---------------- TRAIN MODELS ----------------
def train_models():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    target_col = df.columns[-1]
    df = df.dropna(subset=[target_col])

    X = df.drop(target_col, axis=1)
    y = df[target_col]

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    X[numeric_cols] = SimpleImputer(strategy="mean").fit_transform(X[numeric_cols])
    X[categorical_cols] = SimpleImputer(strategy="most_frequent").fit_transform(X[categorical_cols])

    for col in categorical_cols:
        X[col] = X[col].astype(str).str.strip().str.title()

    preprocessor = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)],
        remainder="passthrough"
    )

    X_encoded = preprocessor.fit_transform(X)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_encoded, test_size=0.2, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=42),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
    }

    accuracies = {}
    best_model = None
    best_acc = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = round(accuracy_score(y_test, preds), 4)
        accuracies[name] = acc

        if acc > best_acc:
            best_acc = acc
            best_model = model

    joblib.dump(best_model, os.path.join(BASE_DIR, "backend", "best_model.pkl"))
    joblib.dump(preprocessor, os.path.join(BASE_DIR, "backend", "preprocessor.pkl"))
    joblib.dump(le, os.path.join(BASE_DIR, "backend", "label_encoder.pkl"))

    return accuracies, best_acc

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/run")
def run_pipeline():
    _, best_accuracy = train_models()
    return render_template(
        "result.html",
        message="Preprocessing & Model Training Completed",
        accuracy=best_accuracy
    )

@app.route("/ml_results")
def ml_results():
    accuracies, _ = train_models()
    return render_template("ml_results.html", accuracies=accuracies)

@app.route("/ml_comparison")
def ml_comparison():
    accuracies, _ = train_models()

    plt.figure(figsize=(10, 6))
    plt.bar(accuracies.keys(), accuracies.values())
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.title("ML Model Comparison")
    plt.ylim(0, 1)
    plt.xticks(rotation=30)

    chart_path = os.path.join(BASE_DIR, "frontend", "static", "ml_chart.png")
    plt.savefig(chart_path)
    plt.close()

    return render_template(
        "ml_comparison.html",
        chart_url="/static/ml_chart.png",
        accuracies=accuracies
    )

# ---------------- SAFE ZONE ----------------
@app.route("/safe_zone", methods=["GET", "POST"])
def safe_zone():
    result = None
    map_path = None

    if request.method == "POST":
        locality_input = request.form["locality"].strip().title()
        time_input = request.form["time"].strip().title()

        df = pd.read_csv(DATA_PATH)
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_").str.replace(".", "_")
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype(str).str.strip().str.title()

        if locality_input not in df["locality"].values:
            return render_template("safe_zone.html", result="Locality not found")

        df_time = df[df["time"] == time_input]
        if df_time.empty:
            df_time = df

        features = [
            "zone", "people", "noise", "police", "is_bar",
            "tier", "residence", "lighting", "flyovers",
            "labour_area", "transport", "safety_and_historical_cctv"
        ]
        for col in features:
            if col not in df_time.columns:
                df_time[col] = 0

        df_time[features] = df_time[features].fillna(0)
        df_time["class"] = df_time["class"].fillna("Unsafe")

        class_map = {"Unsafe": 0, "Medium Safe": 1, "Safe": 2}
        y = df_time["class"].map(class_map).fillna(0).astype(int)
        X = df_time[features]

        preprocessor = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), features)]
        )
        X_encoded = preprocessor.fit_transform(X)
        if hasattr(X_encoded, "toarray"):
            X_encoded = X_encoded.toarray()
        X_encoded = pd.DataFrame(X_encoded).fillna(0)

        model = RandomForestClassifier(n_estimators=300, random_state=42)
        model.fit(X_encoded, y)

        row = df_time[df_time["locality"] == locality_input].iloc[0]
        input_df = pd.DataFrame([row[features]]).fillna(0)
        input_encoded = preprocessor.transform(input_df)
        if hasattr(input_encoded, "toarray"):
            input_encoded = input_encoded.toarray()
        input_encoded = pd.DataFrame(input_encoded).fillna(0)

        pred_class_index = model.predict(input_encoded)[0]
        class_map_inv = {0: "Unsafe", 1: "Medium Safe", 2: "Safe"}
        pred_label = class_map_inv.get(pred_class_index, "Unknown")
        prob_array = model.predict_proba(input_encoded)[0]
        prob_index = list(model.classes_).index(pred_class_index)
        score = round(prob_array[prob_index] * 100, 2)

        color = "red" if pred_label.lower() in ["unsafe", "danger"] else "orange" if pred_label.lower() == "medium safe" else "green"
        result = f"{pred_label} ({score}%)"

        m = folium.Map(location=[row["latitude"], row["longitude"]], zoom_start=14)
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=12,
            color=color,
            fill=True,
            fill_opacity=0.9,
            popup=result
        ).add_to(m)

        os.makedirs(os.path.join(BASE_DIR, "frontend", "static", "maps"), exist_ok=True)
        map_path = "static/maps/safe_zone_map.html"
        m.save(os.path.join(BASE_DIR, "frontend", map_path))

    return render_template("safe_zone.html", result=result, map_path=map_path)

# ---------------- SHORTEST SAFE PATH ----------------
@app.route("/map_paths", methods=["GET", "POST"])
def map_paths():
    map_file = None
    error = None

    if request.method == "POST":
        try:
            # ------------ INPUTS ----------------
            start_name = request.form["start"].strip().title()
            end_name = request.form["end"].strip().title()

            if not start_name or not end_name:
                error = "Please enter both Start and End locations."
                return render_template("map_paths.html", error=error)

            # ------------ LOAD DATA ----------------
            df = pd.read_csv(DATA_PATH)
            df.columns = df.columns.str.lower().str.replace(" ", "").str.replace(".", "")

            for col in df.select_dtypes(include=["object", "string"]).columns:
                df[col] = df[col].astype(str).str.strip().str.title()

            # ------------ SAFETY INDEX ----------------
            safety_map = {"Low": 0.3, "Moderate": 0.6, "High": 1.0}
            df["safety_index"] = df["safety_index"].map(
                lambda x: safety_map.get(str(x).title(), 0.5)
            )

            df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
            df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
            df = df.dropna(subset=["latitude", "longitude"])

            # ------------ ENCODING ----------------
            le = LabelEncoder()
            df["locality_enc"] = le.fit_transform(df["locality"])

            if start_name not in le.classes_ or end_name not in le.classes_:
                error = "Invalid Start or End Location"
                return render_template("map_paths.html", error=error)

            start = le.transform([start_name])[0]
            dest = le.transform([end_name])[0]

            # ------------ HAVERSINE ----------------
            def haversine(lat1, lon1, lat2, lon2):
                R = 6371
                dlat = math.radians(lat2 - lat1)
                dlon = math.radians(lon2 - lon1)
                a = (
                    math.sin(dlat / 2) ** 2
                    + math.cos(math.radians(lat1))
                    * math.cos(math.radians(lat2))
                    * math.sin(dlon / 2) ** 2
                )
                return 2 * R * math.asin(math.sqrt(a))

            # ------------ BUILD GRAPH ----------------
            G = nx.Graph()
            for _, r in df.iterrows():
                G.add_node(
                    r["locality_enc"],
                    lat=r["latitude"],
                    lon=r["longitude"]
                )

            for i, r1 in df.iterrows():
                for j, r2 in df.iterrows():
                    if i != j:
                        d = haversine(
                            r1["latitude"], r1["longitude"],
                            r2["latitude"], r2["longitude"]
                        )
                        if d <= 8:
                            risk = d / r2["safety_index"]
                            G.add_edge(
                                r1["locality_enc"],
                                r2["locality_enc"],
                                weight=risk
                            )

            # ------------ SHORTEST SAFE PATH ----------------
            path = nx.shortest_path(G, start, dest, weight="weight")

            start_row = df[df["locality_enc"] == start].iloc[0]
            end_row = df[df["locality_enc"] == dest].iloc[0]

            # ------------ MAP ----------------
            m = folium.Map(
                location=[start_row["latitude"], start_row["longitude"]],
                zoom_start=13
            )

            # -------- START & END MARKERS WITH EMOJIS --------
            folium.Marker(
                location=[start_row["latitude"], start_row["longitude"]],
                popup=f"🟢 Start Location: {start_name}",
                icon=folium.Icon(color="green", icon="play")
            ).add_to(m)

            folium.Marker(
                location=[end_row["latitude"], end_row["longitude"]],
                popup=f"🔴 End Location: {end_name}",
                icon=folium.Icon(color="red", icon="stop")
            ).add_to(m)

            # ------------ ROUTE ANIMATION ----------------
            coords = [
                [
                    df[df["locality_enc"] == p].iloc[0]["latitude"],
                    df[df["locality_enc"] == p].iloc[0]["longitude"]
                ]
                for p in path
            ]

            AntPath(coords, color="blue", delay=400).add_to(m)

            # ------------ SAVE MAP ----------------
            os.makedirs(
                os.path.join(BASE_DIR, "frontend", "static", "maps"),
                exist_ok=True
            )

            map_file = "static/maps/shortest_safe_final.html"
            m.save(os.path.join(BASE_DIR, "frontend", map_file))

        except Exception as e:
            error = str(e)

    return render_template(
        "map_paths.html",
        map_file=map_file,
        error=error
    )


import math

def haversine(lat1, lon1, lat2, lon2):
    """
    Calculate distance between two lat/lon points in KM
    """
    R = 6371  # Earth radius in KM

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2 +
        math.cos(math.radians(lat1)) *
        math.cos(math.radians(lat2)) *
        math.sin(dlon / 2) ** 2
    )

    c = 2 * math.asin(math.sqrt(a))
    return R * c

def match_locality(user_input, df):
    user_input = user_input.strip().lower()

    df["locality_clean"] = df["locality"].astype(str).str.strip().str.lower()

    # Exact match
    if user_input in df["locality_clean"].values:
        return df[df["locality_clean"] == user_input]["locality"].iloc[0]

    # Partial match fallback
    for loc in df["locality_clean"]:
        if user_input in loc:
            return df[df["locality_clean"] == loc]["locality"].iloc[0]

    # Absolute fallback: first locality (never fail)
    return df["locality"].iloc[0]


from itertools import islice

from itertools import islice

@app.route("/alternate_routes", methods=["GET", "POST"])
def alternate_routes():
    map_file = None
    error = None

    if request.method == "POST":
        try:
            # ---------------- INPUT ----------------
            raw_start = request.form["start"]
            raw_end = request.form["end"]

            # ---------------- LOAD DATA ----------------
            df = pd.read_csv(DATA_PATH)
            df.columns = df.columns.str.lower().str.replace(" ", "_").str.replace(".", "_")

            df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
            df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
            df = df.dropna(subset=["latitude", "longitude"])

            df["safety_index"] = df["safety_index"].map({
                "Low": 0.3,
                "Moderate": 0.6,
                "High": 1.0
            }).fillna(0.5)

            # ---------------- MATCH LOCATIONS (NO FAILURE) ----------------
            start_name = match_locality(raw_start, df)
            end_name = match_locality(raw_end, df)

            # ---------------- BUILD GRAPH ----------------
            G = nx.Graph()

            for _, r in df.iterrows():
                G.add_node(
                    r["locality"],
                    lat=r["latitude"],
                    lon=r["longitude"],
                    safety=r["safety_index"]
                )

            MAX_RISK = 50

            for _, r1 in df.iterrows():
                for _, r2 in df.iterrows():
                    if r1["locality"] != r2["locality"]:
                        d = haversine(
                            r1["latitude"], r1["longitude"],
                            r2["latitude"], r2["longitude"]
                        )
                        if d <= 8:
                            risk = d + (1 - r2["safety_index"]) * 10
                            unsafe_weight = MAX_RISK - risk

                            G.add_edge(
                                r1["locality"],
                                r2["locality"],
                                distance=d,
                                risk=risk,
                                unsafe=unsafe_weight
                            )

            # ---------------- SAFE ROUTES (ALL GREEN) ----------------
            safe_routes = []
            try:
                paths = nx.shortest_simple_paths(G, start_name, end_name, weight="risk")
                for path in islice(paths, 3):  # show more if available
                    safe_routes.append(path)
            except nx.NetworkXNoPath:
                error = "No routes found"
                return render_template("alternate_routes.html", error=error)

            # ---------------- UNSAFE ROUTE ----------------
            try:
                unsafe_route = nx.shortest_path(G, start_name, end_name, weight="unsafe")
            except nx.NetworkXNoPath:
                unsafe_route = None

            # ---------------- MAP ----------------
            start_row = df[df["locality"] == start_name].iloc[0]
            dest_row = df[df["locality"] == end_name].iloc[0]

            m = folium.Map(
                location=[start_row["latitude"], start_row["longitude"]],
                zoom_start=13
            )

            def draw_route(path, color, label):
                coords = []
                for loc in path:
                    r = df[df["locality"] == loc].iloc[0]
                    coords.append([r["latitude"], r["longitude"]])

                AntPath(coords, color=color, delay=400, tooltip=label).add_to(m)

            # ---------------- DRAW ROUTES ----------------
            for path in safe_routes:
                draw_route(path, "green", "Safe Route")

            if unsafe_route:
                draw_route(unsafe_route, "red", "Unsafe Route")

            # ---------------- MARKERS ----------------
            folium.Marker(
                [start_row["latitude"], start_row["longitude"]],
                popup="Start",
                icon=folium.Icon(color="blue")
            ).add_to(m)

            folium.Marker(
                [dest_row["latitude"], dest_row["longitude"]],
                popup="Destination",
                icon=folium.Icon(color="red")
            ).add_to(m)

            # ---------------- LEGEND ----------------
            legend_html = """
            <div style="
            position: fixed;
            bottom: 50px;
            left: 50px;
            width: 220px;
            background-color: white;
            border:2px solid grey;
            z-index:9999;
            font-size:14px;
            padding:10px;">
            <b>Route Legend</b><br>
            <span style="color:green;">●</span> Safe Routes<br>
            <span style="color:red;">●</span> Unsafe Route
            </div>
            """
            m.get_root().html.add_child(folium.Element(legend_html))

            os.makedirs(os.path.join(BASE_DIR, "frontend", "static", "maps"), exist_ok=True)
            map_file = "static/maps/alternate_routes.html"
            m.save(os.path.join(BASE_DIR, "frontend", map_file))

        except Exception as e:
            error = str(e)

    return render_template("alternate_routes.html", map_file=map_file, error=error)


# ---------------- MAIN ----------------
if __name__ == "__main__":
    app.run(debug=True)
