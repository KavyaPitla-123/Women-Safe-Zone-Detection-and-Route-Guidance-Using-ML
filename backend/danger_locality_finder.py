import pandas as pd
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("FinalDataset.csv")
df.columns = df.columns.str.strip()

# Map target classes to numeric
class_map = {"Safe": 2, "Medium Safe": 1, "Unsafe": 0, "Danger": 0}
df["class_num"] = df["class"].map(class_map)
df = df.dropna(subset=["class_num"])

# Separate features and target
target_col = "class_num"
feature_cols = df.drop(columns=["class", "class_num"]).columns.tolist()

X = df[feature_cols]
y = df[target_col]

# Identify categorical columns
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

# Fill missing values
X[categorical_cols] = X[categorical_cols].fillna("Unknown")
X = X.fillna(0)

# One-hot encode categorical columns
preprocessor = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)],
    remainder="passthrough"
)
X_encoded = preprocessor.fit_transform(X)

# Train RandomForest
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_encoded, y)

# Predict probabilities
probs = model.predict_proba(X_encoded)

# Unsafe class is index 0
unsafe_probs = probs[:, 0]  # probability of "Unsafe"/"Danger"

# Get localities with score < 50% safe
unsafe_localities = df.loc[unsafe_probs > 0.5, "locality"].unique()

print("🚨 Localities likely to be unsafe (score < 50% safe) 🚨")
for loc in unsafe_localities:
    print(" -", loc)
