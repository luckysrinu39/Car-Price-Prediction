import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset
df = pd.read_csv("automobileEDA.csv")

# Replace '?' with NaN
df.replace('?', np.nan, inplace=True)

# Convert numeric columns safely
numeric_convert = ['normalized losses', 'bore', 'stroke', 'horsepower', 'peak-rpm', 'price']
for col in numeric_convert:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop rows without target
df.dropna(subset=['price'], inplace=True)

# Drop columns with too many missing values (>40%)
missing_ratio = df.isnull().mean()
df = df.drop(columns=missing_ratio[missing_ratio > 0.4].index)

# Fill remaining NaN values
df.fillna(df.median(numeric_only=True), inplace=True)

# Define target + features
target = "price"
features = df.columns.tolist()
features.remove(target)

# Split categorical & numeric
categorical_cols = df[features].select_dtypes(include='object').columns.tolist()
numeric_cols = df[features].select_dtypes(include=['int64', 'float64']).columns.tolist()

X = df[features]
y = df[target]

# Preprocessor: OneHotEncode categorical
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
], remainder="passthrough")

# XGBoost pipeline
model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", XGBRegressor(
        random_state=42,
        n_estimators=250,
        learning_rate=0.08,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        verbosity=0
    ))
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
print("🚀 Training XGBoost model...")
model_pipeline.fit(X_train, y_train)

# Evaluate
y_pred = model_pipeline.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\n✅ Model Evaluation Complete")
print(f"R² Score: {r2:.4f} ({r2*100:.2f}%)")
print(f"Mean Absolute Error (MAE): ₹{mae:.2f}")

# Unique values for dropdowns
unique_values = {col: sorted(df[col].dropna().unique().tolist()) for col in categorical_cols}

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model_pipeline, f)

# Save metadata
meta = {
    "categorical": categorical_cols,
    "numerical": numeric_cols,
    "unique_values": unique_values,
    "accuracy": round(r2 * 100, 2),
    "mae": round(mae, 2)
}
with open("meta.pkl", "wb") as f:
    pickle.dump(meta, f)

print("\n💾 Model + Metadata saved: model.pkl, meta.pkl")
