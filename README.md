# MACHINE LEARNING FOR ROTATING MACHINE VIBRATION PREDICTION
# ===============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------
# Step 1: Generate synthetic data
# -------------------------------
np.random.seed(42)
n_samples = 500

rpm = np.random.uniform(1000, 6000, n_samples)               # Rotational speed
imbalance_mass = np.random.uniform(1, 20, n_samples)         # grams
bearing_stiffness = np.random.uniform(1e4, 1e5, n_samples)   # N/mm
temperature = np.random.uniform(25, 80, n_samples)           # °C
damping_ratio = np.random.uniform(0.01, 0.2, n_samples)      # dimensionless

# Physical-like synthetic relation (arbitrary constants)
k1, k2, k3, k4 = 0.08, 0.25, 0.03, -2.5
noise = np.random.normal(0, 0.5, n_samples)

vibration_rms = (k1 * (rpm / bearing_stiffness) * 1e3 +
                 k2 * imbalance_mass +
                 k3 * temperature +
                 k4 * damping_ratio + noise)

# Build DataFrame
data = pd.DataFrame({
    'rpm': rpm,
    'imbalance_mass': imbalance_mass,
    'bearing_stiffness': bearing_stiffness,
    'temperature': temperature,
    'damping_ratio': damping_ratio,
    'vibration_rms': vibration_rms
})

# -------------------------------
# Step 2: Split into train/test
# -------------------------------
X = data[['rpm', 'imbalance_mass', 'bearing_stiffness', 'temperature', 'damping_ratio']]
y = data['vibration_rms']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# Step 3: Train regression models
# -------------------------------
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

rf_reg = RandomForestRegressor(n_estimators=150, random_state=42)
rf_reg.fit(X_train, y_train)

# -------------------------------
# Step 4: Evaluate performance
# -------------------------------
def evaluate(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"\n{name} Results:")
    print(f"MAE  = {mae:.3f}")
    print(f"RMSE = {rmse:.3f}")
    print(f"R²   = {r2:.3f}")
    return y_pred

y_pred_lin = evaluate(lin_reg, X_test, y_test, "Linear Regression")
y_pred_rf  = evaluate(rf_reg, X_test, y_test, "Random Forest")

# -------------------------------
# Step 5: Plot predicted vs actual
# -------------------------------
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred_rf, color='blue', alpha=0.6, label='Random Forest')
plt.scatter(y_test, y_pred_lin, color='red', alpha=0.6, label='Linear Regression')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
plt.xlabel("Actual Vibration RMS (mm/s)")
plt.ylabel("Predicted Vibration RMS (mm/s)")
plt.title("Predicted vs Actual Vibration Levels")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# Step 6: Feature importance (RF)
# -------------------------------
importances = rf_reg.feature_importances_
for name, imp in zip(X.columns, importances):
    print(f"{name}: {imp:.3f}")

plt.figure(figsize=(6,4))
plt.bar(X.columns, importances)
plt.title("Feature Importance (Random Forest)")
plt.ylabel("Importance")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
