# ==============================================
# HOUSE PRICE PREDICTION USING MACHINE LEARNING
# ==============================================

# Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==============================================
# Load Dataset
# ==============================================

df = pd.read_csv("kc_house_data.csv")

print("First Five Records")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe())

# ==============================================
# Data Cleaning
# ==============================================

df = df.drop(["id", "date"], axis=1)

print("\nColumns after cleaning")
print(df.columns)

# ==============================================
# Exploratory Data Analysis
# ==============================================

plt.figure(figsize=(8,6))
sns.histplot(df["price"], bins=50, kde=True)
plt.title("House Price Distribution")
plt.show()

plt.figure(figsize=(15,12))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

plt.figure(figsize=(8,6))
sns.scatterplot(x="sqft_living", y="price", data=df)
plt.title("Living Area vs Price")
plt.show()

plt.figure(figsize=(8,6))
sns.scatterplot(x="bedrooms", y="price", data=df)
plt.title("Bedrooms vs Price")
plt.show()

plt.figure(figsize=(8,6))
sns.boxplot(x=df["grade"])
plt.title("Grade Distribution")
plt.show()

# ==============================================
# Feature Selection
# ==============================================

X = df.drop("price", axis=1)

y = df["price"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# ==============================================
# Train Test Split
# ==============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", X_train.shape)
print("Testing Samples:", X_test.shape)

# ==============================================
# Linear Regression
# ==============================================

lr = LinearRegression()

lr.fit(X_train, y_train)

lr_prediction = lr.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_prediction)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_prediction))
lr_r2 = r2_score(y_test, lr_prediction)

print("\n========== Linear Regression ==========")
print("MAE :", lr_mae)
print("RMSE:", lr_rmse)
print("R2 Score:", lr_r2)

# ==============================================
# Random Forest
# ==============================================

rf = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

rf_prediction = rf.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_prediction)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_prediction))
rf_r2 = r2_score(y_test, rf_prediction)

print("\n========== Random Forest ==========")
print("MAE :", rf_mae)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)

# ==============================================
# Gradient Boosting
# ==============================================

gb = GradientBoostingRegressor(
    random_state=42
)

gb.fit(X_train, y_train)

gb_prediction = gb.predict(X_test)

gb_mae = mean_absolute_error(y_test, gb_prediction)
gb_rmse = np.sqrt(mean_squared_error(y_test, gb_prediction))
gb_r2 = r2_score(y_test, gb_prediction)

print("\n========== Gradient Boosting ==========")
print("MAE :", gb_mae)
print("RMSE:", gb_rmse)
print("R2 Score:", gb_r2)

# ==============================================
# Model Comparison
# ==============================================

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "MAE": [
        lr_mae,
        rf_mae,
        gb_mae
    ],
    "RMSE": [
        lr_rmse,
        rf_rmse,
        gb_rmse
    ],
    "R2 Score": [
        lr_r2,
        rf_r2,
        gb_r2
    ]
})

print("\n===================================")
print("Model Comparison")
print("===================================")
print(results)

# ==============================================
# Best Model
# ==============================================

best_model = results.sort_values(
    by="R2 Score",
    ascending=False
)

print("\nBest Model")
print(best_model)

# ==============================================
# Save Best Model
# ==============================================

joblib.dump(gb, "house_price_prediction_model.pkl")

print("\nModel Saved Successfully")

# ==============================================
# Feature Importance
# ==============================================

importance = gb.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(feature_importance)

plt.figure(figsize=(10,8))
sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")
plt.show()

# ==============================================
# Predict New House Price
# ==============================================

sample_house = pd.DataFrame({
    "bedrooms":[3],
    "bathrooms":[2],
    "sqft_living":[1800],
    "sqft_lot":[5000],
    "floors":[1],
    "waterfront":[0],
    "view":[0],
    "condition":[3],
    "grade":[7],
    "sqft_above":[1800],
    "sqft_basement":[0],
    "yr_built":[1995],
    "yr_renovated":[0],
    "zipcode":[98001],
    "lat":[47.5],
    "long":[-122.2],
    "sqft_living15":[1700],
    "sqft_lot15":[5000]
})

predicted_price = gb.predict(sample_house)

print("\n===================================")
print("Predicted House Price")
print("===================================")
print("$", round(predicted_price[0],2))

# ==============================================
# Actual vs Predicted Plot
# ==============================================

plt.figure(figsize=(8,6))
plt.scatter(y_test, gb_prediction)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Price")
plt.show()

# ==============================================
# Residual Plot
# ==============================================

residuals = y_test - gb_prediction

plt.figure(figsize=(8,6))
sns.histplot(residuals, bins=40, kde=True)
plt.title("Residual Distribution")
plt.show()

print("\nProject Completed Successfully")
