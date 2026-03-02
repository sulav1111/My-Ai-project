import pandas as pd

df = pd.read_csv("train.csv")

print("--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum())

# Fill missing numerical values with median
df.fillna(df.median(numeric_only=True), inplace=True)

# Fill missing categorical values with "None"
df.fillna("None", inplace=True)

print("\n--- After Filling Missing Values ---")
print(df.isnull().sum())

# Encode categorical features using One-Hot Encoding
df = pd.get_dummies(df, drop_first=True)

print("\n--- Dataset After Encoding ---")
print(df.head())
print("\n--- Shape After Encoding ---")
print(df.shape)

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
scaled = scaler.fit_transform(df.select_dtypes(include=['int64','float64']))

print("\n--- First 5 Rows After Normalization ---")
print(scaled[:5])

from sklearn.model_selection import train_test_split

X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n--- Train/Test Split Shapes ---")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import pandas as pd

# Define the model
rf = RandomForestRegressor(random_state=42)

# Define hyper-parameter grid
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

# Grid Search with Cross-Validation
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid,
                           cv=3, n_jobs=-1, scoring='neg_root_mean_squared_error')

grid_search.fit(X_train, y_train)

# Best model
best_rf = grid_search.best_estimator_

# Predictions
y_pred = best_rf.predict(X_test)

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Random Forest Performance ---")
print("Best Parameters:", grid_search.best_params_)
print("RMSE:", rmse)
print("R²:", r2)

# Feature Importance
importances = best_rf.feature_importances_
indices = np.argsort(importances)[::-1]

print("\n--- Top 10 Important Features ---")
for i in range(10):
    print(f"{X_train.columns[indices[i]]}: {importances[indices[i]]:.4f}")



import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Values of n_estimators to test
n_estimators_range = [1, 2, 5, 10, 20, 50, 100, 200]

scores = []

for n in n_estimators_range:
    rf = RandomForestRegressor(n_estimators=n, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    scores.append(r2_score(y_test, y_pred))  # Using R² as accuracy measure

# Plot the results
plt.figure(figsize=(8,6))
plt.plot(n_estimators_range, scores, marker='o', linestyle='-', color='blue')
plt.title("Hyper-parameter Tuning Process for n_estimators")
plt.xlabel("Number of Trees (n_estimators)")
plt.ylabel("Model Accuracy (R²)")
plt.grid(True)
plt.show()



import numpy as np
import matplotlib.pyplot as plt

# Plot original SalePrice distribution
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.hist(y, bins=50, color='skyblue', edgecolor='black')
plt.title("Original SalePrice Distribution")
plt.xlabel("SalePrice")
plt.ylabel("Frequency")

# Apply log transformation
y_log = np.log1p(y)  # log(1 + SalePrice)

# Plot transformed SalePrice distribution
plt.subplot(1,2,2)
plt.hist(y_log, bins=50, color='lightgreen', edgecolor='black')
plt.title("Log-Transformed SalePrice Distribution")
plt.xlabel("Log(SalePrice)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()



from sklearn.linear_model import Ridge, Lasso

# Ridge Regression with tuned parameters
ridge = Ridge(alpha=10, solver='auto', max_iter=10000)
ridge.fit(X_train, y_train)

# Lasso Regression with tuned parameters
lasso = Lasso(alpha=0.001, max_iter=10000)
lasso.fit(X_train, y_train)

print("Ridge Regression Parameters:")
print("alpha=10, solver='auto', max_iter=10000")

print("\nLasso Regression Parameters:")
print("alpha=0.001, max_iter=10000")

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# Train Random Forest model
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

# Get predictions
y_pred = rf_model.predict(X_test)

# Prediction vs Actual scatter plot
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual SalePrice")
plt.ylabel("Predicted SalePrice")
plt.title("Prediction vs Actual SalePrice")
plt.show()

# Residual plot
residuals = y_test - y_pred
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_pred, y=residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel("Predicted SalePrice")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residual Plot")
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Train Random Forest model (if not already trained)
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

# Get feature importances
importances = rf_model.feature_importances_
features = X_train.columns

# Create DataFrame for sorting
feat_importances = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

# Plot top 15 features
plt.figure(figsize=(10,6))
sns.barplot(x='Importance', y='Feature', data=feat_importances.head(15), palette='viridis')
plt.title("Top 15 Feature Importances - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()

from sklearn.linear_model import LinearRegression





import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=10, max_iter=10000),
    "Lasso Regression": Lasso(alpha=0.001, max_iter=10000),
    "Random Forest (Default)": RandomForestRegressor(n_estimators=100, random_state=42),
    "Random Forest (Optimized)": RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results.append([name, rmse, mae, r2])

# Print neatly
print("Model\t\t\tRMSE\t\tMAE\t\tR²")
for r in results:
    print(f"{r[0]:25s} {r[1]:.2f}\t {r[2]:.2f}\t {r[3]:.3f}")
