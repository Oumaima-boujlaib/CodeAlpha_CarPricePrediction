import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

# Load dataset
df = pd.read_csv("car data.csv")


# Feature Engineering

df['Car_Age'] = 2026 - df['Year']
df['Km_per_year'] = df['Driven_kms'] / (df['Car_Age'] + 1)

# Drop useless columns
df = df.drop(['Car_Name', 'Year'], axis=1)


# Encoding

df = pd.get_dummies(df, drop_first=True)


# Split data

X = df.drop('Selling_Price', axis=1)
y = np.log1p(df['Selling_Price'])   # 🔥 log transformation

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Model (better than RF)

model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)


# Predictions

y_pred = model.predict(X_test)

# back to real values
y_pred = np.expm1(y_pred)
y_test = np.expm1(y_test)


# Evaluation

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Save model + columns

pickle.dump(model, open("models/model.pkl", "wb"))
pickle.dump(X.columns, open("models/model_columns.pkl", "wb"))