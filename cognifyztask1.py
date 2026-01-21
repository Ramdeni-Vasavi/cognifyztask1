# 1. Import required libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score


# 2. Load the dataset

df = pd.read_csv("/Users/ramdenivasavi/Desktop/cognifyz/zomato.csv")


print("Dataset Loaded Successfully")
print(df.head())


# 3. Handle missing values
print("\nMissing Values Before Handling:")
print(df.isnull().sum())

df.fillna("Unknown", inplace=True)

print("\nMissing Values After Handling:")
print(df.isnull().sum())


# 4. Encode categorical columns
encoder = LabelEncoder()

categorical_columns = [
    'City',
    'Has Table booking',
    'Has Online delivery',
    'Is delivering now'
]

for col in categorical_columns:
    df[col] = encoder.fit_transform(df[col])

print("\nCategorical Encoding Completed")


# 5. Feature selection (X) and target (y)
X = df[
    ['Country Code', 'City', 'Latitude', 'Longitude',
     'Average Cost for two', 'Price range',
     'Has Table booking', 'Has Online delivery',
     'Is delivering now', 'Votes']
]

y = df['Aggregate rating']


# 6. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain-Test Split Completed")


# 7. Train Linear Regression model
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)


# 8. Train Decision Tree Regressor model
dt_model = DecisionTreeRegressor(random_state=42)
dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)


# 9. Evaluate models
print("\n----- Model Evaluation -----")

print("\nLinear Regression Results:")
print("Mean Squared Error:", mean_squared_error(y_test, lr_predictions))
print("R2 Score:", r2_score(y_test, lr_predictions))

print("\nDecision Tree Regression Results:")
print("Mean Squared Error:", mean_squared_error(y_test, dt_predictions))
print("R2 Score:", r2_score(y_test, dt_predictions))


# 10. Feature importance analysis
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': dt_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importance (Decision Tree Model):")
print(feature_importance)


# 11. Final Conclusion
print("\nTask 1 Completed Successfully")
print("Restaurant ratings prediction model built and evaluated.")
