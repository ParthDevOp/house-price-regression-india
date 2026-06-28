import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error


df  = pd.read_csv('house_price_data.csv')


# check dataset 

print(df.shape)
print(df.columns)
print(df.head())
print(df.isnull().sum())


# pattern print 

x = df.drop(['Price'], axis=1)
y = df['Price'] 

print("Feature matrix shape:", x.shape)
print("Target vector shape:", y.shape)

# Split the data into training and testing sets

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

print("Training set:", x_train.shape)
print("Testing set:", x_test.shape)

# scale Features 

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print("Scaled training set:", x_train_scaled.shape)
print("Scaled testing set:", x_test_scaled.shape)
print("First scaled house features:", x_train_scaled[0])


# train the model

model = LinearRegression()
model.fit(x_train_scaled, y_train)

print("Model Trained Successfully")
print("number of features :", model.n_features_in_)
print("Model Coefficients:", model.coef_.shape)

# test & Evaluate 

y_pred = model.predict(x_test_scaled)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mse = mean_squared_error(y_test, y_pred)

print("=============Model Evaluation Metrics================")
print(f"R-squared score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MSE: {mse:,.0f}")
print()
print("First 5 Predictions:", y_pred[:5])
print("First 5 Actual Values:", y_test.values[:5])


# visuals 

plt.figure(figsize=(10,6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title('Linear Regression: Actual vs Predicted Prices')
plt.tight_layout()
plt.savefig('actual_vs_predicted_prices.png')
plt.show()

print("Visualization saved as 'actual_vs_predicted_prices.png'")

