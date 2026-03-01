# multiple_house_price_prediction.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# --------- Step 1: Load data from Excel ---------
df = pd.read_excel("houseprice_dataset.xlsx")  # Change your excel file instead of this.
 
# --------- Step 2: Separate input and output ---------
X = df[['Area_sqft', 'Bedrooms', 'Age_years']]  # independent variables
y = df['Price_Lakhs']  # dependent variable

# --------- Step 3: Train the model ---------
model = LinearRegression()
model.fit(X, y)

# --------- Step 4: Plot Actual vs Predicted ---------
y_pred = model.predict(X)

plt.scatter(y, y_pred, label='Predictions')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', label='Perfect Fit')
plt.xlabel("Actual Price (Lakhs)")
plt.ylabel("Predicted Price (Lakhs)")
plt.title("Multiple Linear Regression - House Price Prediction")
plt.legend()
plt.show()

# --------- Step 5: Take user input and predict ---------
print("------ House Price Prediction ------")
area = float(input("Enter the area of the house in sqft: "))
bedrooms = int(input("Enter the number of bedrooms: "))
age = float(input("Enter the age of the house in years: "))

predicted_price = model.predict([[area, bedrooms, age]])[0]

print(f"\nEstimated House Price for {area} sqft, {bedrooms} bedrooms, {age} years old = ₹{predicted_price:.2f} Lakhs")

# --------- Step 6: Plot with user's input point ---------
plt.scatter(y, y_pred, label='Training Data')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', label='Perfect Fit')
plt.scatter(predicted_price, predicted_price, color='red', s=200, marker='*', 
            label='Your Input Point', edgecolors='black', linewidths=2)
plt.xlabel("Actual Price (Lakhs)")
plt.ylabel("Predicted Price (Lakhs)")
plt.title("Predicted Price Visualization")
plt.legend()
plt.show()