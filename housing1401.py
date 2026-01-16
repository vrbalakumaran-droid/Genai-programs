import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

# Load the dataset

# Assumes 'housing_data.csv' has columns: 'sqft' and 'price'
data = pd.read_csv('housing_data.csv')


# Use all features for prediction
X = data[['sqft', 'is_water_available', 'is_school_nearby']]
y = data['price']


# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Feature scaling for X
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

# Scale the target variable
y_train = y_train.values.reshape(-1, 1)
y_test = y_test.values.reshape(-1, 1)
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train).ravel()
y_test_scaled = scaler_y.transform(y_test).ravel()


# Define and train the MLPRegressor with ReLU activation
mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu', max_iter=2000, random_state=42)
mlp.fit(X_train_scaled, y_train_scaled)
print("Training completed successfully.")


# Ask user for prediction inputs
sqft_input = float(input("Enter the square footage for prediction: "))
water_input = input("Is water available? (yes/no): ").strip().lower()
school_input = input("Is school nearby? (yes/no): ").strip().lower()

# Convert yes/no to 1/0
water_val = 1 if water_input == 'yes' else 0
school_val = 1 if school_input == 'yes' else 0

# Prepare features and predict
user_features = scaler_X.transform([[sqft_input, water_val, school_val]])
predicted_price_scaled = mlp.predict(user_features)
predicted_price = scaler_y.inverse_transform(predicted_price_scaled.reshape(-1, 1))

print(f"Predicted price for a house with {sqft_input} sqft, water_available={water_val}, is_school_nearby={school_val}: {predicted_price[0][0]:.2f}")
