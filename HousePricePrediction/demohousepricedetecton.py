import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime

# --- PART 1: LOAD AND TRAIN THE MODEL ---
print("Loading data and training model... please wait.")

# 1. Load Data
df = pd.read_csv("House Price Prediction Dataset1.csv")

# 2. Feature Engineering: House Age
current_year = datetime.now().year
df['HouseAge'] = current_year - df['YearBuilt']
df = df.drop(['Id', 'YearBuilt'], axis=1)

# 3. Define Columns
num_cols = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'HouseAge']
cat_cols = ['Location', 'Condition', 'Garage']

# 4. Preprocessing (Must keep scaler and encoder to use on new data later!)
scaler = MinMaxScaler()
scaler.fit(df[num_cols])
X_num = scaler.transform(df[num_cols])

encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
encoder.fit(df[cat_cols])
X_cat = encoder.transform(df[cat_cols])

# Combine processed data
X_num_df = pd.DataFrame(X_num, columns=num_cols)
X_cat_df = pd.DataFrame(X_cat, columns=encoder.get_feature_names_out(cat_cols))
X = pd.concat([X_num_df, X_cat_df], axis=1)
y = df['Price']

# 5. Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model trained successfully!\n")


# --- PART 2: USER INPUT LOOP ---

def predict_custom_house():
    print("\n--- ENTER HOUSE DETAILS ---")
    
    # 1. Get Inputs (We ask for the 5 main ones you wanted + the others needed by the model)
    try:
        area = float(input("Enter Area (in sqft, e.g., 2000): "))
        bedrooms = int(input("Enter Number of Bedrooms (e.g., 3): "))
        bathrooms = int(input("Enter Number of Bathrooms (e.g., 2): "))
        
        print("Available Locations: Downtown, Suburban, Urban, Rural")
        location = input("Enter Location: ")
        
        age = int(input("Enter House Age (e.g., 10): "))

        # Optional inputs (We set defaults if you just press Enter, or you can ask for them)
        floors_input = input("Enter Floors (1-3) [Press Enter for default 1]: ")
        floors = int(floors_input) if floors_input else 1
        
        print("Conditions: Excellent, Good, Fair, Poor")
        condition_input = input("Enter Condition [Press Enter for default 'Good']: ")
        condition = condition_input if condition_input else "Good"
        
        garage_input = input("Has Garage? (Yes/No) [Press Enter for default 'No']: ")
        garage = garage_input if garage_input else "No"

        # 2. Create DataFrame for Input
        user_data = pd.DataFrame({
            'Area': [area],
            'Bedrooms': [bedrooms],
            'Bathrooms': [bathrooms],
            'Floors': [floors],
            'HouseAge': [age],
            'Location': [location],
            'Condition': [condition],
            'Garage': [garage]
        })

        # 3. Preprocess Input (Using the SAME scaler/encoder from training)
        input_num_scaled = scaler.transform(user_data[num_cols])
        input_cat_encoded = encoder.transform(user_data[cat_cols])
        
        # Reconstruct DataFrame
        input_num_df = pd.DataFrame(input_num_scaled, columns=num_cols)
        input_cat_df = pd.DataFrame(input_cat_encoded, columns=encoder.get_feature_names_out(cat_cols))
        final_input = pd.concat([input_num_df, input_cat_df], axis=1)

        # 4. Predict
        predicted_price = model.predict(final_input)[0]
        
        print(f"\n--------------------------------")
        print(f"💰 ESTIMATED PRICE: ${predicted_price:,.2f}")
        print(f"--------------------------------\n")

    except Exception as e:
        print(f"Error: {e}. Please try again with valid numbers.")

# Run the loop
while True:
    predict_custom_house()
    cont = input("Do you want to predict another house? (y/n): ")
    if cont.lower() != 'y':
        break