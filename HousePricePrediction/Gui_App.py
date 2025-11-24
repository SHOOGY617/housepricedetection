import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime

# ==========================================
# 1. BACKEND: TRAIN THE MODEL (KING COUNTY DATA)
# ==========================================
def train_model():
    try:
        # Load the REAL dataset (King County)
        df = pd.read_csv("House Price Prediction Dataset.csv")
    except FileNotFoundError:
        messagebox.showerror("Error", "Dataset 'kc_house_data.csv' not found!\nPlease download it from Kaggle and put it in this folder.")
        return None, None, None

    # --- FEATURE ENGINEERING ---
    # 1. Create House Age
    # The dataset has 'yr_built'. We convert this to Age.
    current_year = datetime.now().year
    df['house_age'] = current_year - df['yr_built']

    # 2. Map Categorical Text to Numbers (if any needed)
    # The KC dataset is mostly numbers, but let's ensure consistency.
    # We will use: sqft_living, bedrooms, bathrooms, floors, house_age, condition, waterfront
    
    # Select specific columns we want the AI to learn from
    # Note: 'zipcode' is good but complex for a simple GUI. We will use 'waterfront' as the location proxy.
    features = ['sqft_living', 'bedrooms', 'bathrooms', 'floors', 'house_age', 'condition', 'waterfront']
    target = 'price'

    X = df[features]
    y = df[target]

    # --- PREPROCESSING ---
    # We only need to Scale the numbers. 
    # (Condition and Waterfront are already numbers in this dataset, but scaling them is fine/good practice)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Convert back to DataFrame for easy handling
    X_final = pd.DataFrame(X_scaled, columns=features)

    # --- TRAINING ---
    # Random Forest is perfect for this complex real-world data
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_final, y)
    
    return model, scaler, features

# Initialize System
print("--------------------------------------------------")
print("Loading King County Real Estate Data...")
print("Training Random Forest Model (This might take 5-10 seconds)...")
model, scaler, feature_cols = train_model()
print("Model Trained & Ready!")
print("--------------------------------------------------")

# ==========================================
# 2. FRONTEND: GUI LOGIC
# ==========================================

def on_predict():
    if model is None:
        messagebox.showerror("Error", "Model not loaded. Check dataset.")
        return

    try:
        # 1. Get Inputs from GUI
        area = float(entry_area.get())
        bedrooms = int(entry_bed.get())
        bathrooms = float(entry_bath.get()) # Baths can be 2.5
        floors = float(entry_floors.get())
        age = int(entry_age.get())
        
        # Map Dropdowns to the Dataset's Numerical Format
        
        # Condition Mapping (KC Dataset uses 1-5 scale)
        condition_map = {'Poor': 1, 'Fair': 2, 'Average': 3, 'Good': 4, 'Excellent': 5}
        cond_val = condition_map[combo_condition.get()]

        # Waterfront Mapping (KC Dataset uses 0 or 1)
        waterfront_map = {'No': 0, 'Yes': 1}
        water_val = waterfront_map[combo_waterfront.get()]

        # 2. Create Dataframe for Prediction
        # MUST be in the exact same order as training: 
        # ['sqft_living', 'bedrooms', 'bathrooms', 'floors', 'house_age', 'condition', 'waterfront']
        user_input = pd.DataFrame({
            'sqft_living': [area],
            'bedrooms': [bedrooms],
            'bathrooms': [bathrooms],
            'floors': [floors],
            'house_age': [age],
            'condition': [cond_val],
            'waterfront': [water_val]
        })

        # 3. Scale the input (using the same scaler as training)
        input_scaled = scaler.transform(user_input)
        
        # 4. Predict
        predicted_price = model.predict(input_scaled)[0]
        
        # 5. Display Result
        lbl_result_val.config(text=f"$ {predicted_price:,.2f}", fg="#27ae60")
    
    except ValueError:
        messagebox.showwarning("Input Error", "Please check your inputs. Ensure numbers are valid.")
    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {e}")

def on_clear():
    entry_area.delete(0, tk.END)
    entry_bed.delete(0, tk.END)
    entry_bath.delete(0, tk.END)
    entry_floors.delete(0, tk.END)
    entry_age.delete(0, tk.END)
    combo_condition.set('Average')
    combo_waterfront.set('No')
    lbl_result_val.config(text="$ 0.00", fg="#7f8c8d")

# ==========================================
# 3. BUILD THE MODERN UI
# ==========================================
root = tk.Tk()
root.title("King County Housing AI | Group 4")
root.geometry("500x780")
root.configure(bg="#f0f2f5")

# -- STYLES --
style = ttk.Style()
style.theme_use('clam')
style.configure("TLabel", background="#f0f2f5", font=("Segoe UI", 10))
style.configure("TButton", font=("Segoe UI", 11, "bold"))

# -- HEADER --
header_frame = tk.Frame(root, bg="#2c3e50", height=90)
header_frame.pack(fill='x')
tk.Label(header_frame, text="🏙️ Real Estate Price AI", font=("Segoe UI", 22, "bold"), bg="#2c3e50", fg="white").pack(pady=10)
tk.Label(header_frame, text="Powered by King County Data", font=("Segoe UI", 10, "italic"), bg="#2c3e50", fg="#bdc3c7").pack(pady=(0, 10))

# -- MAIN CONTENT --
main_frame = tk.Frame(root, bg="#f0f2f5", padx=25, pady=20)
main_frame.pack(expand=True, fill='both')

# Section 1: Specs
lbl_sec1 = tk.Label(main_frame, text="House Specifications", font=("Segoe UI", 12, "bold", "underline"), bg="#f0f2f5", fg="#34495e")
lbl_sec1.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 15))

def create_input(label, row):
    tk.Label(main_frame, text=label, bg="#f0f2f5", font=("Segoe UI", 10)).grid(row=row, column=0, sticky="w", pady=6)
    entry = ttk.Entry(main_frame, font=("Segoe UI", 10))
    entry.grid(row=row, column=1, sticky="ew", padx=10, pady=6)
    return entry

entry_area = create_input("Living Area (Sq. Ft.):", 1)
entry_bed = create_input("Bedrooms (e.g., 3):", 2)
entry_bath = create_input("Bathrooms (e.g., 2.5):", 3)
entry_floors = create_input("Floors (e.g., 1 or 2):", 4)
entry_age = create_input("House Age (Years):", 5)

# Section 2: Quality & View
lbl_sec2 = tk.Label(main_frame, text="Quality & View", font=("Segoe UI", 12, "bold", "underline"), bg="#f0f2f5", fg="#34495e")
lbl_sec2.grid(row=6, column=0, columnspan=2, sticky="w", pady=(25, 10))

def create_combo(label, values, default, row):
    tk.Label(main_frame, text=label, bg="#f0f2f5", font=("Segoe UI", 10)).grid(row=row, column=0, sticky="w", pady=6)
    combo = ttk.Combobox(main_frame, values=values, state="readonly", font=("Segoe UI", 10))
    combo.set(default)
    combo.grid(row=row, column=1, sticky="ew", padx=10, pady=6)
    return combo

combo_condition = create_combo("Condition:", ['Poor', 'Fair', 'Average', 'Good', 'Excellent'], 'Average', 7)
combo_waterfront = create_combo("Waterfront View?:", ['No', 'Yes'], 'No', 8)

# -- BUTTONS --
btn_frame = tk.Frame(main_frame, bg="#f0f2f5")
btn_frame.grid(row=10, column=0, columnspan=2, pady=35)

btn_predict = tk.Button(btn_frame, text="ESTIMATE VALUE", font=("Segoe UI", 12, "bold"), bg="#2980b9", fg="white", activebackground="#3498db", activeforeground="white", width=20, command=on_predict, relief="flat", padx=10, pady=8)
btn_predict.pack(side="left", padx=10)

btn_clear = tk.Button(btn_frame, text="Reset", font=("Segoe UI", 11), bg="#95a5a6", fg="white", width=10, command=on_clear, relief="flat", padx=10, pady=8)
btn_clear.pack(side="right", padx=10)

# -- RESULT DISPLAY --
result_frame = tk.Frame(root, bg="white", bd=1, relief="solid")
result_frame.pack(fill='x', side='bottom')

tk.Label(result_frame, text="Predicted Market Value (USD):", font=("Segoe UI", 12), bg="white", fg="#7f8c8d").pack(pady=(15, 5))
lbl_result_val = tk.Label(result_frame, text="$ 0.00", font=("Segoe UI", 26, "bold"), bg="white", fg="#7f8c8d")
lbl_result_val.pack(pady=(0, 20))

# Column Config
main_frame.columnconfigure(1, weight=1)

root.mainloop()