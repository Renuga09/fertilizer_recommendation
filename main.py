import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ================== STEP 1: Load Dataset ==================
df = pd.read_csv(r"C:\Users\renug\OneDrive\Desktop\Fertilzer_Project\fertilizer_prediction.csv")

# Clean data
df = df.dropna()

# ================== STEP 2: Encode Categorical Columns ==================
le_soil = LabelEncoder()
le_crop = LabelEncoder()
le_fert = LabelEncoder()

df['Soil Type'] = le_soil.fit_transform(df['Soil Type'])
df['Crop Type'] = le_crop.fit_transform(df['Crop Type'])
df['Fertilizer Name'] = le_fert.fit_transform(df['Fertilizer Name'])

# ================== STEP 3: Split Input & Output ==================
X = df.drop('Fertilizer Name', axis=1)
y = df['Fertilizer Name']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================== STEP 4: Train Model ==================
model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model Training Completed ✅")

# ================== STEP 5: Safe User Input Functions ==================
def input_float(prompt):
    while True:
        try:
            value = float(input(prompt))
            return value
        except ValueError:
            print("⚠️ Please enter a valid number!")

def input_category(prompt, options):
    options_lower = [o.lower() for o in options]
    while True:
        value = input(prompt).strip()
        if value.lower() in options_lower:
            return options[options_lower.index(value.lower())]
        else:
            print(f"⚠️ Invalid option! Choose from {options}")

# ================== STEP 6: Get User Input ==================
# Get dataset options dynamically
soil_options = df['Soil Type'].unique().tolist()
crop_options = df['Crop Type'].unique().tolist()

# For user-friendly prompt, get original names before LabelEncoder
soil_names = le_soil.inverse_transform(soil_options)
crop_names = le_crop.inverse_transform(crop_options)

print("\n--- Enter Soil & Crop Details ---")
import streamlit as st

temp = st.number_input("Enter Temperature (°C)", value=30)
hum = st.number_input("Enter Humidity (%)", value=60)
moist = st.number_input("Enter Soil Moisture (%)", value=40)
N = st.number_input("Enter Nitrogen (N)", value=45)
P = st.number_input("Enter Phosphorus (P)", value=65)
K = st.number_input("Enter Potassium (K)", value=78)
soil = st.selectbox("Select Soil Type", ["Loamy", "Sandy", "Clay"])
crop = st.selectbox("Select Crop Type", ["Rice", "Maize", "Wheat"])


# ================== STEP 7: Encode User Input ==================
soil_encoded = le_soil.transform([soil])[0]
crop_encoded = le_crop.transform([crop])[0]

sample = [[temp, hum, moist, soil_encoded, crop_encoded, N, P, K]]

# ================== STEP 8: Prediction ==================
pred = model.predict(sample)
fertilizer = le_fert.inverse_transform(pred)[0]

# ================== STEP 9: Extra Info ==================
def extra_info(N):
    if N < 50:
        return "50 kg per acre", "Morning", "Moderate", "Avoid over watering"
    else:
        return "30 kg per acre", "Evening", "Low", "Water normally"

qty, time, water, tip = extra_info(N)

# ================== STEP 10: Output ==================
print("\n====== Recommendation Result ======")
print("Recommended Fertilizer:", fertilizer)
print("Quantity:", qty)
print("Best Time:", time)
print("Watering:", water)
print("Tip:", tip)
