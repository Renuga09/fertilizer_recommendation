import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import streamlit as st

# ================== STEP 1: Load Dataset ==================
df = pd.read_csv(r"C:\Users\renug\OneDrive\Desktop\Fertilzer_Project\fertilizer_prediction.csv")
df = df.dropna()

# ================== STEP 2: Encode Categorical Columns ==================
le_soil = LabelEncoder()
le_crop = LabelEncoder()
le_fert = LabelEncoder()

df['Soil Type'] = le_soil.fit_transform(df['Soil Type'])
df['Crop Type'] = le_crop.fit_transform(df['Crop Type'])
df['Fertilizer Name'] = le_fert.fit_transform(df['Fertilizer Name'])

# ================== STEP 3: Train Model ==================
X = df.drop('Fertilizer Name', axis=1)
y = df['Fertilizer Name']

model = RandomForestClassifier()
model.fit(X, y)

# ================== STEP 4: Streamlit App ==================
st.title("🌱 Fertilizer Recommendation System")

st.write("Enter the soil and crop details below:")

# ================== User Input ==================
temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0)
hum = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
moist = st.number_input("Soil Moisture (%)", min_value=0.0, max_value=100.0, value=50.0)

# Soil & Crop options from dataset
soil_options = le_soil.inverse_transform(df['Soil Type'].unique())
crop_options = le_crop.inverse_transform(df['Crop Type'].unique())

soil = st.selectbox("Soil Type", options=soil_options)
crop = st.selectbox("Crop Type", options=crop_options)

N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=50.0)
P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=50.0)
K = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=50.0)

# ================== Prediction ==================
if st.button("Predict Fertilizer"):
    # Encode categorical input
    soil_encoded = le_soil.transform([soil])[0]
    crop_encoded = le_crop.transform([crop])[0]

    sample = [[temp, hum, moist, soil_encoded, crop_encoded, N, P, K]]
    pred = model.predict(sample)
    fertilizer = le_fert.inverse_transform(pred)[0]

    # Extra Info
    if N < 50:
        qty, time, water, tip = "50 kg per acre", "Morning", "Moderate", "Avoid over watering"
    else:
        qty, time, water, tip = "30 kg per acre", "Evening", "Low", "Water normally"

    # Display Result
    st.subheader("✅ Recommendation Result")
    st.write("**Recommended Fertilizer:**", fertilizer)
    st.write("**Quantity:**", qty)
    st.write("**Best Time:**", time)
    st.write("**Watering:**", water)
    st.write("**Tip:**", tip)
