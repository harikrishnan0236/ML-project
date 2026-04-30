# # import streamlit as st
# # import numpy as np
# # import pickle

# # # Load models
# # dt_model = pickle.load(open("dt_model.pkl", "rb"))
# # rf_model = pickle.load(open("rf_model.pkl", "rb"))

# # st.title("🌱 Smart Agriculture System")
# # st.write("Crop Recommendation using Machine Learning")

# # # User Inputs
# # N = st.number_input("Nitrogen (N)", 0, 140)
# # P = st.number_input("Phosphorus (P)", 0, 145)
# # K = st.number_input("Potassium (K)", 0, 205)
# # temperature = st.number_input("Temperature (°C)", 0.0, 50.0)
# # humidity = st.number_input("Humidity (%)", 0.0, 100.0)
# # ph = st.number_input("Soil pH", 0.0, 14.0)
# # rainfall = st.number_input("Rainfall (mm)", 0.0, 300.0)

# # input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

# # # Prediction
# # if st.button("Predict Crop"):
# #     dt_prediction = dt_model.predict(input_data)[0]
# #     rf_prediction = rf_model.predict(input_data)[0]

# #     st.subheader("🌾 Recommended Crops:")
# #     st.write(f"Decision Tree: **{dt_prediction}**")
# #     st.write(f"Random Forest: **{rf_prediction}**")



import streamlit as st
import numpy as np
import pickle
import requests
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Smart Agriculture AI", layout="wide")

# ---------------- BACKGROUND IMAGE ----------------
page_bg = """
<style>
.stApp {
    background-image: url("https://images.unsplash.com/photo-1500595046743-cd271d694d30");
    background-size: cover;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------
dt_model = pickle.load(open("dt_model.pkl", "rb"))
rf_model = pickle.load(open("rf_model.pkl", "rb"))

# ---------------- TITLE ----------------
st.markdown("<h1 style='text-align:center;color:white;'>🌾 Smart Agriculture AI System</h1>", unsafe_allow_html=True)

st.write("---")

# ---------------- WEATHER API ----------------
def get_weather(city):
    api_key = "699238c7aac36266bdcc283e32970f70"
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    response = requests.get(url).json()
    
    if response.get("main"):
        temp = response["main"]["temp"]
        humidity = response["main"]["humidity"]
        return temp, humidity
    else:
        return None, None

# ---------------- INPUT SECTION ----------------
st.sidebar.header("🌱 Input Parameters")

city = st.sidebar.text_input("Enter City for Weather")

if city:
    temp, humidity = get_weather(city)
    if temp:
        st.sidebar.success(f"🌡 Temperature: {temp}°C")
        st.sidebar.success(f"💧 Humidity: {humidity}%")
    else:
        st.sidebar.error("City not found")

N = st.sidebar.slider("Nitrogen", 0, 140, 50)
P = st.sidebar.slider("Phosphorus", 0, 145, 50)
K = st.sidebar.slider("Potassium", 0, 205, 50)
temperature = st.sidebar.slider("Temperature", 0.0, 50.0, 25.0)
humidity_val = st.sidebar.slider("Humidity", 0.0, 100.0, 60.0)
ph = st.sidebar.slider("pH Level", 0.0, 14.0, 6.5)
rainfall = st.sidebar.slider("Rainfall", 0.0, 300.0, 100.0)

input_data = np.array([[N, P, K, temperature, humidity_val, ph, rainfall]])

# ---------------- PREDICTION ----------------
col1, col2 = st.columns(2)

with col1:
    if st.button("🌿 Predict (Decision Tree)"):
        result = dt_model.predict(input_data)[0]
        st.success(f"Recommended Crop: {result}")

with col2:
    if st.button("🌾 Predict (Random Forest)"):
        result = rf_model.predict(input_data)[0]
        st.success(f"Recommended Crop: {result}")

st.write("---")

# ---------------- GRAPH SECTION ----------------
st.subheader("📊 Soil Parameter Visualization")

fig, ax = plt.subplots()
values = [N, P, K, ph]
labels = ["Nitrogen", "Phosphorus", "Potassium", "pH"]

sns.barplot(x=labels, y=values, ax=ax, palette="Greens")

st.pyplot(fig)

# ---------------- FOOTER ----------------
st.markdown("<p style='text-align:center;color:white;'>Made for Smart Agriculture Project 🚜</p>", unsafe_allow_html=True)



