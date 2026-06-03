import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

def load_data():
    df = pd.read_csv("carprice.csv.xls")

    # Select required columns
    df = df[['fuel-type','engine-location','engine-type',
             'horsepower','peak-rpm','city-mpg',
             'highway-mpg','price']]
    df.replace('?', np.nan, inplace=True)
    df.dropna(inplace=True)
    df['horsepower'] = df['horsepower'].astype(float)
    df['peak-rpm'] = df['peak-rpm'].astype(float)

        # Encode categorical features
    df['fuel-type'] = df['fuel-type'].map({'gas':0, 'diesel':1})
    df['engine-location'] = df['engine-location'].map({'front':0, 'rear':1})

        # Engine-type encoding
    df['engine-type'] = df['engine-type'].astype('category').cat.codes

    return df
df = load_data()
X = df.drop('price', axis=1)
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = LinearRegression()
model.fit(X_train, y_train)
st.title("Car Price Prediction Dashboard")
st.subheader(" Dataset Preview")
st.write(df.head())
st.subheader(" Feature Importance")
fig1 = plt.figure()
plt.barh(X.columns, model.coef_)
plt.title("Feature Impact on Price")
st.pyplot(fig1)
st.subheader("🧾 Enter Car Details")

fuel = st.selectbox("Fuel Type", ["gas", "diesel"])
engine_loc = st.selectbox("Engine Location", ["front", "rear"])
engine_type = st.selectbox("Engine Type", list(df['engine-type'].unique()))

horsepower = st.slider("Horsepower", 50, 300, 100)
peak_rpm = st.slider("Peak RPM", 4000, 7000, 5000)
city_mpg = st.slider("City MPG", 10, 50, 25)
highway_mpg = st.slider("Highway MPG", 10, 60, 30)
fuel_val = 0 if fuel == "gas" else 1
engine_loc_val = 0 if engine_loc == "front" else 1
if st.button("Predict Price"):

    input_data = np.array([[fuel_val, engine_loc_val, engine_type,
                            horsepower, peak_rpm,
                            city_mpg, highway_mpg]])

    prediction = model.predict(input_data)[0]

    st.success(f"  Estimated Car Price: ${prediction:.2f}")

    st.subheader("  Price Visualization")

    fig2 = plt.figure()
    plt.bar(["Predicted Price"], [prediction])
    plt.title("Predicted Price")
    st.pyplot(fig2)
    st.subheader("  Insights")

    if horsepower > 150:
        st.info("Higher horsepower increases price")

    if city_mpg < 20:
        st.warning("Low fuel efficiency may reduce value")

    if engine_loc == "rear":
        st.info("Rear engine cars are often premium")


