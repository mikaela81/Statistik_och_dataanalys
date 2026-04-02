
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

# Läser in data
df = pd.read_csv("car_price_dataset.csv", sep=";")

# Delar här upp X och y
X = df.drop("Price", axis=1)
y = df["Price"]


X = pd.get_dummies(X, drop_first=True)

# Delar upp datan till 80% träningsdata och 20% testdata
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Tränar in linjär regressionsmodell på träningsdatan
lr = LinearRegression()
lr.fit(X_train, y_train)


y_pred = lr.predict(X_test)

# Beräknar RMSE
rmse = root_mean_squared_error(y_test, y_pred)

# Diagram
fig_model, ax_model = plt.subplots()
ax_model.set_title("Linear Regression Model")
ax_model.scatter(y_test, y_pred, label = "Data")
ax_model.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r', label = 'Predictions')
ax_model.set_xlabel("Faktiskt pris")
ax_model.set_ylabel("Predikterat pris")
ax_model.legend()

# Streamlit
st.sidebar.title("Welcome")
car = st.sidebar.radio("Go too", ["Home", "Data and Modelling", "Predict price"])

# Home
if car == "Home":
    st.title("Prediction - Car prize")

    st.write("""
            This application uses machine learning to predict the price of a car.
            The dependent variable is **Price**.
    """)


    st.write(""" 
             This application uses machine learning to predict car prices. 
             It loads data from a CSV file, trains a model, and evaluates its performance using RMSE. 
             The user can then input car specifications to receive a predicted price, with Price serving as the dependent variable.
     """)

# Diagram
elif car == "Data and Modelling":
    st.title("Data and Machine learing modelling")

    if st.checkbox("Show data"):
        st.dataframe(df)

    st.subheader("Show the model")
    st.write(f"RMSE: {rmse:.2f}")

    st.subheader("Diagram")
    st.pyplot(fig_model)


# Prediktera pris
elif car == "Predict price":
    st.title("Predict car price")

    brand = st.selectbox("Brand", sorted(df["Brand"].unique()))
    model_name = st.selectbox("Model", sorted(df["Model"].unique()))
    year = st.number_input("Year", min_value=int(df["Year"].min()), max_value=int(df["Year"].max()), value=int(df["Year"].median()))
    engine_size = st.number_input("Engine Size", min_value=float(df["Engine_Size"].min()), max_value=float(df["Engine_Size"].max()), value=float(df["Engine_Size"].median()))
    fuel_type = st.selectbox("Fuel Type", sorted(df["Fuel_Type"].unique()))
    transmission = st.selectbox("Transmission", sorted(df["Transmission"].unique()))
    mileage = st.number_input("Mileage", min_value=int(df["Mileage"].min()), max_value=int(df["Mileage"].max()), value=int(df["Mileage"].median()))
    doors = st.number_input("Doors", min_value=int(df["Doors"].min()), max_value=int(df["Doors"].max()), value=int(df["Doors"].median()))
    owner_count = st.number_input("Owner Count", min_value=int(df["Owner_Count"].min()), max_value=int(df["Owner_Count"].max()), value=int(df["Owner_Count"].median()))


    # Skapa en DataFrame av användarens inmatning
    user_input = pd.DataFrame({
        "Brand": [brand],
        "Model": [model_name],
        "Year": [year],
        "Engine_Size": [engine_size],
        "Fuel_Type": [fuel_type],
        "Transmission": [transmission],
        "Mileage": [mileage],
        "Doors": [doors],
        "Owner_Count": [owner_count]
    })

 # hanterar kategoriska variabler på samma sätt som vid träning (dummy-variabler)
    user_input = pd.get_dummies(user_input)
    user_input = user_input.reindex(columns=X.columns, fill_value=0)

    if st.button("Visa prediktion"):
        prediction = lr.predict(user_input)
        st.success(f"Predikterat pris: {prediction[0]:.0f}")