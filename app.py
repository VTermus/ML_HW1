from pathlib import Path

import pickle
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).parent / "model.pickle"
DATA_PATH = Path(__file__).parent / "cars_eda.csv"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.exists():
    st.error("Нет файла model.pickle")
    st.stop()

if not DATA_PATH.exists():
    st.error("Нет файла cars_eda.csv")
    st.stop()


saved = load_model()

model = saved["model"]
ohe = saved["ohe"]
cat_cols = saved["cat_cols"]

features = list(model.feature_names_in_)
eda = load_data()


st.title("Предсказание стоимости автомобиля")


# 1. Предсказание стоимости

st.header("Предсказание стоимости")

with st.form("car"):

    left, right = st.columns(2)

    with left:
        name = st.selectbox("Марка", list(eda["name"].unique()))
        year = st.number_input("Год выпуска", value=2014)
        km_driven = st.number_input("Пробег, км", min_value=0, value=60000)
        fuel = st.selectbox("Топливо", list(eda["fuel"].unique()))
        seller_type = st.selectbox("Тип продавца", list(eda["seller_type"].unique()))
        transmission = st.selectbox("Коробка передач", list(eda["transmission"].unique()))
        owner = st.selectbox("Владелец", list(eda["owner"].unique()))

    with right:
        mileage = st.number_input("Экономичность расхода топлива", min_value=0.0, value=20.0)
        engine = st.number_input("Объём двигателя, см³", min_value=0, value=1200)
        max_power = st.number_input("Мощность двигателя, bhp", min_value=0.0, value=74.0)
        torque = st.number_input("Крутящий момент, Н·м", min_value=0.0, value=190.0)
        max_torque_rpm = st.number_input("Обороты двигателя, rpm", min_value=0, value=2000)
        seats = st.selectbox("Количество мест", list(eda["seats"].unique()))

    submitted = st.form_submit_button("Предсказать")


if submitted:

    car = pd.DataFrame([{
        "name": name,
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "torque": torque,
        "max_torque_rpm": max_torque_rpm,
        "seats": seats
    }])

    encoded = ohe.transform(car[cat_cols])

    car_ohe = pd.concat(
        [car.drop(columns=cat_cols), encoded],
        axis=1
    )

    prediction = model.predict(car_ohe[features])[0]

    st.metric("Предсказанная стоимость", f"{prediction:.0f}")


# 2. EDA

st.header("Исследовательский анализ данных")

st.subheader("Распределение автомобилей по годам выпуска")

st.bar_chart(eda["year"].value_counts().sort_index())


st.subheader("Зависимость стоимости от характеристик автомобиля")

column = st.selectbox(
    "Выберите признак",
    ["year", "km_driven", "max_power", "engine", "mileage", "torque"]
)

st.scatter_chart(eda, x=column, y="selling_price")


st.subheader("Корреляции числовых признаков с ценой")

corr = eda.corr(numeric_only=True)["selling_price"]
corr = corr.drop("selling_price")

st.bar_chart(corr)


# 3. Коэффициенты модели

st.header("Коэффициенты модели Ridge")

weights = pd.Series(
    model.named_steps["model"].coef_,
    index=features
)

st.bar_chart(weights)

st.caption("Коэффициенты модели после стандартизации признаков.")