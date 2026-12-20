import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.title("Used Car Price Evaluator")
st.write("This app uses a machine learning model trained on used car listings "
         "to check whether a car is overpriced compared with similar cars "
         "(same brand and age group).")


def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"\D", "", regex=True),
                         errors="coerce")


@st.cache_resource
def load_model_and_columns():
    df = pd.read_csv("UsedCarInfo.csv")

    # Basic cleaning
    for col in ["price", "energy_capacity", "kilometers_run"]:
        df[col] = to_num(df[col])
    if "car_age" not in df.columns:
        df["car_age"] = 2026 - pd.to_numeric(df["year_of_manufacture"], errors="coerce")
    df["brand"] = df["brand"].astype(str).str.strip()
    df["transmission"] = df["transmission"].astype(str).str.strip()
    df = df.dropna(subset=["price", "car_age"])
    df = df[(df["price"] > 0) & (df["car_age"] >= 0)]

    low, high = df["price"].quantile([0.005, 0.995])
    df = df[df["price"].between(low, high)]

    # Target: price more than 20% above similar cars (same brand and age band)
    df["age_band"] = pd.cut(df["car_age"], bins=[-1, 3, 6, 10, 15, 100],
                            labels=["0-3", "4-6", "7-10", "11-15", "16+"])
    size = df.groupby(["brand", "age_band"], observed=True)["price"].transform("size")
    df = df[size >= 10].copy()
    group_median = df.groupby(["brand", "age_band"], observed=True)["price"].transform("median")
    df["overpriced"] = (df["price"] > 1.2 * group_median).astype(int)

    # Feature preparation
    data = df[["price", "car_age", "kilometers_run", "energy_capacity",
               "brand", "transmission", "overpriced"]].copy()
    for col in ["kilometers_run", "energy_capacity"]:
        data[col] = data[col].fillna(data[col].median())

    data_encoded = pd.get_dummies(data, columns=["brand", "transmission"], drop_first=True)
    X = data_encoded.drop(columns="overpriced")
    y = data_encoded["overpriced"]

    # Train the model
    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=3,
                                   class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X, y)

    return model, X.columns, sorted(df["brand"].unique()), sorted(df["transmission"].unique())


model, model_columns, brands, transmissions = load_model_and_columns()

# Sidebar inputs
st.sidebar.header("Car Specifications")
price = st.sidebar.number_input("Listed price (Tk)", min_value=100000,
                                max_value=100000000, value=1500000, step=50000)
car_age = st.sidebar.slider("Car age (years)", 0, 40, 8)
km_run = st.sidebar.number_input("Kilometers run", min_value=0,
                                 max_value=1000000, value=80000, step=1000)
energy = st.sidebar.number_input("Engine capacity (cc)", min_value=600,
                                 max_value=6000, value=1500, step=100)
brand = st.sidebar.selectbox("Brand", brands)
transmission = st.sidebar.selectbox("Transmission", transmissions)

# Predict
if st.button("Evaluate Car Value"):
    input_row = pd.DataFrame(0.0, index=[0], columns=model_columns)
    input_row["price"] = price
    input_row["car_age"] = car_age
    input_row["kilometers_run"] = km_run
    input_row["energy_capacity"] = energy

    brand_col = f"brand_{brand}"
    trans_col = f"transmission_{transmission}"
    if brand_col in input_row.columns:
        input_row[brand_col] = 1
    if trans_col in input_row.columns:
        input_row[trans_col] = 1

    prediction = model.predict(input_row)[0]
    probs = model.predict_proba(input_row)[0]

    st.subheader("Prediction Results:")
    if prediction == 1:
        st.error(f"Verdict: Overpriced ({probs[1]:.0%} confidence)")
        st.write("This car is priced more than 20% above similar cars "
                 "of the same brand and age group.")
    else:
        st.success(f"Verdict: Fairly Priced ({probs[0]:.0%} confidence)")
        st.write("This car is priced within the normal range for similar cars.")
