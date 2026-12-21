"""
Streamlit web app: hotel recommendations, travel insights and a flight price checker.

Run:
    streamlit run streamlit_app/app.py
"""
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_URL = os.getenv("API_URL", "http://localhost:5000")

st.set_page_config(page_title="Travel Recommender", page_icon="✈️", layout="wide")


# ---------- Load model and data once (cached) ----------
@st.cache_resource
def load_recommender():
    return joblib.load(os.path.join(ROOT, "models", "hotel_recommender.joblib"))


@st.cache_data
def load_data():
    hotels = pd.read_csv(os.path.join(ROOT, "data", "hotels.csv")).rename(columns={"name": "hotel"})
    users = pd.read_csv(os.path.join(ROOT, "data", "users.csv"))
    hotels["date"] = pd.to_datetime(hotels["date"], format="%m/%d/%Y")
    return hotels, users


def recommend(model, user_code, top_n=3, max_price=None):
    """Item-based CF scores; optional budget filter; popularity for new users."""
    matrix = model["user_hotel_matrix"]
    if user_code in matrix.index:
        scores = matrix.loc[user_code].dot(model["hotel_similarity"]).sort_values(ascending=False)
        ranked = scores.index.tolist()
    else:
        ranked = model["popular_hotels"]
    info = model["hotel_info"].set_index("hotel")
    if max_price is not None:
        ranked = [h for h in ranked if info.loc[h, "price_per_day"] <= max_price]
    return info.loc[ranked[:top_n]].reset_index()


try:
    model = load_recommender()
    hotels, users = load_data()
except FileNotFoundError as error:
    st.error(f"Missing file: {error}. Run the training scripts in src/ first.")
    st.stop()

st.title("✈️ Travel Recommendation & Insights")
tab1, tab2, tab3 = st.tabs(["🏨 Hotel Recommendations", "📊 Travel Insights", "💰 Flight Price"])

# ---------- Tab 1: Recommendations ----------
with tab1:
    col1, col2 = st.columns([1, 2])
    with col1:
        user_code = st.selectbox("Select a user", users["code"].tolist(),
                                 format_func=lambda c: f"{c} - {users.loc[users.code == c, 'name'].iloc[0]}")
        budget = st.slider("Maximum price per day", 50, 350, 350, step=10)
        top_n = st.slider("Number of suggestions", 1, 5, 3)
        user = users[users["code"] == user_code].iloc[0]
        st.markdown(f"**Company:** {user['company']}  \n**Age:** {user['age']}")

    with col2:
        st.subheader("Recommended hotels")
        recs = recommend(model, user_code, top_n=top_n, max_price=budget)
        if recs.empty:
            st.warning("No hotel fits this budget. Try a higher price.")
        else:
            for _, row in recs.iterrows():
                st.success(f"**{row['hotel']}** in {row['city']} - {row['price_per_day']:.2f} per day")

        history = hotels[hotels["userCode"] == user_code]
        st.subheader(f"Past stays ({len(history)})")
        if history.empty:
            st.info("New user: showing the most popular hotels.")
        else:
            st.bar_chart(history["hotel"].value_counts())

# ---------- Tab 2: Insights ----------
with tab2:
    c1, c2, c3 = st.columns(3)
    c1.metric("Hotel stays", f"{len(hotels):,}")
    c2.metric("Users", f"{hotels['userCode'].nunique():,}")
    c3.metric("Average spend per stay", f"{hotels['total'].mean():.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Bookings per hotel")
        st.bar_chart(hotels["hotel"].value_counts())
    with right:
        st.subheader("Price per day by hotel")
        st.bar_chart(model["hotel_info"].set_index("hotel")["price_per_day"])

    st.subheader("Bookings per month")
    st.line_chart(hotels.groupby(hotels["date"].dt.to_period("M").astype(str)).size())

    st.subheader("Hotel-to-hotel similarity (used by the recommender)")
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(model["hotel_similarity"], cmap="Greens")
    ax.set_xticks(range(9), model["hotel_similarity"].columns, rotation=45)
    ax.set_yticks(range(9), model["hotel_similarity"].index)
    fig.colorbar(im)
    st.pyplot(fig)

# ---------- Tab 3: Flight price via the Flask API ----------
with tab3:
    cities = ["Aracaju (SE)", "Brasilia (DF)", "Campo Grande (MS)", "Florianopolis (SC)", "Natal (RN)",
              "Recife (PE)", "Rio de Janeiro (RJ)", "Salvador (BH)", "Sao Paulo (SP)"]
    a, b = st.columns(2)
    origin = a.selectbox("From", cities, index=5)
    destination = b.selectbox("To", cities, index=3)
    flight_type = a.selectbox("Flight type", ["economic", "premium", "firstClass"])
    agency = b.selectbox("Agency", ["CloudFy", "Rainbow", "FlyingDrops"])

    if st.button("Predict price"):
        payload = {"from": origin, "to": destination, "flightType": flight_type, "agency": agency}
        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
            result = response.json()
            if response.ok:
                st.success(f"Predicted price: {result['predicted_price']:.2f}")
            else:
                st.error(result.get("error", "Prediction failed"))
        except requests.exceptions.RequestException:
            st.error(f"Could not reach the API at {API_URL}. Is the Flask API running?")
