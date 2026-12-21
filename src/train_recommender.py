"""
Build the item-based collaborative filtering hotel recommender.

Usage:
    python src/train_recommender.py
"""
import os

import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "hotels.csv")
MODEL_PATH = os.path.join(ROOT, "models", "hotel_recommender.joblib")


def main():
    hotels = pd.read_csv(DATA_PATH).rename(columns={"name": "hotel"})

    # user x hotel matrix: number of stays
    matrix = pd.crosstab(hotels["userCode"], hotels["hotel"])
    # hotel x hotel cosine similarity
    similarity = pd.DataFrame(cosine_similarity(matrix.T), index=matrix.columns, columns=matrix.columns)
    hotel_info = hotels.groupby("hotel").agg(city=("place", "first"), price_per_day=("price", "first"),
                                             bookings=("travelCode", "count")).reset_index()

    recommender = {"user_hotel_matrix": matrix,
                   "hotel_similarity": similarity,
                   "popular_hotels": matrix.sum().sort_values(ascending=False).index.tolist(),
                   "hotel_info": hotel_info}
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(recommender, MODEL_PATH)
    print("Recommender saved to", MODEL_PATH)


def recommend(model, user_code, top_n=3):
    """Top-N hotels for a user; new users get the most popular hotels."""
    matrix = model["user_hotel_matrix"]
    if user_code not in matrix.index:
        return model["popular_hotels"][:top_n]
    scores = matrix.loc[user_code].dot(model["hotel_similarity"])
    return scores.nlargest(top_n).index.tolist()


if __name__ == "__main__":
    main()
