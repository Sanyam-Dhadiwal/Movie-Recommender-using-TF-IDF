from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


DATA_FILE = Path(__file__).with_name("mymoviedb.csv")


def load_recommender():
    """Load the movie data and build a memory-efficient TF-IDF index."""
    movies = pd.read_csv(
        DATA_FILE,
        engine="python",
        on_bad_lines="skip",
    )

    required_columns = {"Title", "Genre", "Overview"}
    missing_columns = required_columns.difference(movies.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Movie data is missing required columns: {missing}")

    movies = movies.dropna(subset=["Title"]).copy()
    movies["Title"] = movies["Title"].astype(str).str.strip()
    movies = movies[movies["Title"] != ""].drop_duplicates(
        subset=["Title"], keep="first"
    )
    movies.reset_index(drop=True, inplace=True)

    tags = (
        movies["Genre"].fillna("").astype(str)
        + " "
        + movies["Overview"].fillna("").astype(str)
    )

    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(tags)

    title_lookup = {
        title.casefold(): index for index, title in enumerate(movies["Title"])
    }
    return movies, vectors, title_lookup


df, vectors, title_lookup = load_recommender()


def recommend(movie_name, limit=5):
    """Return up to `limit` movies most similar to the selected title."""
    if not movie_name:
        return []

    movie_index = title_lookup.get(str(movie_name).strip().casefold())
    if movie_index is None:
        return []

    scores = linear_kernel(vectors[movie_index], vectors).ravel()
    ranked_indices = scores.argsort()[::-1]
    ranked_indices = [
        index for index in ranked_indices if index != movie_index
    ][:limit]

    return df.iloc[ranked_indices]["Title"].tolist()
