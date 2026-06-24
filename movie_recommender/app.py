import streamlit as st

from recommender import df, recommend


st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
)

st.title("🎬 Movie Recommendation System")
st.write("Choose a movie to find five similar titles.")

movie = st.selectbox(
    "Choose a movie",
    sorted(df["Title"].tolist(), key=str.casefold),
)

if st.button("Recommend Movies", type="primary"):
    movies = recommend(movie)

    st.subheader("Recommended Movies")
    if movies:
        for recommended_movie in movies:
            st.write("⭐", recommended_movie)
    else:
        st.warning("No recommendations were found for that movie.")
