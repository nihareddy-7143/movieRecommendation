import pickle
import streamlit as st
import requests
import numpy as np
from functools import lru_cache

# Configuration
st.set_page_config(
    page_title="Movie Recommender Pro",
    page_icon="🎬",
    layout="wide"
)


# Cache everything
@st.cache_data
def load_data():
    new = pickle.load(open('movie_list.pkl', 'rb'))
    similarity = pickle.load(open('similarity.pkl', 'rb'))

    # Pre-compute search index
    movie_titles = new['title'].values
    title_to_index = {title.lower(): idx for idx, title in enumerate(movie_titles)}

    return new, similarity, movie_titles, title_to_index


@st.cache_data(ttl=3600)
def fetch_poster_batch(movie_ids):
    """Fetch multiple posters in batch"""
    posters = []
    for movie_id in movie_ids:
        try:
            url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US"
            data = requests.get(url, timeout=5)
            poster_path = data.json().get('poster_path')
            posters.append(f"https://image.tmdb.org/t/p/w500/{poster_path}" if poster_path else
                           "https://via.placeholder.com/500x750?text=No+Image")
        except:
            posters.append("https://via.placeholder.com/500x750?text=Error+Loading")
    return posters


def recommend_fast(movie, num_recommendations=5):
    # Fast lookup
    movie_lower = movie.lower()
    index = title_to_index.get(movie_lower)

    if index is None:
        # Fuzzy matching fallback
        matches = [title for title in movie_titles if movie_lower in title.lower()]
        if not matches:
            return [], []
        index = title_to_index[matches[0].lower()]

    # Vectorized operations for speed
    similarities = similarity[index]
    top_indices = np.argsort(similarities)[::-1][1:num_recommendations + 1]

    # Batch process
    movie_ids = [new.iloc[idx].movie_id for idx in top_indices]
    recommended_names = [new.iloc[idx].title for idx in top_indices]

    # Fetch all posters at once
    recommended_posters = fetch_poster_batch(movie_ids)

    return recommended_names, recommended_posters


# Load data
new, similarity, movie_titles, title_to_index = load_data()

# UI with updated Streamlit syntax
st.title("🎬 Movie Recommender Pro")
st.markdown("---")

# Search with autocomplete
selected_movie = st.selectbox(
    "🔍 Search for a movie:",
    movie_titles,
    index=0,
    help="Start typing to search movies quickly"
)

# Quick selection buttons for popular movies
st.subheader("🎭 Popular Movies")
popular_movies = ["Avatar", "The Dark Knight", "Inception", "Pulp Fiction", "The Godfather"]
cols = st.columns(len(popular_movies))
for col, movie in zip(cols, popular_movies):
    if col.button(movie, key=f"btn_{movie}"):
        selected_movie = movie

# Recommendations settings
col1, col2 = st.columns([1, 3])
with col1:
    num_recs = st.slider("Number of recommendations", 3, 10, 5)
    show_details = st.checkbox("Show similarity scores")

# Main recommendation button
if st.button("🎯 Get Recommendations", type="primary", use_container_width=True):
    with st.spinner("Finding your perfect movie matches..."):
        names, posters = recommend_fast(selected_movie, num_recs)

    if names:
        st.success(f"Found {len(names)} recommendations!")

        # Responsive grid layout - FIXED: Using st.columns instead of st.beta_columns
        cols = st.columns(min(num_recs, 5))

        for i in range(num_recs):
            if i < len(names):
                col_idx = i % 5
                with cols[col_idx]:
                    # FIXED: Replaced use_column_width with use_container_width
                    st.image(posters[i], use_container_width=True)
                    st.markdown(f"**{names[i]}**")

                    if show_details:
                        # Calculate similarity score
                        similarity_score = similarity[title_to_index[selected_movie.lower()]][
                            new[new['title'] == names[i]].index[0]]
                        st.progress(float(similarity_score))
                        st.caption(f"Similarity: {similarity_score:.2f}")
    else:
        st.error("No recommendations found. Please try another movie.")

# Additional features
with st.expander("📊 System Info"):
    st.write(f"**Total Movies:** {len(movie_titles)}")
    st.write(f"**Similarity Matrix Shape:** {similarity.shape}")