import html

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Finder", page_icon="🎬", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
.banner {
    background: linear-gradient(90deg, #7C3AED, #EC4899);
    padding: 26px 32px; border-radius: 14px; color: white; margin-bottom: 18px;
}
.banner h1 { margin: 0; font-size: 2.1rem; color: white; }
.banner p  { margin: 6px 0 0 0; opacity: 0.92; }
.card { margin-bottom: 18px; }
.card img, .card .noposter { width: 100%; aspect-ratio: 2 / 3; object-fit: cover;
    border-radius: 10px; display: block; }
.card .noposter { background: #E5E7EB; color: #6B7280; display: flex;
    align-items: center; justify-content: center; text-align: center; padding: 8px; }
.card .title { font-weight: 700; margin-top: 8px; line-height: 1.2; }
.card .meta  { color: #6B7280; font-size: 0.85rem; margin-top: 2px; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="banner">
    <h1>🎬 Movie Finder</h1>
    <p>Search by actor, browse by genre or mood, find a franchise's watch order,
    or get movies similar to one you love.</p>
</div>
""", unsafe_allow_html=True)


# ---------- Load data ----------
@st.cache_data
def load_data():
    df = pd.read_pickle("movies_final.pkl").reset_index(drop=True)
    moods = joblib.load("moods.pkl")["moods"]

    actors = df[["id", "cast"]].explode("cast").dropna().rename(columns={"cast": "actor"})
    counts = actors["actor"].value_counts()
    actor_names = sorted(counts[counts >= 3].index)

    genres = sorted({g for gl in df["genres"] for g in gl})
    fr_counts = df["collection"].value_counts()
    franchises = sorted(fr_counts[fr_counts >= 2].index)
    titles = sorted(df["title"].unique())
    return df, moods, actors, actor_names, genres, franchises, titles


@st.cache_resource
def load_matrix():
    return joblib.load("tfidf_matrix.pkl")


df, moods, actors, actor_names, genres, franchises, titles = load_data()
matrix = load_matrix()


# ---------- Helpers ----------
def show_movies(frame, cols_per_row=5, numbered=False):
    """Show movies as a poster grid."""
    if frame.empty:
        st.warning("No movies found.")
        return
    frame = frame.reset_index(drop=True)
    for start in range(0, len(frame), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, (idx, row) in zip(cols, frame.iloc[start:start + cols_per_row].iterrows()):
            poster = row.get("poster_url")
            if isinstance(poster, str) and poster:
                img = f'<img src="{html.escape(poster)}" alt="poster">'
            else:
                img = f'<div class="noposter">{html.escape(row["title"])}</div>'
            prefix = f"{idx + 1}. " if numbered else ""
            year = int(row["year"]) if pd.notna(row["year"]) else ""
            genres_text = ", ".join(row["genres"][:3])
            col.markdown(f"""
            <div class="card">
                {img}
                <div class="title">{prefix}{html.escape(row["title"])}</div>
                <div class="meta">{year} · ⭐ {row["vote_average"]:.1f}</div>
                <div class="meta">{html.escape(genres_text)}</div>
            </div>
            """, unsafe_allow_html=True)


def movies_by_actor(name, min_rating, sort_by):
    ids = actors[actors["actor"] == name]["id"]
    result = df[df["id"].isin(ids) & (df["vote_average"] >= min_rating)]
    return result.sort_values(sort_by, ascending=False)


def movies_by_genre(genre, min_year, top_n):
    result = df[df["genres"].map(lambda gl: genre in gl) & (df["year"] >= min_year)]
    return result.sort_values("score", ascending=False).head(top_n)


def movies_by_mood(mood, top_n):
    rule = moods[mood]
    in_genre = df["genres"].map(lambda gl: any(g in gl for g in rule["genres"]))
    text = df["overview"].str.lower()
    hits = sum(text.str.contains(w, regex=False).astype(int) for w in rule["words"])
    result = df[in_genre & (hits >= 1)].copy()
    result["hits"] = hits[result.index]
    return result.sort_values(["hits", "score"], ascending=False).head(top_n)


def similar_movies(title, top_n=10):
    matches = df.index[df["title"] == title]
    i = df.loc[matches, "vote_count"].idxmax()
    sims = cosine_similarity(matrix[i], matrix).ravel()
    best = sims.argsort()[::-1][1:top_n + 1]
    return df.iloc[best]


# ---------- Tabs ----------
tab1, tab2, tab3, tab4 = st.tabs(["🎭 Actor", "🎬 Genre & Mood", "📚 Franchise order", "🔍 Similar movies"])

with tab1:
    st.subheader("Find movies by actor")
    actor = st.selectbox("Actor (type to search)", actor_names, index=None,
                         placeholder="e.g. Leonardo DiCaprio")
    c1, c2 = st.columns(2)
    min_rating = c1.slider("Minimum rating", 0.0, 9.0, 6.0, 0.5)
    sort_label = c2.radio("Sort by", ["Best rated", "Newest first"], horizontal=True)
    if actor:
        sort_col = "score" if sort_label == "Best rated" else "year"
        result = movies_by_actor(actor, min_rating, sort_col)
        st.write(f"**{len(result)}** movies with {actor}")
        show_movies(result)
    else:
        st.info("Pick an actor to see their movies.")

with tab2:
    st.subheader("Browse by genre or mood")
    mode = st.radio("Browse by", ["Mood", "Genre"], horizontal=True)
    top_n = st.slider("How many movies", 5, 30, 15, 5)
    if mode == "Mood":
        mood = st.selectbox("Mood", list(moods))
        show_movies(movies_by_mood(mood, top_n))
        st.caption("Moods are keyword-based: they match genres and words in the plot summary.")
    else:
        genre = st.selectbox("Genre", genres)
        min_year = st.slider("Released after", 1950, 2020, 1990)
        show_movies(movies_by_genre(genre, min_year, top_n))

with tab3:
    st.subheader("Franchise watch order")
    fr = st.selectbox("Franchise (type to search)", franchises, index=None,
                      placeholder="e.g. Harry Potter Collection")
    if fr:
        result = df[df["collection"] == fr].sort_values("release_date")
        st.write(f"**{len(result)}** movies, in release order:")
        show_movies(result, numbered=True)
        st.caption("Release order is used. Some series (like Star Wars) can also be "
                   "watched in story order.")
    else:
        st.info("Pick a series to see the order to watch it in.")

with tab4:
    st.subheader("Movies similar to one you like")
    title = st.selectbox("Movie (type to search)", titles, index=None,
                         placeholder="e.g. The Dark Knight")
    if title:
        st.write(f"Because you like **{title}**:")
        show_movies(similar_movies(title))
    else:
        st.info("Pick a movie to get recommendations.")