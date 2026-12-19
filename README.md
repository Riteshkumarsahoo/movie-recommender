# 🎬 Movie Finder

A movie discovery app that solves three problems I had when choosing what to watch.

## Features
- **Search by actor:** see an actor's movies, filter by rating, sort by best or newest.
- **Browse by genre or mood:** Sad, Feel-good, Romantic, Scary, Mind-bending, Action-packed.
- **Franchise watch order:** search a series like Harry Potter and get the movies in order.
- **Similar movies:** pick a movie and get 10 recommendations.

## How it works
- Cleaned and merged two datasets: movie metadata and cast credits.
- Ranked movies with IMDb's weighted rating, so films with few votes don't top the lists.
- Built moods from genres plus keywords in the plot summary.
- Similar movies use TF-IDF on plot, genres, cast and franchise, then cosine similarity.
- Built the web app with Streamlit.

## Dataset
The Movies Dataset by Rounak Banik on Kaggle (movies_metadata.csv and credits.csv).
The raw files are too large for GitHub, so download them from Kaggle to re-run the notebook.

## Run it locally
Install the libraries:

```
pip install -r requirements.txt
```

Start the app:

```
python -m streamlit run movie_app.py
```

## Limitations
- Moods are keyword-based, so some movies may be missed.
- Only the top 5 billed actors per movie are stored.
- Franchises are listed in release order.

## Author
Ritesh kumar sahoo