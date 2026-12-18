import ast
import os
import re
import pandas as pd


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_names(cell: str, limit: int = 5) -> str:
    """Extracts 'name' fields from TMDB JSON-stringified lists."""
    try:
        items = ast.literal_eval(cell)
        return ", ".join(item["name"] for item in items[:limit] if "name" in item)
    except (ValueError, SyntaxError, TypeError):
        return ""


def parse_director(crew_cell: str) -> str:
    try:
        crew = ast.literal_eval(crew_cell)
        for person in crew:
            if person.get("job") == "Director":
                return person.get("name", "")
        return ""
    except (ValueError, SyntaxError, TypeError):
        return ""


def load_and_prepare_data(
    movies_path: str = "data/tmdb_5000_movies.csv",
    credits_path: str = "data/tmdb_5000_credits.csv",
) -> pd.DataFrame:
    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    # Merge on movie id (tmdb_5000_credits uses 'movie_id', movies uses 'id')
    df = movies.merge(
        credits[["movie_id", "cast", "crew"]],
        left_on="id",
        right_on="movie_id",
        how="left",
    )

    out = pd.DataFrame()
    out["movie_id"] = df["id"].astype(str)
    out["title"] = df["title"].fillna("").apply(clean_text)
    out["year"] = df["release_date"].fillna("").astype(str).str[:4]
    out["genres"] = df["genres"].fillna("[]").apply(lambda x: parse_names(x, limit=5))
    out["director"] = df["crew"].fillna("[]").apply(parse_director)

    # Combine keywords + top 3 cast members into tags
    keywords = df["keywords"].fillna("[]").apply(lambda x: parse_names(x, limit=8))
    cast = df["cast"].fillna("[]").apply(lambda x: parse_names(x, limit=3))
    out["tags"] = (keywords + ", " + cast).str.strip(", ")

    out["overview"] = df["overview"].fillna("").apply(clean_text)

    # Drop rows with empty titles or plots, and deduplicate
    out = out[out["title"] != ""].drop_duplicates(subset=["title"]).reset_index(drop=True)

    # Build the unified text field used by TF-IDF & Embeddings
    out["combined_text"] = (
        out["title"]
        + ". Genres: "
        + out["genres"]
        + ". Director: "
        + out["director"]
        + ". Tags: "
        + out["tags"]
        + ". Plot: "
        + out["overview"]
    )
    return out