import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.tfidf = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=8000,
        )
        self.df = None
        self.tfidf_matrix = None
        

    def fit(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        corpus = self.df["combined_text"].tolist()

        # Engine A: TF-IDF
        self.tfidf_matrix = self.tfidf.fit_transform(corpus)
        



    def save_artifacts(self, artifact_dir: str = "artifacts"):
        os.makedirs(artifact_dir, exist_ok=True)
        self.df.to_pickle(os.path.join(artifact_dir, "movies.pkl"))
        joblib.dump(self.tfidf, os.path.join(artifact_dir, "tfidf.joblib"))
        joblib.dump(
            self.tfidf_matrix, os.path.join(artifact_dir, "tfidf_matrix.joblib")
        )
        

    def load_artifacts(self, artifact_dir: str = "artifacts") -> bool:
        files = [
            "movies.pkl",
            "tfidf.joblib",
            "tfidf_matrix.joblib",
        ]
        if not all(os.path.exists(os.path.join(artifact_dir, f)) for f in files):
            return False

        self.df = pd.read_pickle(os.path.join(artifact_dir, "movies.pkl"))
        self.tfidf = joblib.load(os.path.join(artifact_dir, "tfidf.joblib"))
        self.tfidf_matrix = joblib.load(
            os.path.join(artifact_dir, "tfidf_matrix.joblib")
        )
        return True

    def _explain_overlap(
        self, idx_a: int, idx_b: int, top_k: int = 3
    ) -> list[str]:
        vec_a = self.tfidf_matrix[idx_a].toarray().flatten()
        vec_b = self.tfidf_matrix[idx_b].toarray().flatten()
        shared = vec_a * vec_b
        if np.sum(shared) == 0:
            return []
        names = self.tfidf.get_feature_names_out()
        top_idx = shared.argsort()[::-1][:top_k]
        return [names[i] for i in top_idx if shared[i] > 0]

    def _format_results(
        self, scored_indices: list[tuple[int, float]], base_idx: int = None
    ) -> list[dict]:
        results = []
        for idx, score in scored_indices:
            row = self.df.iloc[idx]
            results.append({
                "movie_id": row["movie_id"],
                "title": row["title"],
                "year": int(row["year"]) if str(row["year"]).isdigit() else "",
                "genres": row["genres"],
                "director": row["director"],
                "overview": row["overview"],
                "similarity_pct": round(float(score) * 100, 1),
                "shared_keywords": (
                    self._explain_overlap(base_idx, idx)
                    if base_idx is not None
                    else []
                ),
            })
        return results

    def recommend_by_movie(self, title: str, top_n: int = 4) -> dict:
        matches = self.df[self.df["title"] == title]
        if matches.empty:
            raise ValueError(f"Movie '{title}' not found.")

        idx = matches.index[0]
        sim_scores = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        tfidf_scores = sorted(
            [(int(i), float(s)) for i, s in enumerate(sim_scores) if i != idx],
            key=lambda x: x[1],
            reverse=True,
        )[:top_n]

        selected = self.df.iloc[idx]
        return {
            "selected": {
                "title": selected["title"],
                "year": (
                    int(selected["year"])
                    if str(selected["year"]).isdigit()
                    else ""
                ),
                "genres": selected["genres"],
                "director": selected["director"],
                "tags": selected["tags"],
                "overview": selected["overview"],
            },
            "tfidf": self._format_results(tfidf_scores, base_idx=idx),
            "embeddings": [],
        }

    def recommend_by_query(self, query: str, top_n: int = 4) -> dict:
        q_tfidf = self.tfidf.transform([query])
        t_scores = cosine_similarity(q_tfidf, self.tfidf_matrix).flatten()
        t_top = [(int(i), float(t_scores[i])) for i in t_scores.argsort()[::-1][:top_n]]

        q_embed = self.embedder.encode([query], normalize_embeddings=True)
        e_scores = cosine_similarity(q_embed, self.embeddings).flatten()
        e_top = [(int(i), float(e_scores[i])) for i in e_scores.argsort()[::-1][:top_n]]

        return {
            "query": query,
            "tfidf": self._format_results(t_top),
            "embeddings": [],
        }