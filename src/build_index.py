from src.data_loader import load_and_prepare_data
from src.engine import MovieRecommender


def main():
    print("Loading movie catalog...")
    df = load_and_prepare_data()
    print(f"Loaded {len(df)} movies.")

    print("Computing TF-IDF & MiniLM sentence embeddings...")
    rec = MovieRecommender()
    rec.fit(df)
    rec.save_artifacts("artifacts")
    print("Done! Artifacts saved to ./artifacts/")


if __name__ == "__main__":
    main()