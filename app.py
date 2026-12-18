from flask import Flask, jsonify, render_template, request
from src.data_loader import load_and_prepare_data
from src.engine import MovieRecommender

app = Flask(__name__)

# Load or build index once on startup
engine = MovieRecommender()
if not engine.load_artifacts("artifacts"):
    df = load_and_prepare_data()
    engine.fit(df)
    engine.save_artifacts("artifacts")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/movies", methods=["GET"])
def list_movies():
    titles = sorted(engine.df["title"].tolist())
    return jsonify({"movies": titles})


@app.route("/api/recommend", methods=["POST"])
def recommend():
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "movie")
    top_n = max(1, min(10, int(payload.get("top_n", 4))))

    try:
        if mode == "query":
            query = (payload.get("query") or "").strip()
            if not query:
                return jsonify({"error": "Please enter a plot description."}), 400
            return jsonify(engine.recommend_by_query(query, top_n=top_n))
        else:
            title = (payload.get("title") or "").strip()
            if not title:
                return jsonify({"error": "Please select a movie."}), 400
            return jsonify(engine.recommend_by_movie(title, top_n=top_n))
    except ValueError as err:
        return jsonify({"error": str(err)}), 404


if __name__ == "__main__":
    app.run(debug=True, port=5000)