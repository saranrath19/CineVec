const movieSelect = document.getElementById("movie-select");
const plotQuery = document.getElementById("plot-query");
const movieGroup = document.getElementById("movie-input-group");
const queryGroup = document.getElementById("query-input-group");
const quickPicks = document.getElementById("quick-picks");
const selectedCard = document.getElementById("selected-movie-card");
const resultsSection = document.getElementById("results-section");
const resultsContainer = document.getElementById("results-container");
const resultsHeading = document.getElementById("results-heading");

let lastData = null;
let activeEngine = "embeddings";
let currentMode = "movie";

const SAMPLE_PROMPTS = [
  "mind-bending heist in dreams",
  "racing rivalry based on true story",
  "lonely astronaut surviving on Mars",
  "dystopian future with AI",
];

async function loadMovies() {
  const res = await fetch("/api/movies");
  const data = await res.json();
  movieSelect.innerHTML = data.movies
    .map((m) => `<option value="${m}">${m}</option>`)
    .join("");
}

function renderQuickPicks() {
  if (currentMode === "movie") {
    quickPicks.innerHTML = "";
    return;
  }
  quickPicks.innerHTML = SAMPLE_PROMPTS.map(
    (p) => `<button class="pick-chip" data-prompt="${p}">${p}</button>`
  ).join("");

  quickPicks.querySelectorAll(".pick-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      plotQuery.value = btn.dataset.prompt;
      fetchRecommendations({ mode: "query", query: plotQuery.value, top_n: 6 });
    });
  });
}

function cardHTML(item) {
  const keywords =
    item.shared_keywords && item.shared_keywords.length
      ? `<div class="card-footer">${item.shared_keywords
          .map((k) => `<span class="kw-tag">${k}</span>`)
          .join("")}</div>`
      : "";

  return `
    <article class="movie-card">
      <div>
        <div class="card-head">
          <h3 class="card-title">${item.title}${item.year ? ` (${item.year})` : ""}</h3>
          <span class="match-badge">${item.similarity_pct}% match</span>
        </div>
        <div class="card-meta">${item.genres}${item.director ? ` • Dir. ${item.director}` : ""}</div>
        <p class="card-plot">${item.overview || "No synopsis available."}</p>
      </div>
      ${keywords}
    </article>
  `;
}

function renderResults() {
  if (!lastData) return;

  if (activeEngine === "compare") {
    resultsContainer.className = "compare-grid";
    resultsContainer.innerHTML = `
      <div>
        <div class="compare-col-title">Best Match (Semantic)</div>
        <div class="compare-stack">${lastData.embeddings.map(cardHTML).join("")}</div>
      </div>
      <div>
        <div class="compare-col-title">Keyword Match (TF-IDF)</div>
        <div class="compare-stack">${lastData.tfidf.map(cardHTML).join("")}</div>
      </div>
    `;
  } else {
    resultsContainer.className = "results-grid";
    const list = lastData[activeEngine] || [];
    resultsContainer.innerHTML = list.map(cardHTML).join("");
  }

  resultsSection.classList.remove("hidden");
}

async function fetchRecommendations(payload) {
  const res = await fetch("/api/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.error || "Could not load recommendations.");
    return;
  }

  lastData = data;

  if (data.selected) {
    const s = data.selected;
    selectedCard.innerHTML = `
      <div class="spotlight-label">Because you picked</div>
      <h2>${s.title}${s.year ? ` (${s.year})` : ""}</h2>
      <div class="spotlight-meta">${s.genres}${s.director ? ` • Dir. ${s.director}` : ""}</div>
      <p class="spotlight-plot">${s.overview}</p>
    `;
    selectedCard.classList.remove("hidden");
    resultsHeading.textContent = "Recommended for you";
  } else {
    selectedCard.classList.add("hidden");
    resultsHeading.textContent = `Results for “${data.query}”`;
  }

  renderResults();
}

// Nav mode switch
document.querySelectorAll(".nav-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    currentMode = tab.dataset.mode;
    const isMovie = currentMode === "movie";
    movieGroup.classList.toggle("hidden", !isMovie);
    queryGroup.classList.toggle("hidden", isMovie);
    renderQuickPicks();
  });
});

// Engine toggle
document.querySelectorAll(".toggle-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".toggle-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeEngine = btn.dataset.engine;
    renderResults();
  });
});

document.getElementById("btn-recommend-movie").addEventListener("click", () => {
  fetchRecommendations({ mode: "movie", title: movieSelect.value, top_n: 6 });
});

document.getElementById("btn-recommend-query").addEventListener("click", () => {
  fetchRecommendations({ mode: "query", query: plotQuery.value, top_n: 6 });
});

plotQuery.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    fetchRecommendations({ mode: "query", query: plotQuery.value, top_n: 6 });
  }
});

loadMovies();
renderQuickPicks();