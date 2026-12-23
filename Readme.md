# 🎬 CineMatch — Movies Recommender System

A content-based movie recommendation web app built with **Streamlit**, **Bag of Words (`CountVectorizer`)**, and live **TMDB API** metadata. Select any movie to preview its details and instantly discover similar films ranked by content similarity.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-CountVectorizer%20%7C%20BoW-F7931E?logo=scikitlearn&logoColor=white)
![TMDB](https://img.shields.io/badge/API-TMDB-01B4E4?logo=themoviedatabase&logoColor=white)

---

## ✨ Features

- **Content-Based Recommendations** — Ranks similar movies from a precomputed similarity matrix (`similarity_mat.pkl`) built using preprocessed movie metadata, stemming, and Bag of Words vectorization.
- **Cinematic Dark UI** — Custom glassmorphic search bar, ambient dark theme, typography hierarchy, and smooth card hover animations using pure Streamlit + custom CSS.
- **Live Hero Preview** — Displays the selected movie’s TMDB backdrop, poster, tagline, release year, runtime, rating, vote count, genres, and synopsis.
- **Responsive Poster Grid** — Symmetrical layouts supporting `5`, `6`, `8`, or `10` recommendations with rank badges, match percentages, star ratings, and a fallback card when posters are unavailable.
- **Full Synopsis Drawer** — Expandable breakdown showing complete overviews, vote counts, and raw similarity scores.
- **Surprise Me Mode** — Picks a random title and immediately generates recommendations.
- **Fast & Cached** — Uses `@st.cache_resource` for model artifacts, `@st.cache_data` for TMDB responses, and `ThreadPoolExecutor` for parallel metadata fetching.

---

## 🧠 Machine Learning Pipeline

This project uses a **content-based filtering** approach divided into an offline training phase and an online inference phase.

```mermaid
flowchart LR
    subgraph Offline["Offline ML Pipeline"]
        A["Raw Movie Dataset"] --> B["Data Preprocessing"]
        B --> C["Stemming (Normalize Words)"]
        C --> D["CountVectorizer (Bag of Words)"]
        D --> E["Similarity Matrix"]
        E --> F["movies.pkl & similarity_mat.pkl"]
    end

    subgraph Online["Online Streamlit App"]
        G["User Selects Movie"] --> H["Lookup Similarity Scores"]
        F --> H
        H --> I["Top-N Similar Titles"]
        I --> J["Parallel TMDB API Fetch"]
        J --> K["Hero Banner & Poster Grid"]
    end
```

### 1. Data Preprocessing
- Cleaned and prepared the raw movie dataset (handling missing values, formatting text fields, and removing noise).
- Combined relevant movie attributes into a unified text representation for each movie so similarity reflects overall content rather than a single field.
- Standardized text casing and token formatting to improve vocabulary consistency.

### 2. Stemming
- Applied **stemming** to reduce inflected and derived word forms to their root word (for example, collapsing variants like `loving`, `loved`, and `love` into the same stem).
- Prevented duplicate vocabulary entries from diluting word counts and splitting similarity across equivalent terms.

### 3. Vectorization — Bag of Words (`CountVectorizer`)
- Converted each movie's preprocessed text into a numerical vector using `CountVectorizer` (**Bag of Words**).
- Each vector represents the frequency of terms across the vocabulary, enabling mathematical comparison between movies.

### 4. Similarity Computation & Artifact Export
- Computed pairwise similarity scores across the movie vectors to measure how closely related any two movies are.
- Serialized the processed movie catalog (`movies.pkl`) and precomputed similarity matrix (`similarity_mat.pkl`) for fast, low-latency inference inside the web app.

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend / App** | Streamlit, Custom HTML/CSS |
| **ML / NLP (Offline)** | Data Preprocessing, Stemming, `CountVectorizer` (Bag of Words) |
| **Data Handling** | `pandas`, `pickle` |
| **External API** | TMDB REST API (`requests`, `concurrent.futures`) |
| **Runtime** | Python 3.9+ |

---

## 📁 Project Structure

```text
.
├── app.py                     # Main Streamlit web application
├── movies.pkl                 # Preprocessed movie metadata (includes title & TMDB id)
├── similarity_mat.pkl         # Precomputed pairwise similarity matrix
├── requirements.txt           # Python dependencies for running the app
├── .streamlit/
│   └── secrets.toml           # Optional local TMDB API key (do not commit)
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python `3.9` or higher
- A free API key from [The Movie Database (TMDB)](https://www.themoviedb.org/settings/api)

### 1. Clone the repository
```bash
git clone https://github.com/chavanGaneshDatta/CineMatch.git
cd CineMatch
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

If you don't have a `requirements.txt` yet, create one with the runtime packages:
```text
streamlit
pandas
requests
```

*(If you plan to re-run your offline training/preprocessing script, also install `scikit-learn` and your stemming library, e.g. `nltk`.)*

### 4. Configure your TMDB API key
Create `.streamlit/secrets.toml` in your project root:
```toml
TMDB_API_KEY = "your_tmdb_api_key_here"
```

Alternatively, export it as an environment variable:
```bash
# Windows (PowerShell)
$env:TMDB_API_KEY="your_tmdb_api_key_here"

# macOS / Linux
export TMDB_API_KEY="your_tmdb_api_key_here"
```

### 5. Run the app
Make sure `movies.pkl` and `similarity_mat.pkl` are in the same directory as `app.py`, then run:
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

---

## ☁️ Deployment

This app can be deployed directly to **Streamlit Community Cloud**:
1. Push your repository to GitHub (add `.streamlit/secrets.toml` to `.gitignore`).
2. Connect the repo in [share.streamlit.io](https://share.streamlit.io).
3. Add `TMDB_API_KEY = "your_tmdb_api_key_here"` under **App Settings → Secrets**.
4. Set the main file path to `app.py` and deploy.

---

## 🔮 Future Improvements

- Add TF-IDF or sentence-embedding comparisons alongside Bag of Words (`CountVectorizer`).
- Add genre, release-year, and minimum rating filters.
- Include trailers, cast lists, and watch-provider links from TMDB.
- Support hybrid or collaborative filtering using user ratings.

---

## 👤 Author

**Chavan Ganesh Datta**

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
Movie posters, backdrops, and metadata are provided by [TMDB](https://www.themoviedb.org/). This product uses the TMDB API but is not endorsed or certified by TMDB.