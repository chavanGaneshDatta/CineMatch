from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import os
from pathlib import Path
import pickle
import random
import time
from huggingface_hub import hf_hub_download
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TMDB_BASE_URL = "https://api.themoviedb.org/3/movie"
TMDB_POSTER_URL = "https://image.tmdb.org/t/p/w500"
TMDB_BACKDROP_URL = "https://image.tmdb.org/t/p/w1280"
FALLBACK_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
}


def get_tmdb_api_key() -> str:
    """Read TMDB API key from Streamlit secrets or env var, falling back safely."""
    try:
        if "TMDB_API_KEY" in st.secrets:
            return str(st.secrets["TMDB_API_KEY"])
    except Exception:
        pass
    return os.getenv("TMDB_API_KEY", FALLBACK_API_KEY)


def render_html(markup: str) -> None:
    """Strip leading indentation so Markdown never treats HTML as a code block."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_custom_css() -> None:
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-main: #090b10;
            --bg-surface: rgba(18, 22, 31, 0.78);
            --bg-card: #121620;
            --border-subtle: rgba(255, 255, 255, 0.08);
            --border-strong: rgba(255, 255, 255, 0.16);
            --text-primary: #f5f7fb;
            --text-secondary: #9aa3b5;
            --text-muted: #6f788a;
            --accent: #e5a93c;
            --accent-hover: #f0b84f;
            --accent-soft: rgba(229, 169, 60, 0.14);
            --match-bg: rgba(16, 185, 129, 0.18);
            --match-text: #6ee7b7;
            --match-border: rgba(52, 211, 153, 0.35);
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background:
                radial-gradient(ellipse 80% 50% at 50% -15%, rgba(229, 169, 60, 0.14), transparent 60%),
                radial-gradient(ellipse 55% 45% at 90% 10%, rgba(56, 89, 168, 0.12), transparent 55%),
                var(--bg-main);
            color: var(--text-primary);
        }

        #MainMenu, footer, [data-testid="stDecoration"] {
            visibility: hidden;
            height: 0;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        .block-container {
            max-width: 1240px;
            padding-top: 2rem;
            padding-bottom: 3.5rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
        }

        /* ---- Brand Header ---- */
        .brand-header {
            text-align: center;
            margin: 0.25rem auto 1.75rem auto;
            max-width: 720px;
        }

        .brand-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            background: var(--accent-soft);
            border: 1px solid rgba(229, 169, 60, 0.28);
            color: var(--accent);
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.9rem;
        }

        .brand-title {
            font-size: clamp(2rem, 4vw, 3.05rem);
            font-weight: 800;
            letter-spacing: -0.035em;
            line-height: 1.1;
            margin: 0 0 0.65rem 0;
            background: linear-gradient(180deg, #ffffff 25%, #b8c0d0 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .brand-subtitle {
            color: var(--text-secondary);
            font-size: 1rem;
            line-height: 1.55;
            margin: 0 0 0.85rem 0;
        }

        .brand-credit {
            display: inline-block;
            color: var(--text-muted);
            font-size: 0.82rem;
            letter-spacing: 0.01em;
        }

        .brand-credit strong {
            color: #d6dce8;
            font-weight: 600;
        }

        /* ---- Search Panel (st.container(border=True)) ---- */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle) !important;
            border-radius: 18px !important;
            padding: 1.15rem 1.25rem 1.05rem 1.25rem !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.35);
            margin-bottom: 1.75rem;
        }

        [data-testid="stSelectbox"] label p {
            color: var(--text-secondary) !important;
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.25rem;
        }

        div[data-baseweb="select"] > div {
            background-color: rgba(10, 12, 18, 0.9) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 12px !important;
            color: var(--text-primary) !important;
            min-height: 44px;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }

        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="select"] > div:focus-within {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 3px rgba(229, 169, 60, 0.16) !important;
        }

        /* ---- Buttons ---- */
        .stButton > button {
            height: 44px;
            border-radius: 12px;
            font-weight: 600;
            font-size: 0.9rem;
            letter-spacing: 0.01em;
            transition: transform 0.18s ease, box-shadow 0.18s ease, background 0.18s ease, border-color 0.18s ease;
        }

        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #f0b84f 0%, #d49022 100%) !important;
            color: #111318 !important;
            border: none !important;
            box-shadow: 0 8px 22px rgba(229, 169, 60, 0.25);
        }

        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 28px rgba(229, 169, 60, 0.36);
            filter: brightness(1.04);
        }

        .stButton > button[kind="secondary"],
        .stButton > button[data-testid="stBaseButton-secondary"] {
            background: rgba(255, 255, 255, 0.04) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-strong) !important;
        }

        .stButton > button[kind="secondary"]:hover,
        .stButton > button[data-testid="stBaseButton-secondary"]:hover {
            background: rgba(255, 255, 255, 0.09) !important;
            border-color: rgba(255, 255, 255, 0.28) !important;
            transform: translateY(-1px);
        }

        /* ---- Hero Selected Movie Card ---- */
        .hero-card {
            position: relative;
            border-radius: 20px;
            overflow: hidden;
            border: 1px solid var(--border-subtle);
            background: linear-gradient(135deg, #161b27 0%, #0e1118 100%);
            box-shadow: 0 24px 55px rgba(0, 0, 0, 0.48);
            margin-bottom: 2.25rem;
        }

        .hero-backdrop {
            position: absolute;
            inset: 0;
            background-size: cover;
            background-position: center 22%;
            opacity: 0.28;
            filter: blur(2px) saturate(1.1);
            transform: scale(1.03);
        }

        .hero-scrim {
            position: absolute;
            inset: 0;
            background: linear-gradient(95deg, rgba(10, 12, 18, 0.96) 15%, rgba(10, 12, 18, 0.84) 55%, rgba(10, 12, 18, 0.55) 100%);
        }

        .hero-content {
            position: relative;
            z-index: 2;
            display: grid;
            grid-template-columns: 190px 1fr;
            gap: 2rem;
            padding: 1.75rem;
            align-items: center;
        }

        .hero-poster {
            width: 100%;
            aspect-ratio: 2 / 3;
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(255, 255, 255, 0.14);
            box-shadow: 0 18px 36px rgba(0, 0, 0, 0.55);
            background: #171b24;
        }

        .hero-poster img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }

        .hero-kicker {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: var(--accent);
            margin-bottom: 0.45rem;
        }

        .hero-title {
            font-size: clamp(1.55rem, 2.8vw, 2.25rem);
            font-weight: 800;
            letter-spacing: -0.025em;
            line-height: 1.15;
            color: #ffffff;
            margin: 0 0 0.4rem 0;
        }

        .hero-tagline {
            font-style: italic;
            color: #cbd3e3;
            font-size: 0.96rem;
            margin: 0 0 0.95rem 0;
        }

        .hero-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            align-items: center;
            margin-bottom: 0.95rem;
        }

        .meta-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            font-size: 0.79rem;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: #e9edf5;
        }

        .meta-pill.rating {
            background: rgba(229, 169, 60, 0.16);
            border-color: rgba(229, 169, 60, 0.34);
            color: #f7c767;
        }

        .genre-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 1rem;
        }

        .genre-chip {
            font-size: 0.74rem;
            font-weight: 600;
            color: #b7c1d4;
            padding: 0.24rem 0.65rem;
            border-radius: 6px;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }

        .hero-overview {
            color: #cfd6e4;
            font-size: 0.94rem;
            line-height: 1.65;
            max-width: 72ch;
            margin: 0 0 1.15rem 0;
        }

        .hero-link {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--accent) !important;
            text-decoration: none !important;
            padding: 0.38rem 0.85rem;
            border-radius: 8px;
            background: rgba(229, 169, 60, 0.1);
            border: 1px solid rgba(229, 169, 60, 0.25);
            transition: background 0.18s ease, border-color 0.18s ease;
        }

        .hero-link:hover {
            background: rgba(229, 169, 60, 0.18);
            border-color: rgba(229, 169, 60, 0.45);
        }

        /* ---- Section Heading ---- */
        .section-head {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin: 0 0 1.2rem 0;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid var(--border-subtle);
        }

        .section-title {
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
            margin: 0 0 0.2rem 0;
        }

        .section-sub {
            color: var(--text-secondary);
            font-size: 0.88rem;
            margin: 0;
        }

        .section-count {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--text-muted);
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border-subtle);
        }

        /* ---- Recommendation Poster Grid ---- */
        .rec-grid {
            display: grid;
            gap: 1.2rem;
            margin-bottom: 1.75rem;
        }

        .rec-grid.cols-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
        .rec-grid.cols-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
        .rec-grid.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }

        .movie-card {
            display: flex;
            flex-direction: column;
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            overflow: hidden;
            text-decoration: none !important;
            color: inherit !important;
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.24s ease,
                        box-shadow 0.24s ease;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.32);
        }

        .movie-card:hover {
            transform: translateY(-6px);
            border-color: rgba(229, 169, 60, 0.45);
            box-shadow: 0 22px 44px rgba(0, 0, 0, 0.52);
        }

        .poster-wrap {
            position: relative;
            width: 100%;
            aspect-ratio: 2 / 3;
            overflow: hidden;
            background: #171c28;
        }

        .poster-wrap img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1);
        }

        .movie-card:hover .poster-wrap img {
            transform: scale(1.05);
        }

        .poster-vignette {
            position: absolute;
            inset: 0;
            background: linear-gradient(180deg, rgba(9, 11, 16, 0.58) 0%, transparent 32%, transparent 66%, rgba(9, 11, 16, 0.78) 100%);
            pointer-events: none;
        }

        .badge-top-row {
            position: absolute;
            top: 0.65rem;
            left: 0.65rem;
            right: 0.65rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            z-index: 2;
        }

        .rank-badge {
            font-size: 0.7rem;
            font-weight: 700;
            padding: 0.22rem 0.52rem;
            border-radius: 7px;
            background: rgba(9, 11, 16, 0.78);
            border: 1px solid rgba(255, 255, 255, 0.16);
            color: #e6ebf5;
            backdrop-filter: blur(8px);
        }

        .match-badge {
            font-size: 0.7rem;
            font-weight: 700;
            padding: 0.22rem 0.55rem;
            border-radius: 7px;
            background: rgba(10, 32, 26, 0.82);
            border: 1px solid var(--match-border);
            color: var(--match-text);
            backdrop-filter: blur(8px);
        }

        .rating-float {
            position: absolute;
            bottom: 0.65rem;
            left: 0.65rem;
            z-index: 2;
            font-size: 0.74rem;
            font-weight: 700;
            padding: 0.22rem 0.55rem;
            border-radius: 7px;
            background: rgba(9, 11, 16, 0.82);
            border: 1px solid rgba(229, 169, 60, 0.35);
            color: #f7c767;
            backdrop-filter: blur(8px);
        }

        .card-body {
            padding: 0.85rem 0.9rem 0.95rem 0.9rem;
            display: flex;
            flex-direction: column;
            gap: 0.3rem;
            flex: 1;
        }

        .card-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #f5f7fb;
            line-height: 1.32;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            min-height: 2.64em;
        }

        .card-meta {
            font-size: 0.77rem;
            color: var(--text-secondary);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .poster-fallback {
            width: 100%;
            height: 100%;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 0.55rem;
            padding: 1rem;
            text-align: center;
            background: radial-gradient(circle at 50% 35%, #232a3b 0%, #121620 100%);
            color: #7d879d;
            font-size: 0.78rem;
            font-weight: 600;
        }

        /* ---- Empty State ---- */
        .empty-state {
            border: 1px dashed rgba(255, 255, 255, 0.14);
            border-radius: 18px;
            padding: 2.4rem 1.5rem;
            text-align: center;
            background: rgba(18, 22, 31, 0.42);
            margin-top: 0.5rem;
        }

        .empty-state h3 {
            margin: 0 0 0.4rem 0;
            color: #f2f4f8;
            font-size: 1.12rem;
            font-weight: 700;
        }

        .empty-state p {
            margin: 0;
            color: var(--text-secondary);
            font-size: 0.9rem;
        }

        /* ---- Expander & Footer ---- */
        [data-testid="stExpander"] {
            background: rgba(18, 22, 31, 0.65);
            border: 1px solid var(--border-subtle) !important;
            border-radius: 14px !important;
            overflow: hidden;
        }

        [data-testid="stExpander"] summary p {
            font-weight: 600;
            color: #e6ebf5;
        }

        .detail-row {
            display: grid;
            grid-template-columns: 1fr auto;
            gap: 0.6rem 1rem;
            padding: 0.85rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        }

        .detail-row:last-child {
            border-bottom: none;
        }

        .detail-title {
            font-weight: 700;
            font-size: 0.96rem;
            color: #ffffff;
            margin-bottom: 0.25rem;
        }

        .detail-overview {
            font-size: 0.85rem;
            line-height: 1.55;
            color: var(--text-secondary);
            margin: 0;
        }

        .detail-right {
            text-align: right;
            font-size: 0.78rem;
            color: var(--text-muted);
            white-space: nowrap;
        }

        .app-footer {
            text-align: center;
            margin-top: 2.75rem;
            padding-top: 1.25rem;
            border-top: 1px solid var(--border-subtle);
            color: var(--text-muted);
            font-size: 0.8rem;
        }

        .app-footer strong {
            color: var(--text-secondary);
        }

        /* ---- Responsive ---- */
        @media (max-width: 1100px) {
            .rec-grid.cols-5,
            .rec-grid.cols-4 {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }

        @media (max-width: 760px) {
            .hero-content {
                grid-template-columns: 1fr;
                text-align: center;
                gap: 1.25rem;
            }
            .hero-poster {
                max-width: 185px;
                margin: 0 auto;
            }
            .hero-meta, .genre-row {
                justify-content: center;
            }
            .rec-grid.cols-5,
            .rec-grid.cols-4,
            .rec-grid.cols-3 {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .detail-row {
                grid-template-columns: 1fr;
            }
            .detail-right {
                text-align: left;
            }
        }

        @media (max-width: 460px) {
            .rec-grid.cols-5,
            .rec-grid.cols-4,
            .rec-grid.cols-3 {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """
    )

@st.cache_resource(show_spinner="Loading recommendation engine...")
def load_artifacts():
    # movies_path = Path("./movies.pkl")
    # similarity_path = Path("./similarity_mat.pkl")

    # if not movies_path.exists() or not similarity_path.exists():
    #     raise FileNotFoundError(
    #         "Required files (`movies.pkl` and `similarity_mat.pkl`) were not found in the app directory."
    #     )

    # with movies_path.open("rb") as f:
    #     movies_df = pickle.load(f)

    # if not isinstance(movies_df, pd.DataFrame):
    #     movies_df = pd.DataFrame(movies_df)

    # # Ensure positional indexing always matches similarity matrix rows
    # movies_df = movies_df.reset_index(drop=True)

    # with similarity_path.open("rb") as f:
    #     similarity_matrix = pickle.load(f)

    REPO_ID = "ChavanGaneshDatta/cinematch-data"

    movies_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="movies.pkl",
        repo_type="model"
    )

    similarity_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="similarity_mat.pkl",
        repo_type="model"
    )

    with open(movies_path, "rb") as f:
        movies_df = pickle.load(f)

    if not isinstance(movies_df, pd.DataFrame):
        movies_df = pd.DataFrame(movies_df)

    movies_df = movies_df.reset_index(drop=True)

    with open(similarity_path, "rb") as f:
        similarity_matrix = pickle.load(f)

    return movies_df, similarity_matrix


def _format_runtime(minutes) -> str:
    if not minutes or not isinstance(minutes, (int, float)) or minutes <= 0:
        return ""
    hrs, mins = divmod(int(minutes), 60)
    return f"{hrs}h {mins}m" if hrs else f"{mins}m"


def _fetch_single_movie(movie_id: int, api_key: str) -> dict:
    """Pure HTTP helper executed safely inside worker threads (no Streamlit calls)."""
    default = {
        "id": movie_id,
        "poster_url": None,
        "backdrop_url": None,
        "overview": "",
        "tagline": "",
        "rating": None,
        "vote_count": 0,
        "year": "",
        "runtime": "",
        "genres": [],
        "tmdb_url": f"https://www.themoviedb.org/movie/{movie_id}",
    }

    url = f"{TMDB_BASE_URL}/{movie_id}"
    params = {"api_key": api_key, "language": "en-US"}

    with requests.Session() as session:
        session.headers.update(REQUEST_HEADERS)
        for attempt in range(3):
            try:
                response = session.get(url, params=params, timeout=8)
                response.raise_for_status()
                data = response.json()

                poster_path = data.get("poster_path")
                backdrop_path = data.get("backdrop_path")
                release_date = data.get("release_date") or ""
                vote_avg = data.get("vote_average")

                return {
                    "id": movie_id,
                    "poster_url": f"{TMDB_POSTER_URL}{poster_path}" if poster_path else None,
                    "backdrop_url": f"{TMDB_BACKDROP_URL}{backdrop_path}" if backdrop_path else None,
                    "overview": (data.get("overview") or "").strip(),
                    "tagline": (data.get("tagline") or "").strip(),
                    "rating": round(float(vote_avg), 1) if vote_avg else None,
                    "vote_count": int(data.get("vote_count") or 0),
                    "year": release_date[:4] if len(release_date) >= 4 else "",
                    "runtime": _format_runtime(data.get("runtime")),
                    "genres": [g.get("name", "") for g in (data.get("genres") or [])[:3] if g.get("name")],
                    "tmdb_url": f"https://www.themoviedb.org/movie/{movie_id}",
                }
            except requests.exceptions.RequestException:
                if attempt < 2:
                    time.sleep(0.5 * (2 ** attempt))

    return default


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_movies_metadata(movie_ids: tuple[int, ...], api_key: str) -> dict[int, dict]:
    """Fetch TMDB metadata for multiple movies in parallel on cache miss."""
    if not movie_ids:
        return {}

    results: dict[int, dict] = {}
    max_workers = min(5, len(movie_ids))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_fetch_single_movie, int(mid), api_key): int(mid)
            for mid in movie_ids
        }
        for future in as_completed(futures):
            mid = futures[future]
            try:
                results[mid] = future.result()
            except Exception:
                results[mid] = _fetch_single_movie(mid, "")

    return results


def get_recommendation_rows(
    title: str, movies_df: pd.DataFrame, similarity_matrix, top_n: int
) -> tuple[dict, list[dict]]:
    matches = movies_df.index[movies_df["title"] == title]
    if len(matches) == 0:
        return {}, []

    idx = int(matches[0])
    scores = list(enumerate(similarity_matrix[idx]))
    ranked = sorted(scores, key=lambda item: item[1], reverse=True)[1 : top_n + 1]

    selected_row = {
        "title": str(movies_df.iloc[idx]["title"]),
        "id": int(movies_df.iloc[idx]["id"]),
    }

    recs = []
    for i, sim_score in ranked:
        raw_pct = float(sim_score) * 100
        match_pct = int(round(max(0.0, min(100.0, raw_pct))))
        recs.append(
            {
                "title": str(movies_df.iloc[i]["title"]),
                "id": int(movies_df.iloc[i]["id"]),
                "match_pct": match_pct,
                "raw_score": float(sim_score),
            }
        )

    return selected_row, recs

FALLBACK_POSTER_SVG = """
<div class="poster-fallback">
<svg width="38" height="38" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<rect x="2" y="3" width="20" height="18" rx="2" ry="2"></rect>
<line x1="7" y1="3" x2="7" y2="21"></line>
<line x1="17" y1="3" x2="17" y2="21"></line>
<line x1="2" y1="12" x2="22" y2="12"></line>
<line x1="2" y1="7" x2="7" y2="7"></line>
<line x1="2" y1="17" x2="7" y2="17"></line>
<line x1="17" y1="7" x2="22" y2="7"></line>
<line x1="17" y1="17" x2="22" y2="17"></line>
</svg>
<span>Poster Unavailable</span>
</div>
""".strip()


def render_hero_card(title: str, meta: dict) -> None:
    safe_title = html.escape(title)
    safe_tagline = html.escape(meta.get("tagline") or "")
    safe_overview = html.escape(
        meta.get("overview")
        or "Synopsis is currently unavailable from TMDB for this title."
    )
    backdrop_url = meta.get("backdrop_url") or ""
    poster_url = meta.get("poster_url")
    tmdb_url = html.escape(meta.get("tmdb_url") or "#")

    backdrop_style = f"background-image: url('{html.escape(backdrop_url)}');" if backdrop_url else ""
    poster_html = (
        f'<img src="{html.escape(poster_url)}" alt="{safe_title} poster" loading="lazy" />'
        if poster_url
        else FALLBACK_POSTER_SVG
    )

    pills = []
    if meta.get("rating"):
        pills.append(f'<span class="meta-pill rating">★ {meta["rating"]} / 10</span>')
    if meta.get("year"):
        pills.append(f'<span class="meta-pill">{html.escape(meta["year"])}</span>')
    if meta.get("runtime"):
        pills.append(f'<span class="meta-pill">{html.escape(meta["runtime"])}</span>')
    if meta.get("vote_count"):
        pills.append(f'<span class="meta-pill">{meta["vote_count"]:,} votes</span>')

    genres_html = "".join(
        f'<span class="genre-chip">{html.escape(g)}</span>' for g in meta.get("genres", [])
    )

    tagline_html = f'<p class="hero-tagline">“{safe_tagline}”</p>' if safe_tagline else ""
    meta_html = f'<div class="hero-meta">{"".join(pills)}</div>' if pills else ""
    genre_block = f'<div class="genre-row">{genres_html}</div>' if genres_html else ""

    render_html(
        f"""
        <div class="hero-card">
        <div class="hero-backdrop" style="{backdrop_style}"></div>
        <div class="hero-scrim"></div>
        <div class="hero-content">
        <div class="hero-poster">{poster_html}</div>
        <div>
        <div class="hero-kicker">Currently Selected</div>
        <h2 class="hero-title">{safe_title}</h2>
        {tagline_html}
        {meta_html}
        {genre_block}
        <p class="hero-overview">{safe_overview}</p>
        <a class="hero-link" href="{tmdb_url}" target="_blank" rel="noopener noreferrer">View on TMDB ↗</a>
        </div>
        </div>
        </div>
        """
    )


def render_recommendation_grid(source_title: str, recs: list[dict], metadata_map: dict[int, dict]) -> None:
    count = len(recs)
    if count in (5, 10):
        grid_cls = "cols-5"
    elif count == 8:
        grid_cls = "cols-4"
    else:
        grid_cls = "cols-3"

    render_html(
        f"""
        <div class="section-head">
        <div>
        <h3 class="section-title">Recommended For You</h3>
        <p class="section-sub">Because you selected <strong>{html.escape(source_title)}</strong> — ranked by content similarity</p>
        </div>
        <span class="section-count">{count} Curated Picks</span>
        </div>
        """
    )

    cards_html = []
    for rank, rec in enumerate(recs, start=1):
        meta = metadata_map.get(rec["id"], {})
        safe_title = html.escape(rec["title"])
        tmdb_url = html.escape(meta.get("tmdb_url") or f"https://www.themoviedb.org/movie/{rec['id']}")
        poster_url = meta.get("poster_url")

        poster_inner = (
            f'<img src="{html.escape(poster_url)}" alt="{safe_title} poster" loading="lazy" />'
            if poster_url
            else FALLBACK_POSTER_SVG
        )

        rating_badge = (
            f'<div class="rating-float">★ {meta["rating"]}</div>'
            if meta.get("rating")
            else ""
        )

        meta_parts = []
        if meta.get("year"):
            meta_parts.append(meta["year"])
        if meta.get("genres"):
            meta_parts.append(" • ".join(meta["genres"][:2]))
        card_meta_text = html.escape("  |  ".join(meta_parts)) if meta_parts else "Details via TMDB"

        cards_html.append(
            f"""
            <a class="movie-card" href="{tmdb_url}" target="_blank" rel="noopener noreferrer">
            <div class="poster-wrap">
            {poster_inner}
            <div class="poster-vignette"></div>
            <div class="badge-top-row">
            <span class="rank-badge">#{rank}</span>
            <span class="match-badge">{rec['match_pct']}% Match</span>
            </div>
            {rating_badge}
            </div>
            <div class="card-body">
            <div class="card-title">{safe_title}</div>
            <div class="card-meta">{card_meta_text}</div>
            </div>
            </a>
            """
        )

    render_html(f'<div class="rec-grid {grid_cls}">{"".join(cards_html)}</div>')

    # Clean expandable synopsis drawer
    with st.expander("View Full Synopses & Similarity Breakdown"):
        rows_html = []
        for rank, rec in enumerate(recs, start=1):
            meta = metadata_map.get(rec["id"], {})
            safe_title = html.escape(rec["title"])
            overview = html.escape(meta.get("overview") or "No synopsis available.")
            year = html.escape(meta.get("year") or "—")
            rating = f"★ {meta['rating']}" if meta.get("rating") else "Unrated"
            votes = f"{meta['vote_count']:,} votes" if meta.get("vote_count") else ""
            right_info = "<br/>".join(
                part for part in [f"<strong>{rec['match_pct']}% match</strong> ({rec['raw_score']:.3f})", f"{year} • {rating}", votes] if part
            )
            rows_html.append(
                f"""
                <div class="detail-row">
                <div>
                <div class="detail-title">#{rank} &nbsp;{safe_title}</div>
                <p class="detail-overview">{overview}</p>
                </div>
                <div class="detail-right">{right_info}</div>
                </div>
                """
            )
        render_html("".join(rows_html))


def main() -> None:
    inject_custom_css()
    api_key = get_tmdb_api_key()

    # Header
    render_html(
        """
        <div class="brand-header">
        <h1 class="brand-title">Movies Recommender System</h1>
        <p class="brand-subtitle">Discover films tailored to your taste using similarity modeling and live TMDB metadata.</p>
        <div class="brand-credit">Created by <strong>Chavan Ganesh Datta</strong></div>
        </div>
        """
    )

    # Load model artifacts safely
    try:
        movies_df, similarity_matrix = load_artifacts()
    except Exception as exc:
        st.error(f"Could not initialize movie dataset: {exc}")
        st.stop()

    titles = movies_df["title"].astype(str).tolist()
    if not titles:
        st.warning("No movies were found in `movies.pkl`.")
        st.stop()

    # Initialize session state
    st.session_state.setdefault("selected_movie", titles[0])
    st.session_state.setdefault("top_n", 5)
    st.session_state.setdefault("last_title", None)
    st.session_state.setdefault("last_top_n", 5)

    def handle_surprise() -> None:
        pick = random.choice(titles)
        st.session_state["selected_movie"] = pick
        st.session_state["last_title"] = pick
        st.session_state["last_top_n"] = st.session_state.get("top_n", 5)

    # Elevated search bar
    with st.container(border=True):
        col_select, col_count, col_submit, col_surprise = st.columns(
            [3.2, 0.95, 1.35, 1.05], vertical_alignment="bottom", gap="small"
        )
        with col_select:
            selected_title = st.selectbox(
                "Select a Movie",
                options=titles,
                key="selected_movie",
                placeholder="Type to search a movie...",
            )
        with col_count:
            top_n = st.selectbox(
                "Results",
                options=[5, 6, 8, 10],
                key="top_n",
            )
        with col_submit:
            submitted = st.button("Get Recommendations", type="primary", use_container_width=True)
        with col_surprise:
            st.button("Surprise Me", type="secondary", use_container_width=True, on_click=handle_surprise)

    if submitted:
        st.session_state["last_title"] = selected_title
        st.session_state["last_top_n"] = top_n

    # Live Hero Preview of currently selected movie
    sel_matches = movies_df.index[movies_df["title"] == selected_title]
    if len(sel_matches) > 0:
        selected_id = int(movies_df.iloc[int(sel_matches[0])]["id"])
        selected_meta_map = fetch_movies_metadata((selected_id,), api_key)
        render_hero_card(selected_title, selected_meta_map.get(selected_id, {}))

    # Recommendations Section
    active_title = st.session_state.get("last_title")
    active_top_n = st.session_state.get("last_top_n", 5)

    if active_title:
        with st.spinner("Curating your personalized watchlist..."):
            _, recs = get_recommendation_rows(active_title, movies_df, similarity_matrix, active_top_n)
            rec_ids = tuple(r["id"] for r in recs)
            metadata_map = fetch_movies_metadata(rec_ids, api_key)

        if recs:
            render_recommendation_grid(active_title, recs, metadata_map)
        else:
            st.warning("Could not generate recommendations for the selected movie.")
    else:
        render_html(
            """
            <div class="empty-state">
            <h3>Ready to find your next favorite film?</h3>
            <p>Choose any movie above and click <strong>Get Recommendations</strong> — or hit <strong>Surprise Me</strong> for an instant pick.</p>
            </div>
            """
        )

    render_html(
        """
        <div class="app-footer">
        Built with Streamlit &amp; TMDB API &nbsp;•&nbsp; Designed &amp; Developed by <strong>Chavan Ganesh Datta</strong>
        </div>
        """
    )


if __name__ == "__main__":
    main()