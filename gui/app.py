from pathlib import Path
import sys

import streamlit as st
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from recommender import ContentBasedRecommender


st.set_page_config(
    page_title="Goodbooks Recommendation System",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource(show_spinner="Recommendation model is loading...")
def load_model():
    model = ContentBasedRecommender()
    model.load_and_build()
    return model


st.title("📚 Goodbooks – Personalized Book Recommendations")
st.write(
    "Enter your Goodbooks user ID to receive five personalized book "
    "recommendations based on books you rated 4 or 5."
)

with st.expander("How does this recommendation system work?"):
    st.markdown(
        """
        1. Your positively rated books are used to build a preference profile.
        2. Book content is represented with TF-IDF vectors.
        3. Cosine similarity measures how closely other books match your profile.
        4. Books you have already rated are excluded.
        5. The five highest-ranked unseen books are displayed.
        """
    )

try:
    recommender = load_model()
    st.success(
        f"Model ready · {len(recommender.book_profiles):,} books available"
    )
except Exception as error:
    st.error(f"Could not load the recommendation model: {error}")
    st.info(
        "Check that the gui folder and dataset folder are inside the same "
        "project directory."
    )
    st.stop()

with st.form("recommendation_form"):
    user_id_input = st.text_input(
        "Goodbooks User ID",
        placeholder="Example: 1"
    )
    submitted = st.form_submit_button(
        "Recommend 5 Books",
        type="primary",
        use_container_width=True
    )

if submitted:
    if not user_id_input.strip():
        st.warning("Please enter a user ID.")
    elif not user_id_input.strip().isdigit():
        st.error("Invalid user ID. Please enter a whole number.")
    else:
        try:
            recommendations = recommender.recommend_for_user(
                int(user_id_input), top_n=5
            )
            st.subheader(f"Recommendations for user {int(user_id_input)}")

            non_genre_tags = {
                "to-buy", "wish-list", "wishlist", "could-not-finish",
                "couldn-t-finish", "couldnt-finish", "did-not-finish",
                "didn-t-finish", "didnt-finish", "dnf", "unfinished",
                "on-hold", "currently-reading", "to-read", "read",
                "reread", "owned", "books-i-own", "book-group",
                "book-club", "ebook", "ebooks", "kindle", "library",
                "audible", "audiobook", "audiobooks", "adult",
                "young-adult", "ya", "children", "childrens",
                "america", "american", "american-lit", "american-literature",
                "english", "female-author", "female-authors",
                "women", "women-authors", "women-writers",
                "top-100", "time-100", "series", "novel", "novels",
                "fiction", "books", "book", "literature", "lit",
                "cultural"
            }

            # Prefer recognizable genres over Goodreads shelf / metadata labels.
            genre_priority = [
                "fantasy", "science-fiction", "sci-fi", "romance",
                "mystery", "thriller", "horror", "historical-fiction",
                "historical", "classics", "classic-fiction", "literary-fiction",
                "contemporary-fiction", "dystopia", "dystopian",
                "adventure", "crime", "comedy", "humor", "satire",
                "drama", "war", "biography", "memoir", "non-fiction",
                "nonfiction", "philosophy", "psychology", "poetry",
                "young-adult-fiction", "children-s-fiction", "graphic-novel"
            ]

            def display_genres(tag_text, limit=6):
                tags = []
                for raw_tag in str(tag_text).split():
                    tag = raw_tag.strip().lower()
                    if not tag or tag in non_genre_tags:
                        continue
                    # Remove list-status / completion tags, even when punctuation
                    # or apostrophe normalization created spelling variants.
                    if any(term in tag for term in (
                        "finish", "wish-list", "wishlist", "to-buy",
                        "to-read", "currently-reading", "book-club",
                        "books-i-own", "owned"
                    )):
                        continue
                    # Hide years, decades, date labels and generic metadata.
                    if any(char.isdigit() for char in tag):
                        continue
                    if tag.endswith(("-books", "-authors", "-writers")):
                        continue
                    if tag not in tags:
                        tags.append(tag)

                preferred = [tag for tag in genre_priority if tag in tags]
                remaining = [tag for tag in tags if tag not in preferred]
                return (preferred + remaining)[:limit]

            for rank, row in recommendations.iterrows():
                with st.container(border=True):
                    left, right = st.columns([0.10, 0.90])
                    with left:
                        st.markdown(f"## {rank + 1}")
                    with right:
                        st.markdown(f"### {row['title']}")
                        st.caption(f"Author(s): {row['authors']}")
                        meta_col1, meta_col2 = st.columns(2)
                        with meta_col1:
                            if pd.notna(row["average_rating"]):
                                st.metric(
                                    "Goodreads rating",
                                    f"{row['average_rating']:.2f} / 5"
                                )
                        with meta_col2:
                            st.metric(
                                "Content similarity",
                                f"{row['similarity_score']:.4f}"
                            )
                        genres = display_genres(row["tags_text"])
                        if genres:
                            st.caption("Main genres / tags")
                            st.write(" · ".join(genres))
                        st.progress(
                            min(max(float(row["similarity_score"]), 0.0), 1.0)
                        )

            st.success("Five recommendations generated successfully.")
        except ValueError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"An unexpected error occurred: {error}")

st.divider()
st.caption(
    "Content-Based Filtering · TF-IDF · Cosine Similarity · Goodbooks-10k"
)
