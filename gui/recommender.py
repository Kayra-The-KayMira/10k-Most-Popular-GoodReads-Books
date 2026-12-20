from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity


RANDOM_STATE = 42
POSITIVE_THRESHOLD = 4


def find_project_root():
    """Find the project directory containing the dataset folder."""
    here = Path(__file__).resolve()
    candidates = [here.parent, *here.parents]
    for candidate in candidates:
        if (candidate / "dataset").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find the 'dataset' folder. Place gui/ inside the project "
        "root, alongside the dataset/ folder."
    )


def is_useful_tag(tag):
    tag = str(tag).lower().strip()
    tokens = set(re.split(r"[-_\s]+", tag))

    noise_tokens = {
        "read", "reads", "reading", "reread", "rereads",
        "favorite", "favorites", "favourite", "favourites",
        "owned", "own", "bookshelf", "bookclub",
        "audio", "audiobook", "audiobooks", "audible", "audibles",
        "abandoned", "star", "stars", "wishlist", "kindle", "default",
        "library", "borrowed", "currently"
    }
    exact_noise_tags = {
        "books-i-own", "to-read", "currently-reading",
        "read-books", "books-read", "my-books"
    }

    if not tag or tag in exact_noise_tags:
        return False
    if "1001" in tag or tokens.intersection(noise_tokens):
        return False
    if re.search(r"book[-_ ]?club", tag) or "completed-series" in tag:
        return False
    return True


def preprocess_text(text):
    english_stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "been", "but",
        "by", "for", "from", "had", "has", "have", "he", "her",
        "hers", "him", "his", "i", "if", "in", "into", "is", "it",
        "its", "me", "my", "of", "on", "or", "our", "ours", "she",
        "that", "the", "their", "theirs", "them", "they", "this",
        "to", "was", "we", "were", "with", "you", "your"
    }
    tokens = re.findall(r"[^\W_]+", str(text).lower(), flags=re.UNICODE)
    return " ".join(
        token for token in tokens
        if token not in english_stopwords and len(token) > 1
    )


class ContentBasedRecommender:
    """TF-IDF + cosine-similarity personalized book recommender."""

    def __init__(self, dataset_dir=None):
        self.project_root = find_project_root()
        self.dataset_dir = (
            Path(dataset_dir).resolve()
            if dataset_dir else self.project_root / "dataset"
        )
        self.books = None
        self.ratings = None
        self.train_ratings = None
        self.book_profiles = None
        self.tfidf_matrix = None
        self.book_id_to_index = {}

    def load_and_build(self):
        required = ["books.csv", "ratings.csv", "book_tags.csv", "tags.csv"]
        missing = [name for name in required if not (self.dataset_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing files in {self.dataset_dir}: {missing}"
            )

        self.books = pd.read_csv(self.dataset_dir / "books.csv")
        self.ratings = pd.read_csv(self.dataset_dir / "ratings.csv")
        book_tags = pd.read_csv(self.dataset_dir / "book_tags.csv")
        tags = pd.read_csv(self.dataset_dir / "tags.csv")

        # Recreate the same per-user split used in Notebooks 02 and 03.
        train_parts = []
        for _, user_ratings in self.ratings.groupby("user_id", sort=False):
            user_ratings = user_ratings.sample(
                frac=1, random_state=RANDOM_STATE
            )
            if len(user_ratings) >= 2:
                user_train, _ = train_test_split(
                    user_ratings,
                    test_size=0.20,
                    random_state=RANDOM_STATE
                )
                train_parts.append(user_train)
            else:
                train_parts.append(user_ratings)

        self.train_ratings = pd.concat(train_parts).sort_index()

        tag_data = book_tags.drop_duplicates().merge(
            tags, on="tag_id", how="left", validate="many_to_one"
        )
        tag_data["tag_name"] = (
            tag_data["tag_name"].fillna("").astype(str).str.lower().str.strip()
        )

        tag_mapping = {
            "ya": "young-adult",
            "sci-fi": "science-fiction",
            "classic": "classics",
            "vampire": "vampires",
            "dystopian": "dystopia",
            "nonfiction": "non-fiction",
            "favourite": "favorites",
            "favourites": "favorites",
            "children's": "children",
            "clàssics": "classics"
        }
        tag_data["tag_name"] = tag_data["tag_name"].replace(tag_mapping)
        tag_data = tag_data[
            tag_data["tag_name"].apply(is_useful_tag)
        ].copy()

        book_tag_data = tag_data.merge(
            self.books[["book_id", "goodreads_book_id"]],
            on="goodreads_book_id",
            how="inner",
            validate="many_to_one"
        ).drop_duplicates(subset=["book_id", "tag_name"])

        book_tag_text = (
            book_tag_data.groupby("book_id")["tag_name"]
            .agg(lambda values: " ".join(sorted(set(values))))
            .reset_index(name="tags_text")
        )

        self.book_profiles = self.books.merge(
            book_tag_text,
            on="book_id",
            how="left",
            validate="one_to_one"
        )
        self.book_profiles["tags_text"] = (
            self.book_profiles["tags_text"].fillna("")
        )
        self.book_profiles["content"] = (
            self.book_profiles["title"].fillna("").astype(str) + " " +
            self.book_profiles["authors"].fillna("").astype(str) + " " +
            self.book_profiles["tags_text"]
        ).str.strip()
        self.book_profiles["clean_content"] = (
            self.book_profiles["content"].apply(preprocess_text)
        )

        if self.book_profiles["book_id"].duplicated().any():
            raise ValueError("Duplicate book_id values found in book profiles.")
        if (self.book_profiles["clean_content"].str.strip() == "").any():
            raise ValueError("Some books have empty content after preprocessing.")

        vectorizer = TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
        self.tfidf_matrix = vectorizer.fit_transform(
            self.book_profiles["clean_content"]
        )
        self.book_id_to_index = {
            book_id: index
            for index, book_id in enumerate(self.book_profiles["book_id"])
        }
        return self

    def recommend_for_user(self, user_id, top_n=5):
        if self.tfidf_matrix is None:
            raise RuntimeError("Model is not built. Call load_and_build() first.")

        try:
            user_id = int(user_id)
        except (TypeError, ValueError):
            raise ValueError("User ID must be an integer.")

        history = self.train_ratings[
            self.train_ratings["user_id"] == user_id
        ]
        if history.empty:
            raise ValueError(
                f"User ID {user_id} was not found in the training data."
            )

        liked = history[history["rating"] >= POSITIVE_THRESHOLD]
        liked = liked[liked["book_id"].isin(self.book_id_to_index)]
        if liked.empty:
            raise ValueError(
                "This user has no positively rated books (rating 4 or 5) "
                "in the training data."
            )

        liked_indices = np.array(
            [self.book_id_to_index[book_id] for book_id in liked["book_id"]],
            dtype=int
        )
        weights = liked["rating"].to_numpy(dtype=float) - 3.0

        user_profile = self.tfidf_matrix[liked_indices].multiply(
            weights[:, None]
        ).sum(axis=0)
        user_profile = np.asarray(user_profile)
        profile_norm = np.linalg.norm(user_profile)

        if profile_norm == 0:
            raise ValueError("Could not build a preference profile for this user.")

        scores = cosine_similarity(
            user_profile, self.tfidf_matrix
        ).ravel()

        seen_book_ids = set(self.ratings.loc[self.ratings["user_id"] == user_id, "book_id"])
        candidate_mask = ~self.book_profiles["book_id"].isin(
            seen_book_ids
        ).to_numpy()
        candidate_indices = np.flatnonzero(candidate_mask)

        if len(candidate_indices) == 0:
            raise ValueError("No unseen books are available to recommend.")

        ranked_indices = candidate_indices[
            np.argsort(scores[candidate_indices])[::-1]
        ][:top_n]

        results = self.book_profiles.iloc[ranked_indices][
            ["book_id", "title", "authors", "average_rating", "tags_text"]
        ].copy()
        results["similarity_score"] = scores[ranked_indices]
        return results.reset_index(drop=True)
