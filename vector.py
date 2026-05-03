from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import pandas as pd
import os
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Configurable rating floor (override via env: MIN_RATING=7.0 python main.py) #
# --------------------------------------------------------------------------- #
MIN_RATING = float(os.getenv("MIN_RATING", "7.5"))


class MovieVectorStore:
    def __init__(
        self,
        csv_path: str = "IMDB-Movie-Data.csv",
        db_location: str = "./chroma_movie_db",
    ):
        self.csv_path = csv_path
        self.db_location = db_location
        self.embeddings = None
        self.vector_store = None
        self.retriever = None

        self._validate_files()
        self._initialize_components()

    # ------------------------------------------------------------------ #
    def _validate_files(self):
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        logger.info(f"Found CSV at {self.csv_path}")

    # ------------------------------------------------------------------ #
    def _initialize_components(self):
        start = time.time()

        self.df = pd.read_csv(self.csv_path)
        logger.info(f"Loaded {len(self.df)} movies from CSV.")

        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self._initialize_vector_store()
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 10})

        logger.info(f"Vector store ready in {time.time() - start:.2f}s")

    # ------------------------------------------------------------------ #
    def _build_document(self, row) -> Document:
        """
        Build a rich document string so the embeddings capture as many
        searchable signals as possible (director, actors, genre, etc.).
        """
        title   = row.get("Title", "Unknown")
        genre   = row.get("Genre", "Unknown")
        desc    = row.get("Description", "")
        director = row.get("Director", "Unknown")
        actors  = row.get("Actors", "Unknown")
        year    = row.get("Year", "Unknown")
        rating  = row.get("Rating", "N/A")
        runtime = row.get("Runtime (Minutes)", "N/A")
        revenue = row.get("Revenue (Millions)", "N/A")
        meta    = row.get("Metascore", "N/A")

        content = (
            f"Title: {title}\n"
            f"Year: {year} | Genre: {genre} | Runtime: {runtime} min\n"
            f"Director: {director}\n"
            f"Actors: {actors}\n"
            f"Rating: {rating}/10 | Metascore: {meta} | Revenue: ${revenue}M\n"
            f"Description: {desc}"
        )

        return Document(
            page_content=content,
            metadata={
                "title":   title,
                "rating":  str(rating),   # stored as str by Chroma
                "year":    str(year),
                "genre":   genre,
                "director": director,
            },
        )

    # ------------------------------------------------------------------ #
    def _initialize_vector_store(self):
        needs_seeding = not os.path.exists(self.db_location)

        self.vector_store = Chroma(
            collection_name="movies",
            persist_directory=self.db_location,
            embedding_function=self.embeddings,
        )

        if needs_seeding:
            logger.info("Seeding vector DB — this may take a few minutes …")
            documents = [self._build_document(row) for _, row in self.df.iterrows()]
            ids       = [str(i) for i in range(len(documents))]
            self.vector_store.add_documents(documents=documents, ids=ids)
            logger.info(f"Seeded {len(documents)} movies.")
        else:
            logger.info("Loaded existing vector DB (skipping embed step).")


# --------------------------------------------------------------------------- #
# Helpers used by main.py                                                      #
# --------------------------------------------------------------------------- #

def _safe_rating(doc) -> float:
    """Return numeric rating; 0.0 on any parse error."""
    try:
        return float(doc.metadata.get("rating", 0))
    except (TypeError, ValueError):
        return 0.0


def filter_docs(docs, min_rating: float = MIN_RATING):
    """Keep only docs whose rating meets the threshold."""
    filtered = [d for d in docs if _safe_rating(d) >= min_rating]
    if not filtered:
        logger.warning(
            f"All {len(docs)} docs filtered out (min_rating={min_rating}). "
            "Returning top-rated fallback."
        )
        # Graceful fallback: return the highest-rated doc rather than nothing
        return sorted(docs, key=_safe_rating, reverse=True)[:1]
    return filtered


# Lazy-init so import errors surface cleanly
vector_store = MovieVectorStore()
retriever    = vector_store.retriever
