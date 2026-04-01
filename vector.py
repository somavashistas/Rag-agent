from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import pandas as pd
import os
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MovieVectorStore:
    def __init__(self, csv_path: str = "IMDB-Movie-Data.csv", db_location: str = "./chroma_movie_db"):
        self.csv_path = csv_path
        self.db_location = db_location
        self.embeddings = None
        self.vector_store = None
        self.retriever = None

        self._validate_files()
        self._initialize_components()

    def _validate_files(self):
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV file not found at {self.csv_path}")
        logger.info(f"Found CSV file at {self.csv_path}")

    def _initialize_components(self):
        start_time = time.time()

        # Load dataset
        self.df = pd.read_csv(self.csv_path)
        logger.info(f"Loaded {len(self.df)} movies.")

        # Initialize embeddings
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")

        self._initialize_vector_store()

        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})

        logger.info(f"Initialized in {time.time() - start_time:.2f}s")

    def _initialize_vector_store(self):
        add_documents = not os.path.exists(self.db_location)

        documents = []
        ids = []

        if add_documents:
            logger.info("Preparing movie documents...")

            for i, row in self.df.iterrows():
                content = f"""
                Title: {row.get('Title')}
                Genre: {row.get('Genre')}
                Description: {row.get('Description')}
                Director: {row.get('Director')}
                Actors: {row.get('Actors')}
                Year: {row.get('Year')}
                Rating: {row.get('Rating')}
                """

                doc = Document(
                    page_content=content,
                    metadata={
                        "title": row.get("Title"),
                        "rating": row.get("Rating"),
                        "year": row.get("Year"),
                    }
                )

                documents.append(doc)
                ids.append(str(i))

        self.vector_store = Chroma(
            collection_name="movies",
            persist_directory=self.db_location,
            embedding_function=self.embeddings
        )

        if add_documents:
            logger.info("Adding documents to vector DB...")
            self.vector_store.add_documents(documents=documents, ids=ids)
            logger.info(f"Added {len(documents)} movies.")

# Initialize
vector_store = MovieVectorStore()
retriever = vector_store.retriever