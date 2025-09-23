
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import pandas as pd
import os
import time
import logging
from typing import List, Dict, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RestaurantReviewVectorStore:
    def __init__(self, csv_path: str = "restaurant_review.csv", db_location: str = "./chroma_langchain_db"):
        """
        Initialize the restaurant review vector store.
        
        Args:
            csv_path: Path to the CSV file containing reviews
            db_location: Directory to store/load the Chroma vector database
        """
        self.csv_path = csv_path
        self.db_location = db_location
        self.embeddings = None
        self.vector_store = None
        self.retriever = None
        
        self._validate_files()
        self._initialize_components()
        
    def _validate_files(self):
        """Validate that required files exist."""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV file not found at {self.csv_path}")
        logger.info(f"Found CSV file at {self.csv_path}")
        
    def _initialize_components(self):
        """Initialize all the components needed for the vector store."""
        start_time = time.time()
        
        # Load and prepare data
        self.df = pd.read_csv(self.csv_path)
        logger.info(f"Loaded {len(self.df)} reviews from CSV.")
        
        # Initialize embeddings
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        logger.info("Initialized Ollama Embeddings model.")
        
        # Create or load vector store
        self._initialize_vector_store()
        
        # Create retriever
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})
        
        logger.info(f"Vector store initialization completed in {time.time() - start_time:.2f} seconds")
        
    def _initialize_vector_store(self):
        """Initialize the Chroma vector store, adding documents if needed."""
        add_documents = not os.path.exists(self.db_location)
        
        # Prepare documents if needed
        documents = []
        ids = []
        
        if add_documents:
            logger.info("Preparing documents for vector store...")
            for i, row in self.df.iterrows():
                document = Document(
                    page_content=row["Title"] + " " + row["Review"],
                    metadata={
                        "rating": row["Rating"],
                        "date": row["Date"],
                        "source": "restaurant_reviews"
                    }
                )
                ids.append(str(i))
                documents.append(document)
        
        # Create vector store
        self.vector_store = Chroma(
            collection_name="restaurant_reviews",
            persist_directory=self.db_location,
            embedding_function=self.embeddings
        )
        
        # Add documents if this is the first run
        if add_documents:
            logger.info("Adding documents to vector store...")
            self.vector_store.add_documents(documents=documents, ids=ids)
            logger.info(f"Added {len(documents)} documents to vector store.")

# Initialize the vector store and retriever when this module is imported
vector_store = RestaurantReviewVectorStore()
retriever = vector_store.retriever
