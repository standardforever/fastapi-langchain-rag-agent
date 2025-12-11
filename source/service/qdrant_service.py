from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, Filter, FieldCondition, MatchValue
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from utils.logging import setup_logger

logger = setup_logger(__name__)


class QdrantConfig(BaseModel):
    """Configuration for Qdrant connection"""
    url: str = Field(default="http://localhost:6333", description="Qdrant server URL")
    api_key: Optional[str] = Field(default=None, description="Qdrant API key (for cloud)")
    collection_name: str = Field(default="documents", description="Default collection name")
    vector_size: int = Field(default=3072, description="Vector dimensions (3072 for text-embedding-3-large)")
    distance: str = Field(default="cosine", description="Distance metric: cosine, euclid, dot")


class QdrantVectorStoreService:
    """
    Qdrant vector store service for production-ready RAG applications.
    
    Supports:
    - Persistent storage (survives restarts)
    - Multi-user collections
    - Advanced metadata filtering
    - Real-time updates and deletes
    """

    def __init__(
        self,
        openai_api_key: str,
        embedding_model: str = "text-embedding-3-large",
        config: Optional[QdrantConfig] = None
    ) -> None:
        """
        Initialize Qdrant Vector Store Service

        Args:
            openai_api_key: OpenAI API key for embeddings
            embedding_model: OpenAI embedding model to use
            config: Qdrant configuration
        """
        self.openai_api_key = openai_api_key
        self.embedding_model = embedding_model
        self.config = config or QdrantConfig()
        
        # Initialize Qdrant client
        self.client = QdrantClient(
            url=self.config.url,
            api_key=self.config.api_key
        )
        
        # Initialize embeddings
        self._embeddings = OpenAIEmbeddings(
            model=self.embedding_model,
            api_key=self.openai_api_key
        )
        
        # Store for vector stores by collection
        self._vector_stores: Dict[str, QdrantVectorStore] = {}
        
        logger.info(f"Qdrant service initialized: {self.config.url}")

    def _get_distance_metric(self) -> Distance:
        """Convert string distance to Qdrant Distance enum"""
        distance_map = {
            "cosine": Distance.COSINE,
            "euclid": Distance.EUCLID,
            "dot": Distance.DOT
        }
        return distance_map.get(self.config.distance, Distance.COSINE)

    def create_collection(self, collection_name: Optional[str] = None, recreate: bool = False) -> str:
        """
        Create a new collection in Qdrant

        Args:
            collection_name: Name of collection (uses default if None)
            recreate: If True, delete existing collection first

        Returns:
            Collection name
        """
        name = collection_name or self.config.collection_name

        # Check if collection exists
        collections = self.client.get_collections().collections
        exists = any(c.name == name for c in collections)

        if exists and recreate:
            self.client.delete_collection(name)
            logger.info(f"Deleted existing collection: {name}")
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=self.config.vector_size,
                    distance=self._get_distance_metric()
                )
            )
            logger.info(f"Created collection: {name}")
        else:
            logger.info(f"Collection already exists: {name}")

        return name

    def get_embeddings(self) -> OpenAIEmbeddings:
        """Get the embeddings model instance"""
        return self._embeddings

    def create_vector_store(
        self,
        documents: List[Document],
        collection_name: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> QdrantVectorStore:
        """
        Create vector store from documents

        Args:
            documents: List of documents to store
            collection_name: Collection name (auto-generated if None)
            user_id: Optional user ID for multi-tenant setup

        Returns:
            QdrantVectorStore instance
        """
        if not documents:
            raise ValueError("No documents to store")

        # Generate collection name
        if collection_name:
            name = collection_name
        elif user_id:
            name = f"user_{user_id}_docs"
        else:
            name = self.config.collection_name

        # Create collection if needed
        self.create_collection(name, recreate=False)

        # Create vector store
        vector_store = QdrantVectorStore.from_documents(
            documents=documents,
            embedding=self._embeddings,
            url=self.config.url,
            api_key=self.config.api_key,
            collection_name=name,
            force_recreate=False  # Don't delete existing data
        )

        # Cache the vector store
        self._vector_stores[name] = vector_store

        logger.info(f"Created vector store '{name}' with {len(documents)} documents")
        return vector_store

    def get_vector_store(self, collection_name: Optional[str] = None) -> QdrantVectorStore:
        """
        Get existing vector store by collection name

        Args:
            collection_name: Collection name (uses default if None)

        Returns:
            QdrantVectorStore instance
        """
        name = collection_name or self.config.collection_name

        # Return cached if available
        if name in self._vector_stores:
            return self._vector_stores[name]

        # Connect to existing collection
        vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=name,
            embedding=self._embeddings
        )

        self._vector_stores[name] = vector_store
        logger.info(f"Connected to existing vector store: {name}")
        return vector_store

    def add_documents(
        self,
        documents: List[Document],
        collection_name: Optional[str] = None
    ) -> List[str]:
        """
        Add documents to existing collection

        Args:
            documents: Documents to add
            collection_name: Collection name

        Returns:
            List of document IDs
        """
        name = collection_name or self.config.collection_name
        vector_store = self.get_vector_store(name)
        
        ids = vector_store.add_documents(documents)
        logger.info(f"Added {len(documents)} documents to '{name}'")
        return ids

    def delete_documents(
        self,
        ids: List[str],
        collection_name: Optional[str] = None
    ) -> None:
        """
        Delete documents by ID

        Args:
            ids: List of document IDs to delete
            collection_name: Collection name
        """
        name = collection_name or self.config.collection_name
        vector_store = self.get_vector_store(name)
        
        vector_store.delete(ids)
        logger.info(f"Deleted {len(ids)} documents from '{name}'")

    def create_retriever(
        self,
        collection_name: Optional[str] = None,
        search_kwargs: Optional[dict] = None,
        filter_conditions: Optional[Dict[str, Any]] = None
    ):
        """
        Create retriever from vector store

        Args:
            collection_name: Collection name
            search_kwargs: Search parameters (k, score_threshold, etc.)
            filter_conditions: Metadata filters {"field": "value"}

        Returns:
            Retriever instance
        """
        name = collection_name or self.config.collection_name
        vector_store = self.get_vector_store(name)

        search_params = search_kwargs or {"k": 4}

        # Add Qdrant filter if conditions provided
        if filter_conditions:
            qdrant_filter = Filter(
                must=[
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value)
                    )
                    for key, value in filter_conditions.items()
                ]
            )
            search_params["filter"] = qdrant_filter

        retriever = vector_store.as_retriever(search_kwargs=search_params)
        logger.info(f"Created retriever for '{name}' with params: {search_kwargs}")
        return retriever

    def similarity_search(
        self,
        query: str,
        collection_name: Optional[str] = None,
        k: int = 4,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Perform similarity search with optional filtering

        Args:
            query: Search query
            collection_name: Collection name
            k: Number of results
            filter_conditions: Metadata filters

        Returns:
            List of similar documents
        """
        name = collection_name or self.config.collection_name
        vector_store = self.get_vector_store(name)

        # Build filter
        qdrant_filter = None
        if filter_conditions:
            qdrant_filter = Filter(
                must=[
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value)
                    )
                    for key, value in filter_conditions.items()
                ]
            )

        if qdrant_filter:
            results = vector_store.similarity_search(query, k=k, filter=qdrant_filter)
        else:
            results = vector_store.similarity_search(query, k=k)

        return results

    def similarity_search_with_score(
        self,
        query: str,
        collection_name: Optional[str] = None,
        k: int = 4
    ) -> List[tuple]:
        """
        Similarity search with relevance scores

        Args:
            query: Search query
            collection_name: Collection name
            k: Number of results

        Returns:
            List of (document, score) tuples
        """
        name = collection_name or self.config.collection_name
        vector_store = self.get_vector_store(name)
        
        return vector_store.similarity_search_with_score(query, k=k)

    def list_collections(self) -> List[str]:
        """List all collections in Qdrant"""
        collections = self.client.get_collections().collections
        return [c.name for c in collections]

    def delete_collection(self, collection_name: str) -> None:
        """Delete a collection"""
        self.client.delete_collection(collection_name)
        if collection_name in self._vector_stores:
            del self._vector_stores[collection_name]
        logger.info(f"Deleted collection: {collection_name}")

    def get_collection_info(self, collection_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get collection information

        Args:
            collection_name: Collection name

        Returns:
            Collection info dict
        """
        name = collection_name or self.config.collection_name
        
        try:
            info = self.client.get_collection(name)

            count_result = self.client.count(name)

            vector_params = info.config.params.vectors

            vector_size = getattr(vector_params, "size", None) or \
                        getattr(vector_params, "dim", None)

            distance = str(getattr(vector_params, "distance", None))

            return {
                "name": name,
                "vectors_count": count_result.count,
                "points_count": getattr(info, "points_count", count_result.count),
                "status": info.status,
                "vector_size": vector_size,
                "distance": distance
            }

        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {"error": str(e)}


    def health_check(self) -> bool:
        """Check if Qdrant is accessible"""
        try:
            self.client.get_collections()
            return True
        except Exception as e:
            logger.error(f"Qdrant health check failed: {e}")
            return False