from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from typing import List, Dict, Any, Optional
from pydantic import AnyUrl
from enum import Enum
from dotenv import load_dotenv
from fastapi import UploadFile, HTTPException
from utils.logging import setup_logger
from core.config import settings
from schemas.pdf_processing_schema import PDFProcessingConfig

# Import Qdrant service
from service.qdrant_service import QdrantVectorStoreService, QdrantConfig

# Setup logger
logger = setup_logger(__name__)

load_dotenv()


class VectorStoreType(str, Enum):
    """Supported vector store types"""
    FAISS = "faiss"
    QDRANT = "qdrant"

class RagService:
    """
    Production-ready RAG service with support for multiple vector stores.
    
    Supports:
    - FAISS (in-memory, fast, good for development)
    - Qdrant (persistent, scalable, good for production)
    """

    def __init__(
        self,
        api_key: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        model_name: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-large",
        pdf_config: Optional[PDFProcessingConfig] = None,
        vector_store_type: VectorStoreType = VectorStoreType.FAISS,
        qdrant_config: Optional[QdrantConfig] = None,
        user_id: Optional[str] = None
    ) -> None:
        """
        Initialize RAG Service

        Args:
            api_key: OpenAI API key
            chunk_size: Size of text chunks for splitting
            chunk_overlap: Overlap between chunks
            model_name: OpenAI model to use for QA
            embedding_model: OpenAI embedding model to use
            pdf_config: PDF processing configuration
            vector_store_type: Type of vector store to use (faiss or qdrant)
            qdrant_config: Qdrant configuration (required if using Qdrant)
            user_id: User ID for multi-tenant Qdrant collections
        """
        self.api_key = api_key
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.pdf_config = pdf_config or PDFProcessingConfig()
        self.vector_store_type = vector_store_type
        self.user_id = user_id

        self.documents: List[Document] = []
        self.vector_store = None
        self.retriever = None
        self.rag_chain = None
        self._llm = None
        self._last_source_documents = []

        # Initialize Qdrant service if using Qdrant
        self._qdrant_service = None
        if vector_store_type == VectorStoreType.QDRANT:
            self._qdrant_service = QdrantVectorStoreService(
                openai_api_key=api_key,
                embedding_model=embedding_model,
                config=qdrant_config or QdrantConfig()
            )

        logger.info(f"RAG Service initialized with {vector_store_type.value} vector store")

    async def document_loader(self, file: UploadFile) -> List[Document]:
        """
        Load PDF document from uploaded file with advanced intelligence extraction

        Args:
            file: Uploaded PDF file

        Returns:
            List of Document objects with rich metadata
        """
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported"
            )
        try:
            content = await file.read()

            max_size = self.pdf_config.max_file_size_mb * 1024 * 1024
            if len(content) > max_size:
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Maximum size is {self.pdf_config.max_file_size_mb}MB"
                )

            logger.info(f"Processing PDF: {file.filename} ({len(content) / 1024:.2f} KB)")

            from utils.pdf_loader import AdvancedPDFIntelligenceLoader

            loader = AdvancedPDFIntelligenceLoader(
                file_bytes=content,
                filename=file.filename,
                enable_ocr=self.pdf_config.enable_ocr,
                enable_images=self.pdf_config.enable_images,
                enable_tables=self.pdf_config.enable_tables,
                enable_layout=self.pdf_config.enable_layout,
                ocr_resolution=self.pdf_config.ocr_resolution
            )

            self.documents = loader.load()

            if not self.documents:
                raise HTTPException(
                    status_code=400,
                    detail="No content extracted from PDF"
                )

            logger.info(f"Extracted {len(self.documents)} pages from PDF")
            return self.documents

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Error processing PDF: {str(e)}"
            )

    def text_splitters(self, documents: Optional[List[Document]] = None) -> List[Document]:
        """
        Split documents into chunks

        Args:
            documents: List of documents to split (uses self.documents if None)

        Returns:
            List of split documents
        """
        docs_to_split = documents or self.documents

        if not docs_to_split:
            raise ValueError("No documents to split. Load documents first.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        split_docs = text_splitter.split_documents(docs_to_split)
        self.documents = split_docs

        logger.info(f"Split into {len(split_docs)} chunks")
        return split_docs

    def embedding_models(self) -> OpenAIEmbeddings:
        """
        Initialize OpenAI embedding model

        Returns:
            OpenAIEmbeddings instance
        """
        if self._qdrant_service:
            return self._qdrant_service.get_embeddings()
        
        return OpenAIEmbeddings(
            model=self.embedding_model,
            api_key=self.api_key
        )

    def vector_stores(
        self,
        documents: Optional[List[Document]] = None,
        collection_name: Optional[str] = None
    ):
        """
        Create vector store from documents (FAISS or Qdrant based on config)

        Args:
            documents: List of documents (uses self.documents if None)
            collection_name: Collection name for Qdrant

        Returns:
            Vector store instance
        """
        docs_to_store = documents or self.documents

        if not docs_to_store:
            raise ValueError("No documents to store. Load and split documents first.")

        if self.vector_store_type == VectorStoreType.QDRANT:
            # Use Qdrant
            self.vector_store = self._qdrant_service.create_vector_store(
                documents=docs_to_store,
                collection_name=collection_name,
                user_id=self.user_id
            )
        else:
            # Use FAISS
            embeddings = self.embedding_models()
            self.vector_store = FAISS.from_documents(docs_to_store, embeddings)

        logger.info(f"Created {self.vector_store_type.value} vector store with {len(docs_to_store)} documents")
        return self.vector_store

    def retrievers(
        self,
        search_kwargs: Optional[dict] = None,
        collection_name: Optional[str] = None,
        filter_conditions: Optional[Dict[str, Any]] = None
    ):
        """
        Create retriever from vector store

        Args:
            search_kwargs: Search parameters (e.g., {"k": 4})
            collection_name: Collection name for Qdrant
            filter_conditions: Metadata filters for Qdrant

        Returns:
            Retriever instance
        """
        search_params = search_kwargs or {"k": 4}

        if self.vector_store_type == VectorStoreType.QDRANT:
            self.retriever = self._qdrant_service.create_retriever(
                collection_name=collection_name,
                search_kwargs=search_params,
                filter_conditions=filter_conditions
            )
        else:
            if not self.vector_store:
                raise ValueError("Vector store not initialized. Create vector store first.")
            self.retriever = self.vector_store.as_retriever(search_kwargs=search_params)

        logger.info(f"Created retriever with params: {search_params}")
        return self.retriever

    def create_rag_chain(self, temperature: float = 0.3):
        """
        Create RAG chain for question answering using modern LCEL pattern

        Args:
            temperature: Model temperature

        Returns:
            LCEL RAG chain
        """
        if not self.retriever:
            raise ValueError("Retriever not initialized. Create retriever first.")

        self._llm = ChatOpenAI(
            model=self.model_name,
            api_key=self.api_key,
            temperature=temperature
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that answers questions based on the provided context.
            
Use only the information from the context to answer the question. If the answer is not in the context, say so clearly.

Context:
{context}"""),
            ("human", "{question}")
        ])

        def format_docs(docs):
            self._last_source_documents = docs
            return "\n\n".join(doc.page_content for doc in docs)

        self.rag_chain = (
            {
                "context": self.retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | self._llm
            | StrOutputParser()
        )

        logger.info(f"Created RAG chain with model: {self.model_name}")
        return self.rag_chain

    async def process_document(
        self,
        file: UploadFile,
        collection_name: Optional[str] = None
    ) -> dict:
        """
        Complete pipeline: load, split, embed, and create retriever

        Args:
            file: Uploaded PDF file
            collection_name: Collection name for Qdrant

        Returns:
            Processing statistics
        """
        docs = await self.document_loader(file)
    
        total_tables = sum(doc.metadata.get("num_tables", 0) for doc in docs)
        total_images = sum(doc.metadata.get("num_images", 0) for doc in docs)
        ocr_pages = sum(1 for doc in docs if doc.metadata.get("has_ocr", False))
        
        split_docs = self.text_splitters(docs)
        self.vector_stores(split_docs, collection_name=collection_name)
        self.retrievers(collection_name=collection_name)
        self.create_rag_chain()

        result = {
            "status": "success",
            "filename": file.filename,
            "pages_loaded": len(docs),
            "chunks_created": len(split_docs),
            "total_tables": total_tables,
            "total_images": total_images,
            "ocr_pages": ocr_pages,
            "vector_store_type": self.vector_store_type.value,
            "processing_config": {
                "ocr_enabled": self.pdf_config.enable_ocr,
                "images_enabled": self.pdf_config.enable_images,
                "tables_enabled": self.pdf_config.enable_tables,
                "layout_enabled": self.pdf_config.enable_layout
            },
            "model_config": {
                "llm_model": self.model_name,
                "embedding_model": self.embedding_model
            }
        }

        # Add Qdrant-specific info
        if self.vector_store_type == VectorStoreType.QDRANT:
            coll_name = collection_name or (f"user_{self.user_id}_docs" if self.user_id else "documents")
            result["collection_name"] = coll_name
            result["collection_info"] = self._qdrant_service.get_collection_info(coll_name)

        return result

    def query(self, question: str, include_metadata: bool = True) -> dict:
        """
        Query the document with optional metadata

        Args:
            question: Question to ask
            include_metadata: Include source metadata in response

        Returns:
            Answer and source documents with metadata
        """
        if not self.rag_chain:
            raise ValueError("RAG chain not initialized. Process a document first.")

        self._last_source_documents = []
        answer = self.rag_chain.invoke(question)

        response = {
            "question": question,
            "answer": answer
        }

        if include_metadata and self._last_source_documents:
            response["source_documents"] = [
                {
                    "content": doc.page_content[:500],
                    "page": doc.metadata.get("page"),
                    "source": doc.metadata.get("source"),
                    "has_tables": doc.metadata.get("num_tables", 0) > 0,
                    "has_images": doc.metadata.get("num_images", 0) > 0,
                    "used_ocr": doc.metadata.get("has_ocr", False)
                }
                for doc in self._last_source_documents
            ]

        return response

    async def aquery(self, question: str, include_metadata: bool = True) -> dict:
        """
        Async query the document with optional metadata

        Args:
            question: Question to ask
            include_metadata: Include source metadata in response

        Returns:
            Answer and source documents with metadata
        """
        if not self.rag_chain:
            raise ValueError("RAG chain not initialized. Process a document first.")

        self._last_source_documents = []
        answer = await self.rag_chain.ainvoke(question)

        response = {
            "question": question,
            "answer": answer
        }

        if include_metadata and self._last_source_documents:
            response["source_documents"] = [
                {
                    "content": doc.page_content[:500],
                    "page": doc.metadata.get("page"),
                    "source": doc.metadata.get("source"),
                    "has_tables": doc.metadata.get("num_tables", 0) > 0,
                    "has_images": doc.metadata.get("num_images", 0) > 0,
                    "used_ocr": doc.metadata.get("has_ocr", False)
                }
                for doc in self._last_source_documents
            ]

        return response

    def query_with_filter(
        self,
        question: str,
        filter_conditions: Dict[str, Any],
        collection_name: Optional[str] = None
    ) -> dict:
        """
        Query with metadata filtering (Qdrant only)

        Args:
            question: Question to ask
            filter_conditions: Metadata filters {"field": "value"}
            collection_name: Collection name

        Returns:
            Answer and source documents
        """
        if self.vector_store_type != VectorStoreType.QDRANT:
            raise ValueError("Filtering is only supported with Qdrant vector store")

        # Create filtered retriever
        filtered_retriever = self._qdrant_service.create_retriever(
            collection_name=collection_name,
            search_kwargs={"k": 4},
            filter_conditions=filter_conditions
        )

        # Temporarily swap retriever
        original_retriever = self.retriever
        self.retriever = filtered_retriever
        self.create_rag_chain()

        # Query
        result = self.query(question)

        # Restore original retriever
        self.retriever = original_retriever
        self.create_rag_chain()

        return result

    def get_document_metadata(self) -> Dict[str, Any]:
        """Get comprehensive metadata about loaded documents"""
        if not self.documents:
            return {"error": "No documents loaded"}

        total_tables = []
        total_images = []

        for doc in self.documents:
            if "tables" in doc.metadata:
                total_tables.extend(doc.metadata["tables"])
            if "images" in doc.metadata:
                total_images.extend(doc.metadata["images"])

        result = {
            "total_pages": len(self.documents),
            "total_chunks": len(self.documents),
            "tables_extracted": len(total_tables),
            "images_extracted": len(total_images),
            "tables": total_tables if self.pdf_config.enable_tables else None,
            "images_count": len(total_images) if self.pdf_config.enable_images else None,
            "vector_store_type": self.vector_store_type.value
        }

        # Add Qdrant collection info
        if self.vector_store_type == VectorStoreType.QDRANT and self._qdrant_service:
            result["collections"] = self._qdrant_service.list_collections()

        return result

    # FAISS-specific methods
    def save_vector_store(self, path: str):
        """Save FAISS vector store to disk"""
        if self.vector_store_type != VectorStoreType.FAISS:
            logger.warning("save_vector_store is only for FAISS. Qdrant persists automatically.")
            return

        if not self.vector_store:
            raise ValueError("No vector store to save")

        self.vector_store.save_local(path)
        logger.info(f"FAISS vector store saved to {path}")

    def load_vector_store(self, path: str):
        """Load FAISS vector store from disk"""
        if self.vector_store_type != VectorStoreType.FAISS:
            logger.warning("load_vector_store is only for FAISS. Use get_vector_store for Qdrant.")
            return

        embeddings = self.embedding_models()
        self.vector_store = FAISS.load_local(
            path,
            embeddings,
            allow_dangerous_deserialization=True
        )
        self.retrievers()
        self.create_rag_chain()
        logger.info(f"FAISS vector store loaded from {path}")

    # Qdrant-specific methods
    def get_qdrant_service(self) -> Optional[QdrantVectorStoreService]:
        """Get the Qdrant service for direct access"""
        return self._qdrant_service

    def list_collections(self) -> List[str]:
        """List all Qdrant collections"""
        if not self._qdrant_service:
            raise ValueError("Qdrant not configured")
        return self._qdrant_service.list_collections()

    def delete_collection(self, collection_name: str):
        """Delete a Qdrant collection"""
        if not self._qdrant_service:
            raise ValueError("Qdrant not configured")
        self._qdrant_service.delete_collection(collection_name)

    def add_documents_to_collection(
        self,
        documents: List[Document],
        collection_name: Optional[str] = None
    ) -> List[str]:
        """Add documents to existing Qdrant collection"""
        if not self._qdrant_service:
            raise ValueError("Qdrant not configured")
        return self._qdrant_service.add_documents(documents, collection_name)

    def health_check(self) -> Dict[str, Any]:
        """Check service health"""
        result = {
            "status": "healthy",
            "vector_store_type": self.vector_store_type.value,
            "rag_chain_ready": self.rag_chain is not None
        }

        if self._qdrant_service:
            result["qdrant_accessible"] = self._qdrant_service.health_check()

        return result






# =============================================================================
# Service Factory
# =============================================================================
def create_rag_service(
    user_id: Optional[str] = None,
    collection_name: Optional[str] = None,
    openai_api_key: Optional[str] = None,
    enable_ocr: Optional[bool] = None,
    enable_tables: Optional[bool] = None,
    max_file_size_mb: Optional[int] = None,
    use_qdrant: Optional[bool] = None,
    qdrant_url: Optional[str] = None,
    qdrant_api_key: Optional[str] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    llm_model: Optional[str] = None,
    embedding_model: Optional[str] = None,
):
    """
    Factory function to create RAG service instances.
    """

    # PDF processing config
    pdf_config = PDFProcessingConfig(
        enable_ocr = enable_ocr if enable_ocr is not None else settings.ENABLE_OCR,
        enable_tables = enable_tables if enable_tables is not None else settings.ENABLE_TABLES,
        enable_images = False,
        enable_layout = False,
        max_file_size_mb = max_file_size_mb if max_file_size_mb is not None else settings.MAX_FILE_SIZE_MB
    )

    # Determine vector store type and config
    resolved_use_qdrant = use_qdrant if use_qdrant is not None else settings.USE_QDRANT

    if resolved_use_qdrant:
        qdrant_config = QdrantConfig(
            url = qdrant_url if qdrant_url is not None else str(settings.QDRANT_URL),
            api_key = qdrant_api_key if qdrant_api_key is not None else settings.QDRANT_API_KEY,
            collection_name = collection_name or "documents",
            vector_size = 3072,
            distance="cosine"
        )
        vector_store_type = VectorStoreType.QDRANT
    else:
        qdrant_config = None
        vector_store_type = VectorStoreType.FAISS

    return RagService(
        api_key = openai_api_key if openai_api_key is not None else settings.OPENAI_API_KEY,
        chunk_size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE,
        chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP,
        model_name = llm_model if llm_model is not None else settings.LLM_MODEL,
        embedding_model = embedding_model if embedding_model is not None else settings.EMBEDDING_MODEL,
        pdf_config = pdf_config,
        vector_store_type = vector_store_type,
        qdrant_config = qdrant_config,
        user_id = user_id
    )