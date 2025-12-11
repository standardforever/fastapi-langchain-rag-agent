# from fastapi import APIRouter, Depends, Security
# from fastapi import  File, UploadFile

# from models.heartbeat_models import HeartbeatModel
# from utils.heartbeat import get_heartbeat
# from utils.logging import setup_logger
# from middlewares.trace_id_middleware import get_trace_id
# from service.rag_service import RagService

# logger = setup_logger(__name__)



# router = APIRouter(
# 	prefix="/upload",
# 	tags=["Upload Documents"]
# )



# @router.get("/healthz", response_model=HeartbeatModel)
# async def auth_healthz(trace_id=Depends(get_trace_id)):
# 	heartbeat = await get_heartbeat()
# 	return heartbeat


# @router.post("/uploadfile/")
# async def create_upload_file(file: UploadFile, trace_id=Depends(get_trace_id)):
#     if not file:
#         return {"message": "No upload file sent"}
#     else:
#         return {"filename": file.filename}

from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, status
from typing import Optional

from models.heartbeat_models import HeartbeatModel
from utils.heartbeat import get_heartbeat
from utils.logging import setup_logger
from middlewares.trace_id_middleware import get_trace_id
from service.rag_service import create_rag_service
from schemas.upload_schema import UploadResponse, ErrorResponse
from core.config import settings

logger = setup_logger(__name__)



router = APIRouter(
    prefix="/upload",
    tags=["Upload Documents"]
)


@router.get("/healthz", response_model=HeartbeatModel)
async def upload_healthz(trace_id: str = Depends(get_trace_id)):
    """Health check endpoint"""
    heartbeat = await get_heartbeat()
    return heartbeat


@router.post(
    "/document",
    response_model=UploadResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file"},
        413: {"model": ErrorResponse, "description": "File too large"},
        500: {"model": ErrorResponse, "description": "Processing error"}
    }
)
async def upload_document(
    file: UploadFile = File(..., description="PDF file to upload"),
    user_id: Optional[str] = None,
    collection_name: Optional[str] = None,
    trace_id: str = Depends(get_trace_id)
):
    """
    Upload and process a PDF document for RAG.
    
    This endpoint:
    1. Validates the uploaded PDF file
    2. Extracts text, tables, and optionally performs OCR
    3. Splits content into chunks
    4. Creates embeddings and stores in vector database
    5. Returns processing statistics
    
    Args:
        file: PDF file to process
        user_id: Optional user ID for isolated collections (multi-tenant)
        collection_name: Optional custom collection name
        trace_id: Request trace ID for logging
        
    Returns:
        Processing statistics and collection info
    """
    logger.info(
        f"Document upload started | "
        f"trace_id={trace_id} | "
        f"filename={file.filename} | "
        f"user_id={user_id} | "
        f"collection={collection_name}"
    )
    
    try:
        # Create RAG service for this request
        rag_service = create_rag_service(
            user_id=user_id,
            collection_name=collection_name
        )
        
        # Process the document
        result = await rag_service.process_document(
            file=file,
            collection_name=collection_name
        )

        logger.info(
            f"Document processed successfully | "
            f"trace_id={trace_id} | "
            f"filename={file.filename} | "
            f"chunks={result['chunks_created']} | "
            f"pages={result['pages_loaded']}"
        )
        
        return UploadResponse(
            status="success",
            message=f"Document '{file.filename}' processed successfully",
            filename=result["filename"],
            pages_loaded=result["pages_loaded"],
            chunks_created=result["chunks_created"],
            total_tables=result["total_tables"],
            total_images=result["total_images"],
            ocr_pages=result["ocr_pages"],
            collection_name=result.get("collection_name"),
            vector_store_type=result["vector_store_type"],
            processing_config=result["processing_config"],
            model_configs=result["model_config"],
            collection_info=result.get("collection_info")
        )
        
    except HTTPException:
        # Re-raise FastAPI HTTP exceptions
        raise
        
    except Exception as e:
        logger.error(
            f"Document processing failed | "
            f"trace_id={trace_id} | "
            f"filename={file.filename} | "
            f"error={str(e)}",
            exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process document: {str(e)}"
        )


@router.post(
    "/document/batch",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid files"},
        500: {"model": ErrorResponse, "description": "Processing error"}
    }
)
async def upload_documents_batch(
    files: list[UploadFile] = File(..., description="Multiple PDF files"),
    user_id: Optional[str] = None,
    collection_name: Optional[str] = None,
    trace_id: str = Depends(get_trace_id)
):
    """
    Upload and process multiple PDF documents.
    
    All documents are added to the same collection.
    
    Args:
        files: List of PDF files to process
        user_id: Optional user ID for isolated collections
        collection_name: Optional custom collection name
        trace_id: Request trace ID
        
    Returns:
        List of processing results for each file
    """
    logger.info(
        f"Batch upload started | "
        f"trace_id={trace_id} | "
        f"file_count={len(files)} | "
        f"user_id={user_id}"
    )
    
    results = []
    errors = []
    
    # Create single service for batch
    rag_service = create_rag_service(
        user_id=user_id,
        collection_name=collection_name
    )
    
    for file in files:
        try:
            result = await rag_service.process_document(
                file=file,
                collection_name=collection_name
            )
            results.append({
                "filename": file.filename,
                "status": "success",
                "chunks_created": result["chunks_created"],
                "pages_loaded": result["pages_loaded"]
            })
            
        except Exception as e:
            logger.error(
                f"Failed to process file in batch | "
                f"trace_id={trace_id} | "
                f"filename={file.filename} | "
                f"error={str(e)}"
            )
            errors.append({
                "filename": file.filename,
                "status": "error",
                "error": str(e)
            })
    
    return {
        "status": "completed",
        "total_files": len(files),
        "successful": len(results),
        "failed": len(errors),
        "results": results,
        "errors": errors,
        "collection_name": collection_name or (f"user_{user_id}_docs" if user_id else "documents")
    }


@router.get("/health/qdrant")
async def qdrant_health_check(trace_id: str = Depends(get_trace_id)):
    """
    Check Qdrant vector database health.
    
    Returns:
        Qdrant connection status and collection info
    """
    try:
       
        if not settings.USE_QDRANT:
            return {
                "status": "skipped",
                "message": "Using FAISS, Qdrant not configured"
            }
        
        rag_service = create_rag_service()
        qdrant_service = rag_service.get_qdrant_service()
        
        if not qdrant_service:
            return {
                "status": "error",
                "message": "Qdrant service not initialized"
            }
        
        is_healthy = qdrant_service.health_check()
        collections = qdrant_service.list_collections() if is_healthy else []
        
        return {
            "status": "healthy" if is_healthy else "unhealthy",
            "qdrant_url": settings.QDRANT_URL,
            "collections": collections,
            "collection_count": len(collections)
        }
        
    except Exception as e:
        logger.error(f"Qdrant health check failed | trace_id={trace_id} | error={str(e)}")
        return {
            "status": "error",
            "message": str(e)
        }