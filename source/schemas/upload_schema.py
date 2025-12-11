from typing import Optional
from pydantic import BaseModel

class UploadResponse(BaseModel):
    """Response model for document upload"""
    status: str
    message: str
    filename: str
    pages_loaded: int
    chunks_created: int
    total_tables: int
    total_images: int
    ocr_pages: int
    collection_name: Optional[str] = None
    vector_store_type: str
    processing_config: dict
    model_configs: dict
    collection_info: Optional[dict] = None


class ErrorResponse(BaseModel):
    """Error response model"""
    status: str = "error"
    message: str
    detail: Optional[str] = None
