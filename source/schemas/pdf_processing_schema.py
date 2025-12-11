from pydantic import BaseModel, Field

class PDFProcessingConfig(BaseModel):
    """Configuration for PDF processing"""
    enable_ocr: bool = Field(default=True, description="Enable OCR for scanned pages")
    enable_images: bool = Field(default=False, description="Extract images as base64")
    enable_tables: bool = Field(default=True, description="Extract tables as JSON")
    enable_layout: bool = Field(default=False, description="Extract layout information")
    ocr_resolution: int = Field(default=300, ge=150, le=600, description="OCR resolution DPI")
    max_file_size_mb: int = Field(default=50, description="Maximum file size in MB")