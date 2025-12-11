import io
import base64
import pdfplumber

import pytesseract
from typing import List, Dict, Any

from langchain_core.documents import Document

from utils.logging import setup_logger


logger = setup_logger(__name__)


class AdvancedPDFIntelligenceLoader:
    """
    Full-featured PDF intelligence loader:
    - Text extraction
    - OCR fallback for scanned pages
    - Image extraction (base64)
    - Table extraction as JSON
    - Layout block extraction (lines, words)
    - In-memory operation
    """
    
    def __init__(
        self, 
        file_bytes: bytes, 
        filename: str,
        enable_ocr: bool = True,
        enable_images: bool = True,
        enable_tables: bool = True,
        enable_layout: bool = False,  # Disable by default (can be memory intensive)
        ocr_resolution: int = 300
    ):
        self.file_bytes = file_bytes
        self.filename = filename
        self.enable_ocr = enable_ocr
        self.enable_images = enable_images
        self.enable_tables = enable_tables
        self.enable_layout = enable_layout
        self.ocr_resolution = ocr_resolution
    
    def _extract_images(self, page) -> List[Dict[str, Any]]:
        """Extract images as base64 objects with metadata."""
        if not self.enable_images:
            return []
        
        images = []
        try:
            for img in page.images:
                try:
                    x0, top, x1, bottom = img["x0"], img["top"], img["x1"], img["bottom"]
                    width, height = int(x1 - x0), int(bottom - top)
                    
                    # Skip very small images (likely artifacts)
                    if width < 10 or height < 10:
                        continue
                    
                    # Crop region
                    cropped = page.within_bbox((x0, top, x1, bottom)).to_image(resolution=150)
                    pil_img = cropped.original
                    
                    # Convert to base64
                    buffered = io.BytesIO()
                    pil_img.save(buffered, format="PNG", optimize=True)
                    base64_img = base64.b64encode(buffered.getvalue()).decode()
                    
                    images.append({
                        "bbox": [x0, top, x1, bottom],
                        "width": width,
                        "height": height,
                        "base64": base64_img
                    })
                except Exception as e:
                    logger.warning(f"Failed to extract image: {e}")
                    continue
        except Exception as e:
            logger.error(f"Image extraction error: {e}")
        
        return images
    
    def _extract_tables(self, page) -> List[List[Dict[str, Any]]]:
        """Extract tables as structured JSON."""
        if not self.enable_tables:
            return []
        
        tables = []
        try:
            raw_tables = page.extract_tables()
            for tbl in raw_tables:
                if not tbl or len(tbl) < 2:  # Need at least header + 1 row
                    continue
                
                header = tbl[0]
                rows = tbl[1:]
                
                # Clean up None values in header
                header = [str(h) if h else f"Column_{i}" for i, h in enumerate(header)]
                
                json_table = []
                for row in rows:
                    # Ensure row has same length as header
                    row_data = row + [None] * (len(header) - len(row))
                    json_table.append(dict(zip(header, row_data[:len(header)])))
                
                tables.append(json_table)
        except Exception as e:
            logger.warning(f"Table extraction error: {e}")
        
        return tables
    
    def _perform_ocr(self, page) -> str:
        """Perform OCR on page image."""
        try:
            image = page.to_image(resolution=self.ocr_resolution)
            pil_image = image.original
            text = pytesseract.image_to_string(pil_image)
            return text
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return ""
    
    def _extract_layout(self, page) -> Dict[str, Any]:
        """Extract layout blocks (can be memory intensive)."""
        if not self.enable_layout:
            return {}
        
        try:
            return {
                "chars": page.chars[:100],  # Limit to first 100 chars
                "lines": page.lines[:50],    # Limit to first 50 lines
                "rects": page.rects[:50],    # Limit to first 50 rects
                "words": page.extract_words()[:200]  # Limit to first 200 words
            }
        except Exception as e:
            logger.error(f"Layout extraction error: {e}")
            return {}
    
    def load(self) -> List[Document]:
        """Load and process PDF document."""
        docs = []
        
        try:
            with pdfplumber.open(io.BytesIO(self.file_bytes)) as pdf:
                total_pages = len(pdf.pages)
                
                for page_num, page in enumerate(pdf.pages):
                    logger.info(f"Processing page {page_num + 1}/{total_pages}")
                    
                    # 1 — Try normal text extraction
                    text = page.extract_text()
                    used_ocr = False
                    
                    # 2 — OCR fallback if no text and OCR enabled
                    if self.enable_ocr and (not text or len(text.strip()) < 50):
                        logger.info(f"Using OCR for page {page_num + 1}")
                        ocr_text = self._perform_ocr(page)
                        if ocr_text:
                            text = ocr_text
                            used_ocr = True
                    
                    text = text or ""
                    
                    # 3 — Extract tables
                    tables = self._extract_tables(page)
                    
                    # 4 — Extract images (base64)
                    images = self._extract_images(page)
                    
                    # 5 — Extract layout blocks
                    layout = self._extract_layout(page)
                    
                    # Create metadata
                    metadata = {
                        "source": self.filename,
                        "page": page_num + 1,
                        "total_pages": total_pages,
                        "num_tables": len(tables),
                        "num_images": len(images),
                        "has_ocr": used_ocr,
                        "char_count": len(text),
                    }
                    
                    # Add optional metadata (only if enabled)
                    if self.enable_layout and layout:
                        metadata["layout_blocks"] = layout
                    
                    if self.enable_tables and tables:
                        metadata["tables"] = tables
                    
                    if self.enable_images and images:
                        metadata["images"] = images
                    
                    docs.append(
                        Document(
                            page_content=text,
                            metadata=metadata
                        )
                    )
                
                logger.info(f"Successfully processed {total_pages} pages")
                
        except Exception as e:
            logger.error(f"PDF loading error: {e}")
            raise Exception(f"Failed to load PDF: {str(e)}")
        
        return docs

