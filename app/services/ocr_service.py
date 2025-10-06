"""
OCR (Optical Character Recognition) Service
"""

import asyncio
import cv2
import numpy as np
from PIL import Image
import io
import pytesseract
import easyocr
from typing import Dict, Any, List, Optional, Tuple
import logging
import re
import json

logger = logging.getLogger(__name__)


class OCRService:
    """Advanced OCR service with multiple engines"""
    
    def __init__(self):
        self.tesseract_available = False
        self.easyocr_available = False
        self.initialized = False
        
        # Language mappings
        self.language_mappings = {
            "en": "eng",
            "pt": "por",
            "es": "spa",
            "fr": "fra",
            "de": "deu",
            "it": "ita",
            "ru": "rus",
            "zh": "chi_sim",
            "ja": "jpn",
            "ko": "kor",
            "ar": "ara",
            "hi": "hin"
        }
    
    async def initialize(self):
        """Initialize OCR service"""
        try:
            # Check Tesseract availability
            try:
                pytesseract.get_tesseract_version()
                self.tesseract_available = True
                logger.info("Tesseract OCR available")
            except Exception as e:
                logger.warning(f"Tesseract not available: {e}")
            
            # Initialize EasyOCR
            try:
                self.easyocr_reader = easyocr.Reader(['en'])
                self.easyocr_available = True
                logger.info("EasyOCR available")
            except Exception as e:
                logger.warning(f"EasyOCR not available: {e}")
            
            self.initialized = True
            logger.info("OCR service initialized successfully")
        
        except Exception as e:
            logger.error(f"Error initializing OCR service: {e}")
    
    async def extract_text(self, image_data: bytes, language: str = "en", engine: str = "auto") -> Dict[str, Any]:
        """Extract text from image using OCR"""
        if not self.initialized:
            raise Exception("OCR service not initialized")
        
        try:
            # Convert bytes to image
            image = Image.open(io.BytesIO(image_data))
            
            # Preprocess image for better OCR results
            processed_image = await self._preprocess_image(image)
            
            # Choose OCR engine
            if engine == "auto":
                engine = "easyocr" if self.easyocr_available else "tesseract"
            
            if engine == "tesseract" and self.tesseract_available:
                result = await self._extract_with_tesseract(processed_image, language)
            elif engine == "easyocr" and self.easyocr_available:
                result = await self._extract_with_easyocr(processed_image, language)
            else:
                raise Exception(f"OCR engine {engine} not available")
            
            # Post-process results
            result = await self._post_process_text(result)
            
            return result
        
        except Exception as e:
            logger.error(f"Error in OCR text extraction: {e}")
            raise
    
    async def _preprocess_image(self, image: Image.Image) -> np.ndarray:
        """Preprocess image for better OCR results"""
        try:
            # Convert to OpenCV format
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Convert to grayscale
            gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
            
            # Apply denoising
            denoised = cv2.fastNlMeansDenoising(gray)
            
            # Apply adaptive thresholding
            thresh = cv2.adaptiveThreshold(
                denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            
            # Morphological operations to clean up
            kernel = np.ones((1, 1), np.uint8)
            cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            return cleaned
        
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            return np.array(image)
    
    async def _extract_with_tesseract(self, image: np.ndarray, language: str) -> Dict[str, Any]:
        """Extract text using Tesseract OCR"""
        try:
            # Get Tesseract language code
            tesseract_lang = self.language_mappings.get(language, "eng")
            
            # Configure Tesseract
            config = '--oem 3 --psm 6'
            
            # Extract text with bounding boxes
            data = pytesseract.image_to_data(image, lang=tesseract_lang, config=config, output_type=pytesseract.Output.DICT)
            
            # Extract text
            text = pytesseract.image_to_string(image, lang=tesseract_lang, config=config)
            
            # Process bounding boxes
            bounding_boxes = []
            confidences = []
            
            for i in range(len(data['text'])):
                if int(data['conf'][i]) > 30:  # Filter low confidence detections
                    bounding_boxes.append({
                        "text": data['text'][i],
                        "confidence": int(data['conf'][i]) / 100.0,
                        "bbox": {
                            "x": int(data['left'][i]),
                            "y": int(data['top'][i]),
                            "width": int(data['width'][i]),
                            "height": int(data['height'][i])
                        }
                    })
                    confidences.append(int(data['conf'][i]) / 100.0)
            
            return {
                "text": text.strip(),
                "confidence": np.mean(confidences) if confidences else 0.0,
                "bounding_boxes": bounding_boxes,
                "engine": "tesseract"
            }
        
        except Exception as e:
            logger.error(f"Error with Tesseract OCR: {e}")
            raise
    
    async def _extract_with_easyocr(self, image: np.ndarray, language: str) -> Dict[str, Any]:
        """Extract text using EasyOCR"""
        try:
            # Get EasyOCR language code
            easyocr_lang = language if language in ['en', 'ch_sim', 'ch_tra', 'ja', 'ko'] else 'en'
            
            # Initialize reader for specific language
            reader = easyocr.Reader([easyocr_lang])
            
            # Extract text
            results = reader.readtext(image)
            
            # Process results
            text_parts = []
            bounding_boxes = []
            confidences = []
            
            for (bbox, text, confidence) in results:
                if confidence > 0.3:  # Filter low confidence detections
                    text_parts.append(text)
                    confidences.append(confidence)
                    
                    # Convert bbox format
                    x_coords = [point[0] for point in bbox]
                    y_coords = [point[1] for point in bbox]
                    
                    bounding_boxes.append({
                        "text": text,
                        "confidence": confidence,
                        "bbox": {
                            "x": int(min(x_coords)),
                            "y": int(min(y_coords)),
                            "width": int(max(x_coords) - min(x_coords)),
                            "height": int(max(y_coords) - min(y_coords))
                        }
                    })
            
            return {
                "text": " ".join(text_parts),
                "confidence": np.mean(confidences) if confidences else 0.0,
                "bounding_boxes": bounding_boxes,
                "engine": "easyocr"
            }
        
        except Exception as e:
            logger.error(f"Error with EasyOCR: {e}")
            raise
    
    async def _post_process_text(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Post-process extracted text"""
        try:
            text = result["text"]
            
            # Clean up text
            text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces with single space
            text = text.strip()
            
            # Extract structured information
            structured_data = await self._extract_structured_data(text)
            
            result["text"] = text
            result["structured_data"] = structured_data
            
            return result
        
        except Exception as e:
            logger.error(f"Error post-processing text: {e}")
            return result
    
    async def _extract_structured_data(self, text: str) -> Dict[str, Any]:
        """Extract structured data from text"""
        structured_data = {
            "emails": [],
            "phones": [],
            "urls": [],
            "dates": [],
            "numbers": [],
            "addresses": []
        }
        
        try:
            # Extract emails
            email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            structured_data["emails"] = re.findall(email_pattern, text)
            
            # Extract phone numbers
            phone_pattern = r'(\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})'
            structured_data["phones"] = re.findall(phone_pattern, text)
            
            # Extract URLs
            url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
            structured_data["urls"] = re.findall(url_pattern, text)
            
            # Extract dates
            date_pattern = r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
            structured_data["dates"] = re.findall(date_pattern, text)
            
            # Extract numbers
            number_pattern = r'\b\d+(?:\.\d+)?\b'
            structured_data["numbers"] = re.findall(number_pattern, text)
            
        except Exception as e:
            logger.error(f"Error extracting structured data: {e}")
        
        return structured_data
    
    async def extract_text_from_region(self, image_data: bytes, region: Dict[str, int], language: str = "en") -> Dict[str, Any]:
        """Extract text from a specific region of the image"""
        try:
            # Convert bytes to image
            image = Image.open(io.BytesIO(image_data))
            
            # Crop image to region
            x, y, width, height = region["x"], region["y"], region["width"], region["height"]
            cropped_image = image.crop((x, y, x + width, y + height))
            
            # Convert to bytes
            img_byte_arr = io.BytesIO()
            cropped_image.save(img_byte_arr, format='PNG')
            cropped_data = img_byte_arr.getvalue()
            
            # Extract text from cropped region
            result = await self.extract_text(cropped_data, language)
            
            # Adjust bounding boxes to original image coordinates
            for bbox in result["bounding_boxes"]:
                bbox["bbox"]["x"] += x
                bbox["bbox"]["y"] += y
            
            return result
        
        except Exception as e:
            logger.error(f"Error extracting text from region: {e}")
            raise
    
    async def detect_text_regions(self, image_data: bytes) -> List[Dict[str, Any]]:
        """Detect text regions in image"""
        try:
            # Convert bytes to image
            image = Image.open(io.BytesIO(image_data))
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Convert to grayscale
            gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
            
            # Apply edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours that might contain text
            text_regions = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filter by size (text regions are typically rectangular)
                if w > 20 and h > 10 and w < image.width * 0.8 and h < image.height * 0.8:
                    # Check aspect ratio
                    aspect_ratio = w / h
                    if 0.1 < aspect_ratio < 10:  # Text regions have reasonable aspect ratios
                        text_regions.append({
                            "x": int(x),
                            "y": int(y),
                            "width": int(w),
                            "height": int(h),
                            "area": int(w * h),
                            "aspect_ratio": aspect_ratio
                        })
            
            # Sort by area (largest first)
            text_regions.sort(key=lambda x: x["area"], reverse=True)
            
            return text_regions
        
        except Exception as e:
            logger.error(f"Error detecting text regions: {e}")
            raise
    
    async def get_supported_languages(self) -> List[str]:
        """Get list of supported languages"""
        return list(self.language_mappings.keys())
    
    async def get_ocr_statistics(self) -> Dict[str, Any]:
        """Get OCR service statistics"""
        return {
            "tesseract_available": self.tesseract_available,
            "easyocr_available": self.easyocr_available,
            "service_initialized": self.initialized,
            "supported_languages": await self.get_supported_languages(),
            "supported_features": [
                "text_extraction",
                "region_extraction",
                "text_detection",
                "structured_data_extraction",
                "multi_language_support"
            ]
        }

