"""
AI-Powered Image Processing API
Features: Object Detection, Face Recognition, Image Enhancement, Style Transfer, OCR
"""

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
import io
import json
from typing import List, Dict, Any, Optional
import asyncio

from app.core.config import settings
from app.core.database import get_db
from app.core.redis_client import get_redis
from app.services.image_processor import ImageProcessor
from app.services.ai_models import AIModels
from app.services.face_recognition import FaceRecognitionService
from app.services.ocr_service import OCRService
from app.api.v1.api import api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    app.state.redis = await get_redis()
    app.state.image_processor = ImageProcessor()
    app.state.ai_models = AIModels()
    app.state.face_recognition = FaceRecognitionService()
    app.state.ocr_service = OCRService()
    
    # Initialize AI models
    await app.state.ai_models.initialize()
    await app.state.face_recognition.initialize()
    await app.state.ocr_service.initialize()
    
    yield
    
    # Shutdown
    await app.state.redis.close()


app = FastAPI(
    title="AI-Powered Image Processing API",
    description="Advanced image processing with AI capabilities including object detection, face recognition, and image enhancement",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_HOSTS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
app.include_router(api_router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "message": "AI-Powered Image Processing API",
        "version": "1.0.0",
        "features": [
            "Object Detection",
            "Face Recognition",
            "Image Enhancement",
            "Style Transfer",
            "OCR (Optical Character Recognition)",
            "Image Classification",
            "Background Removal",
            "Image Generation"
        ]
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": "2024-01-01T00:00:00Z",
        "services": {
            "redis": "connected",
            "ai_models": "loaded",
            "face_recognition": "ready",
            "ocr_service": "ready"
        }
    }


@app.post("/process/image")
async def process_image(
    file: UploadFile = File(...),
    operations: str = Form("[]"),
    db = Depends(get_db)
):
    """Process image with specified operations"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image
        image_data = await file.read()
        
        # Parse operations
        operations_list = json.loads(operations)
        
        # Process image
        processor = app.state.image_processor
        result = await processor.process_image(image_data, operations_list)
        
        return {
            "success": True,
            "operations": operations_list,
            "result": result,
            "filename": file.filename
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/detect/objects")
async def detect_objects(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(0.5),
    db = Depends(get_db)
):
    """Detect objects in image using AI"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_data = await file.read()
        ai_models = app.state.ai_models
        
        # Detect objects
        detections = await ai_models.detect_objects(image_data, confidence_threshold)
        
        return {
            "success": True,
            "detections": detections,
            "count": len(detections),
            "filename": file.filename
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error detecting objects: {str(e)}")


@app.post("/recognize/faces")
async def recognize_faces(
    file: UploadFile = File(...),
    db = Depends(get_db)
):
    """Recognize faces in image"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_data = await file.read()
        face_service = app.state.face_recognition
        
        # Recognize faces
        faces = await face_service.recognize_faces(image_data)
        
        return {
            "success": True,
            "faces": faces,
            "count": len(faces),
            "filename": file.filename
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error recognizing faces: {str(e)}")


@app.post("/extract/text")
async def extract_text(
    file: UploadFile = File(...),
    language: str = Form("en"),
    db = Depends(get_db)
):
    """Extract text from image using OCR"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_data = await file.read()
        ocr_service = app.state.ocr_service
        
        # Extract text
        text_result = await ocr_service.extract_text(image_data, language)
        
        return {
            "success": True,
            "text": text_result["text"],
            "confidence": text_result["confidence"],
            "bounding_boxes": text_result["bounding_boxes"],
            "filename": file.filename
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error extracting text: {str(e)}")


@app.post("/enhance/image")
async def enhance_image(
    file: UploadFile = File(...),
    enhancement_type: str = Form("auto"),
    db = Depends(get_db)
):
    """Enhance image quality"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_data = await file.read()
        processor = app.state.image_processor
        
        # Enhance image
        enhanced_image = await processor.enhance_image(image_data, enhancement_type)
        
        # Return enhanced image
        return StreamingResponse(
            io.BytesIO(enhanced_image),
            media_type="image/jpeg",
            headers={"Content-Disposition": f"attachment; filename=enhanced_{file.filename}"}
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error enhancing image: {str(e)}")


@app.post("/remove/background")
async def remove_background(
    file: UploadFile = File(...),
    db = Depends(get_db)
):
    """Remove background from image"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_data = await file.read()
        processor = app.state.image_processor
        
        # Remove background
        result_image = await processor.remove_background(image_data)
        
        # Return result image
        return StreamingResponse(
            io.BytesIO(result_image),
            media_type="image/png",
            headers={"Content-Disposition": f"attachment; filename=no_bg_{file.filename}"}
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error removing background: {str(e)}")


@app.post("/classify/image")
async def classify_image(
    file: UploadFile = File(...),
    top_k: int = Form(5),
    db = Depends(get_db)
):
    """Classify image content"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_data = await file.read()
        ai_models = app.state.ai_models
        
        # Classify image
        classifications = await ai_models.classify_image(image_data, top_k)
        
        return {
            "success": True,
            "classifications": classifications,
            "filename": file.filename
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error classifying image: {str(e)}")


@app.post("/generate/image")
async def generate_image(
    prompt: str = Form(...),
    style: str = Form("realistic"),
    size: str = Form("512x512"),
    db = Depends(get_db)
):
    """Generate image from text prompt"""
    try:
        ai_models = app.state.ai_models
        
        # Generate image
        generated_image = await ai_models.generate_image(prompt, style, size)
        
        # Return generated image
        return StreamingResponse(
            io.BytesIO(generated_image),
            media_type="image/png",
            headers={"Content-Disposition": f"attachment; filename=generated_{prompt[:20]}.png"}
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating image: {str(e)}")


@app.get("/models/status")
async def get_models_status():
    """Get status of AI models"""
    ai_models = app.state.ai_models
    return {
        "models": {
            "object_detection": ai_models.object_detection_loaded,
            "image_classification": ai_models.classification_loaded,
            "face_recognition": ai_models.face_recognition_loaded,
            "style_transfer": ai_models.style_transfer_loaded,
            "image_generation": ai_models.image_generation_loaded
        },
        "status": "ready" if ai_models.all_models_loaded else "loading"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )

