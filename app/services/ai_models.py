"""
AI Models Service for Image Processing
"""

import asyncio
import numpy as np
import cv2
from PIL import Image
import io
import torch
import torchvision.transforms as transforms
from transformers import pipeline, BlipProcessor, BlipForConditionalGeneration
import tensorflow as tf
from typing import Dict, Any, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class AIModels:
    """AI Models service for various image processing tasks"""
    
    def __init__(self):
        self.object_detection_model = None
        self.classification_model = None
        self.face_recognition_model = None
        self.style_transfer_model = None
        self.image_generation_model = None
        self.caption_model = None
        
        # Model loading flags
        self.object_detection_loaded = False
        self.classification_loaded = False
        self.face_recognition_loaded = False
        self.style_transfer_loaded = False
        self.image_generation_loaded = False
        self.caption_loaded = False
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
    
    async def initialize(self):
        """Initialize all AI models"""
        logger.info("Initializing AI models...")
        
        # Load models in parallel
        tasks = [
            self._load_object_detection_model(),
            self._load_classification_model(),
            self._load_style_transfer_model(),
            self._load_image_generation_model(),
            self._load_caption_model()
        ]
        
        await asyncio.gather(*tasks, return_exceptions=True)
        logger.info("AI models initialization completed")
    
    async def _load_object_detection_model(self):
        """Load object detection model"""
        try:
            # Using YOLOv5 for object detection
            self.object_detection_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
            self.object_detection_model.to(self.device)
            self.object_detection_loaded = True
            logger.info("Object detection model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading object detection model: {e}")
    
    async def _load_classification_model(self):
        """Load image classification model"""
        try:
            # Using ResNet for image classification
            self.classification_model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=True)
            self.classification_model.eval()
            self.classification_model.to(self.device)
            self.classification_loaded = True
            logger.info("Classification model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading classification model: {e}")
    
    async def _load_style_transfer_model(self):
        """Load style transfer model"""
        try:
            # Using a pre-trained style transfer model
            self.style_transfer_model = torch.hub.load('pytorch/vision:v0.10.0', 'vgg19', pretrained=True)
            self.style_transfer_model.eval()
            self.style_transfer_model.to(self.device)
            self.style_transfer_loaded = True
            logger.info("Style transfer model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading style transfer model: {e}")
    
    async def _load_image_generation_model(self):
        """Load image generation model"""
        try:
            # Using Stable Diffusion for image generation
            from diffusers import StableDiffusionPipeline
            
            self.image_generation_model = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            self.image_generation_model.to(self.device)
            self.image_generation_loaded = True
            logger.info("Image generation model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading image generation model: {e}")
    
    async def _load_caption_model(self):
        """Load image captioning model"""
        try:
            self.caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            self.caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
            self.caption_model.to(self.device)
            self.caption_loaded = True
            logger.info("Caption model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading caption model: {e}")
    
    async def detect_objects(self, image_data: bytes, confidence_threshold: float = 0.5) -> List[Dict[str, Any]]:
        """Detect objects in image"""
        if not self.object_detection_loaded:
            raise Exception("Object detection model not loaded")
        
        try:
            # Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_data))
            
            # Run inference
            results = self.object_detection_model(image)
            
            # Parse results
            detections = []
            for result in results.xyxy[0]:
                x1, y1, x2, y2, confidence, class_id = result.tolist()
                
                if confidence >= confidence_threshold:
                    class_name = self.object_detection_model.names[int(class_id)]
                    
                    detections.append({
                        "class": class_name,
                        "confidence": float(confidence),
                        "bbox": {
                            "x1": float(x1),
                            "y1": float(y1),
                            "x2": float(x2),
                            "y2": float(y2)
                        },
                        "area": float((x2 - x1) * (y2 - y1))
                    })
            
            return detections
        
        except Exception as e:
            logger.error(f"Error in object detection: {e}")
            raise
    
    async def classify_image(self, image_data: bytes, top_k: int = 5) -> List[Dict[str, Any]]:
        """Classify image content"""
        if not self.classification_loaded:
            raise Exception("Classification model not loaded")
        
        try:
            # Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_data))
            
            # Preprocess image
            transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            input_tensor = transform(image).unsqueeze(0).to(self.device)
            
            # Run inference
            with torch.no_grad():
                outputs = self.classification_model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            
            # Get top-k predictions
            top_prob, top_indices = torch.topk(probabilities, top_k)
            
            # Load ImageNet class names
            import json
            with open('imagenet_classes.json', 'r') as f:
                class_names = json.load(f)
            
            classifications = []
            for i in range(top_k):
                class_id = top_indices[i].item()
                confidence = top_prob[i].item()
                class_name = class_names.get(str(class_id), f"Class {class_id}")
                
                classifications.append({
                    "class": class_name,
                    "confidence": confidence,
                    "class_id": class_id
                })
            
            return classifications
        
        except Exception as e:
            logger.error(f"Error in image classification: {e}")
            raise
    
    async def generate_image(self, prompt: str, style: str = "realistic", size: str = "512x512") -> bytes:
        """Generate image from text prompt"""
        if not self.image_generation_loaded:
            raise Exception("Image generation model not loaded")
        
        try:
            # Parse size
            width, height = map(int, size.split('x'))
            
            # Modify prompt based on style
            style_prompts = {
                "realistic": f"photorealistic, high quality, detailed, {prompt}",
                "artistic": f"artistic, painting style, creative, {prompt}",
                "cartoon": f"cartoon style, animated, colorful, {prompt}",
                "abstract": f"abstract art, modern, creative, {prompt}"
            }
            
            final_prompt = style_prompts.get(style, prompt)
            
            # Generate image
            with torch.autocast(self.device):
                image = self.image_generation_model(
                    final_prompt,
                    height=height,
                    width=width,
                    num_inference_steps=50,
                    guidance_scale=7.5
                ).images[0]
            
            # Convert to bytes
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='PNG')
            return img_byte_arr.getvalue()
        
        except Exception as e:
            logger.error(f"Error in image generation: {e}")
            raise
    
    async def transfer_style(self, content_image_data: bytes, style_image_data: bytes) -> bytes:
        """Transfer style from one image to another"""
        if not self.style_transfer_loaded:
            raise Exception("Style transfer model not loaded")
        
        try:
            # Convert bytes to PIL Images
            content_image = Image.open(io.BytesIO(content_image_data))
            style_image = Image.open(io.BytesIO(style_image_data))
            
            # Resize images
            content_image = content_image.resize((512, 512))
            style_image = style_image.resize((512, 512))
            
            # Convert to tensors
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            content_tensor = transform(content_image).unsqueeze(0).to(self.device)
            style_tensor = transform(style_image).unsqueeze(0).to(self.device)
            
            # Simple style transfer (in production, use a proper style transfer model)
            # This is a simplified version
            alpha = 0.3
            stylized_tensor = (1 - alpha) * content_tensor + alpha * style_tensor
            
            # Convert back to image
            stylized_tensor = stylized_tensor.squeeze(0).cpu()
            stylized_tensor = stylized_tensor * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            stylized_tensor = stylized_tensor + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            stylized_tensor = torch.clamp(stylized_tensor, 0, 1)
            
            stylized_image = transforms.ToPILImage()(stylized_tensor)
            
            # Convert to bytes
            img_byte_arr = io.BytesIO()
            stylized_image.save(img_byte_arr, format='PNG')
            return img_byte_arr.getvalue()
        
        except Exception as e:
            logger.error(f"Error in style transfer: {e}")
            raise
    
    async def generate_caption(self, image_data: bytes) -> str:
        """Generate caption for image"""
        if not self.caption_loaded:
            raise Exception("Caption model not loaded")
        
        try:
            # Convert bytes to PIL Image
            image = Image.open(io.BytesIO(image_data))
            
            # Process image
            inputs = self.caption_processor(image, return_tensors="pt").to(self.device)
            
            # Generate caption
            with torch.no_grad():
                out = self.caption_model.generate(**inputs, max_length=50)
            
            caption = self.caption_processor.decode(out[0], skip_special_tokens=True)
            return caption
        
        except Exception as e:
            logger.error(f"Error in caption generation: {e}")
            raise
    
    async def enhance_image_quality(self, image_data: bytes, enhancement_type: str = "auto") -> bytes:
        """Enhance image quality using AI"""
        try:
            # Convert bytes to OpenCV image
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if enhancement_type == "auto":
                # Auto-enhancement based on image analysis
                enhanced = self._auto_enhance(image)
            elif enhancement_type == "denoise":
                enhanced = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            elif enhancement_type == "sharpen":
                kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                enhanced = cv2.filter2D(image, -1, kernel)
            elif enhancement_type == "brightness":
                enhanced = cv2.convertScaleAbs(image, alpha=1.2, beta=30)
            else:
                enhanced = image
            
            # Convert back to bytes
            _, encoded_img = cv2.imencode('.jpg', enhanced)
            return encoded_img.tobytes()
        
        except Exception as e:
            logger.error(f"Error in image enhancement: {e}")
            raise
    
    def _auto_enhance(self, image: np.ndarray) -> np.ndarray:
        """Auto-enhance image based on analysis"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        # Merge channels
        enhanced_lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    @property
    def all_models_loaded(self) -> bool:
        """Check if all models are loaded"""
        return all([
            self.object_detection_loaded,
            self.classification_loaded,
            self.style_transfer_loaded,
            self.image_generation_loaded,
            self.caption_loaded
        ])
    
    async def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        return {
            "object_detection": {
                "loaded": self.object_detection_loaded,
                "model": "YOLOv5s" if self.object_detection_loaded else None
            },
            "classification": {
                "loaded": self.classification_loaded,
                "model": "ResNet50" if self.classification_loaded else None
            },
            "style_transfer": {
                "loaded": self.style_transfer_loaded,
                "model": "VGG19" if self.style_transfer_loaded else None
            },
            "image_generation": {
                "loaded": self.image_generation_loaded,
                "model": "Stable Diffusion" if self.image_generation_loaded else None
            },
            "caption": {
                "loaded": self.caption_loaded,
                "model": "BLIP" if self.caption_loaded else None
            },
            "device": str(self.device),
            "all_loaded": self.all_models_loaded
        }

