"""
Face Recognition Service
"""

import asyncio
import cv2
import numpy as np
from PIL import Image
import io
import face_recognition
import dlib
from typing import Dict, Any, List, Optional, Tuple
import logging
import json
import os

logger = logging.getLogger(__name__)


class FaceRecognitionService:
    """Advanced face recognition service"""
    
    def __init__(self):
        self.known_faces = {}
        self.face_encodings = {}
        self.face_names = {}
        self.initialized = False
    
    async def initialize(self):
        """Initialize face recognition service"""
        try:
            # Load known faces from database or file
            await self._load_known_faces()
            self.initialized = True
            logger.info("Face recognition service initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing face recognition service: {e}")
    
    async def _load_known_faces(self):
        """Load known faces from storage"""
        try:
            # In a real application, this would load from a database
            # For now, we'll use an empty dictionary
            self.known_faces = {}
            self.face_encodings = {}
            self.face_names = {}
        except Exception as e:
            logger.error(f"Error loading known faces: {e}")
    
    async def recognize_faces(self, image_data: bytes) -> List[Dict[str, Any]]:
        """Recognize faces in image"""
        if not self.initialized:
            raise Exception("Face recognition service not initialized")
        
        try:
            # Convert bytes to image
            image = Image.open(io.BytesIO(image_data))
            image_rgb = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Find face locations
            face_locations = face_recognition.face_locations(image_rgb)
            face_encodings = face_recognition.face_encodings(image_rgb, face_locations)
            
            faces = []
            for i, (face_encoding, face_location) in enumerate(zip(face_encodings, face_locations)):
                # Try to match with known faces
                name = "Unknown"
                confidence = 0.0
                
                if self.face_encodings:
                    matches = face_recognition.compare_faces(
                        list(self.face_encodings.values()), 
                        face_encoding
                    )
                    face_distances = face_recognition.face_distance(
                        list(self.face_encodings.values()), 
                        face_encoding
                    )
                    
                    if matches:
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            name = list(self.face_names.values())[best_match_index]
                            confidence = 1 - face_distances[best_match_index]
                
                # Get face landmarks
                landmarks = face_recognition.face_landmarks(image_rgb, [face_location])
                
                # Analyze face attributes
                attributes = await self._analyze_face_attributes(image_rgb, face_location)
                
                faces.append({
                    "id": f"face_{i}",
                    "name": name,
                    "confidence": confidence,
                    "location": {
                        "top": int(face_location[0]),
                        "right": int(face_location[1]),
                        "bottom": int(face_location[2]),
                        "left": int(face_location[3])
                    },
                    "landmarks": landmarks[0] if landmarks else {},
                    "attributes": attributes
                })
            
            return faces
        
        except Exception as e:
            logger.error(f"Error in face recognition: {e}")
            raise
    
    async def _analyze_face_attributes(self, image: np.ndarray, face_location: Tuple) -> Dict[str, Any]:
        """Analyze face attributes like age, gender, emotions"""
        try:
            top, right, bottom, left = face_location
            
            # Extract face region
            face_image = image[top:bottom, left:right]
            
            # Convert to RGB for face_recognition
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            
            # Get face landmarks
            landmarks = face_recognition.face_landmarks(face_rgb)
            
            attributes = {
                "age": "unknown",
                "gender": "unknown",
                "emotion": "neutral",
                "glasses": False,
                "smile": False
            }
            
            if landmarks:
                # Analyze smile
                landmarks_dict = landmarks[0]
                if 'top_lip' in landmarks_dict and 'bottom_lip' in landmarks_dict:
                    top_lip = np.array(landmarks_dict['top_lip'])
                    bottom_lip = np.array(landmarks_dict['bottom_lip'])
                    
                    # Simple smile detection based on lip curvature
                    top_lip_center = np.mean(top_lip, axis=0)
                    bottom_lip_center = np.mean(bottom_lip, axis=0)
                    
                    if bottom_lip_center[1] > top_lip_center[1]:
                        attributes["smile"] = True
                
                # Analyze glasses (simplified)
                if 'left_eye' in landmarks_dict and 'right_eye' in landmarks_dict:
                    left_eye = np.array(landmarks_dict['left_eye'])
                    right_eye = np.array(landmarks_dict['right_eye'])
                    
                    # Simple glasses detection based on eye region analysis
                    left_eye_region = face_image[
                        int(np.min(left_eye[:, 1])):int(np.max(left_eye[:, 1])),
                        int(np.min(left_eye[:, 0])):int(np.max(left_eye[:, 0]))
                    ]
                    
                    # Check for glasses reflection or frame
                    if np.mean(left_eye_region) > 150:  # Bright region might indicate glasses
                        attributes["glasses"] = True
            
            return attributes
        
        except Exception as e:
            logger.error(f"Error analyzing face attributes: {e}")
            return {"age": "unknown", "gender": "unknown", "emotion": "neutral", "glasses": False, "smile": False}
    
    async def add_known_face(self, image_data: bytes, name: str, face_id: Optional[str] = None) -> str:
        """Add a new known face"""
        try:
            # Convert bytes to image
            image = Image.open(io.BytesIO(image_data))
            image_rgb = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Find face locations
            face_locations = face_recognition.face_locations(image_rgb)
            
            if not face_locations:
                raise Exception("No face found in image")
            
            # Use the first face found
            face_location = face_locations[0]
            face_encoding = face_recognition.face_encodings(image_rgb, [face_location])[0]
            
            # Generate face ID if not provided
            if not face_id:
                face_id = f"face_{len(self.known_faces) + 1}"
            
            # Store face data
            self.known_faces[face_id] = {
                "name": name,
                "encoding": face_encoding.tolist(),
                "location": face_location,
                "added_at": "2024-01-01T00:00:00Z"  # In real app, use actual timestamp
            }
            
            self.face_encodings[face_id] = face_encoding
            self.face_names[face_id] = name
            
            # Save to storage (in real app, save to database)
            await self._save_known_faces()
            
            return face_id
        
        except Exception as e:
            logger.error(f"Error adding known face: {e}")
            raise
    
    async def remove_known_face(self, face_id: str) -> bool:
        """Remove a known face"""
        try:
            if face_id in self.known_faces:
                del self.known_faces[face_id]
                del self.face_encodings[face_id]
                del self.face_names[face_id]
                
                # Save to storage
                await self._save_known_faces()
                return True
            
            return False
        
        except Exception as e:
            logger.error(f"Error removing known face: {e}")
            raise
    
    async def _save_known_faces(self):
        """Save known faces to storage"""
        try:
            # In a real application, this would save to a database
            # For now, we'll save to a JSON file
            faces_data = {}
            for face_id, face_data in self.known_faces.items():
                faces_data[face_id] = {
                    "name": face_data["name"],
                    "encoding": face_data["encoding"],
                    "added_at": face_data["added_at"]
                }
            
            with open("known_faces.json", "w") as f:
                json.dump(faces_data, f)
        
        except Exception as e:
            logger.error(f"Error saving known faces: {e}")
    
    async def get_known_faces(self) -> List[Dict[str, Any]]:
        """Get list of known faces"""
        faces = []
        for face_id, face_data in self.known_faces.items():
            faces.append({
                "id": face_id,
                "name": face_data["name"],
                "added_at": face_data["added_at"]
            })
        return faces
    
    async def detect_faces(self, image_data: bytes) -> List[Dict[str, Any]]:
        """Detect faces without recognition"""
        try:
            # Convert bytes to image
            image = Image.open(io.BytesIO(image_data))
            image_rgb = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Find face locations
            face_locations = face_recognition.face_locations(image_rgb)
            
            faces = []
            for i, face_location in enumerate(face_locations):
                faces.append({
                    "id": f"face_{i}",
                    "location": {
                        "top": int(face_location[0]),
                        "right": int(face_location[1]),
                        "bottom": int(face_location[2]),
                        "left": int(face_location[3])
                    },
                    "confidence": 1.0  # Face detection confidence
                })
            
            return faces
        
        except Exception as e:
            logger.error(f"Error in face detection: {e}")
            raise
    
    async def compare_faces(self, image1_data: bytes, image2_data: bytes) -> Dict[str, Any]:
        """Compare two faces"""
        try:
            # Convert bytes to images
            image1 = Image.open(io.BytesIO(image1_data))
            image2 = Image.open(io.BytesIO(image2_data))
            
            image1_rgb = cv2.cvtColor(np.array(image1), cv2.COLOR_RGB2BGR)
            image2_rgb = cv2.cvtColor(np.array(image2), cv2.COLOR_RGB2BGR)
            
            # Find face locations
            face_locations1 = face_recognition.face_locations(image1_rgb)
            face_locations2 = face_recognition.face_locations(image2_rgb)
            
            if not face_locations1 or not face_locations2:
                return {"match": False, "confidence": 0.0, "error": "No faces found in one or both images"}
            
            # Get face encodings
            face_encodings1 = face_recognition.face_encodings(image1_rgb, face_locations1)
            face_encodings2 = face_recognition.face_encodings(image2_rgb, face_locations2)
            
            # Compare faces
            matches = face_recognition.compare_faces(face_encodings1, face_encodings2[0])
            face_distances = face_recognition.face_distance(face_encodings1, face_encodings2[0])
            
            if matches:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    confidence = 1 - face_distances[best_match_index]
                    return {
                        "match": True,
                        "confidence": confidence,
                        "distance": face_distances[best_match_index]
                    }
            
            return {"match": False, "confidence": 0.0, "distance": min(face_distances)}
        
        except Exception as e:
            logger.error(f"Error comparing faces: {e}")
            raise
    
    async def get_face_statistics(self) -> Dict[str, Any]:
        """Get face recognition statistics"""
        return {
            "known_faces_count": len(self.known_faces),
            "service_initialized": self.initialized,
            "supported_features": [
                "face_detection",
                "face_recognition",
                "face_comparison",
                "face_attributes",
                "landmark_detection"
            ]
        }

