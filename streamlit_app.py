"""
Streamlit Dashboard for AI Image Processing
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import json
import requests
import io
from PIL import Image
import cv2
from typing import Dict, Any, List
import base64


def main():
    st.set_page_config(
        page_title="AI Image Processing Dashboard",
        page_icon="🖼️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🖼️ AI Image Processing Dashboard")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Image Upload", "Object Detection", "Face Recognition", "OCR", "Image Enhancement", "Style Transfer", "Image Generation"]
    )
    
    # API base URL
    api_base_url = st.sidebar.text_input("API Base URL", "http://localhost:8000")
    
    if page == "Image Upload":
        image_upload_page(api_base_url)
    elif page == "Object Detection":
        object_detection_page(api_base_url)
    elif page == "Face Recognition":
        face_recognition_page(api_base_url)
    elif page == "OCR":
        ocr_page(api_base_url)
    elif page == "Image Enhancement":
        image_enhancement_page(api_base_url)
    elif page == "Style Transfer":
        style_transfer_page(api_base_url)
    elif page == "Image Generation":
        image_generation_page(api_base_url)


def image_upload_page(api_base_url: str):
    st.header("📁 Image Upload")
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['png', 'jpg', 'jpeg', 'gif', 'bmp'],
        help="Upload an image file to process"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Image information
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Width", image.width)
        with col2:
            st.metric("Height", image.height)
        with col3:
            st.metric("Format", image.format)
        with col4:
            st.metric("Mode", image.mode)
        
        # Store image in session state
        st.session_state.uploaded_image = uploaded_file
        st.success("✅ Image uploaded successfully!")


def object_detection_page(api_base_url: str):
    st.header("🎯 Object Detection")
    
    if 'uploaded_image' not in st.session_state:
        st.warning("Please upload an image first.")
        return
    
    uploaded_file = st.session_state.uploaded_image
    
    # Configuration
    col1, col2 = st.columns(2)
    with col1:
        confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.1)
    with col2:
        if st.button("Detect Objects"):
            with st.spinner("Detecting objects..."):
                try:
                    # Prepare file for API
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data = {"confidence_threshold": confidence_threshold}
                    
                    # Call API
                    response = requests.post(f"{api_base_url}/detect/objects", files=files, data=data)
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"✅ Found {result['count']} objects")
                        
                        # Display results
                        display_object_detection_results(result, uploaded_file)
                    else:
                        st.error(f"Error: {response.status_code}")
                
                except Exception as e:
                    st.error(f"Error detecting objects: {e}")


def display_object_detection_results(result: Dict[str, Any], uploaded_file):
    """Display object detection results"""
    # Load original image
    image = Image.open(uploaded_file)
    
    # Create visualization
    fig = go.Figure()
    
    # Add image
    fig.add_layout_image(
        dict(
            source=image,
            xref="x",
            yref="y",
            x=0,
            y=image.height,
            sizex=image.width,
            sizey=image.height,
            sizing="stretch",
            opacity=0.8,
            layer="below"
        )
    )
    
    # Add bounding boxes
    for detection in result["detections"]:
        bbox = detection["bbox"]
        fig.add_shape(
            type="rect",
            x0=bbox["x1"], y0=bbox["y1"],
            x1=bbox["x2"], y1=bbox["y2"],
            line=dict(color="red", width=2),
        )
        
        # Add label
        fig.add_annotation(
            x=bbox["x1"], y=bbox["y2"],
            text=f"{detection['class']} ({detection['confidence']:.2f})",
            showarrow=False,
            font=dict(color="red", size=12),
            bgcolor="white",
            bordercolor="red",
            borderwidth=1
        )
    
    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        width=image.width,
        height=image.height,
        title="Object Detection Results"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Display detection table
    if result["detections"]:
        st.subheader("Detection Details")
        detections_df = pd.DataFrame(result["detections"])
        st.dataframe(detections_df)


def face_recognition_page(api_base_url: str):
    st.header("👤 Face Recognition")
    
    if 'uploaded_image' not in st.session_state:
        st.warning("Please upload an image first.")
        return
    
    uploaded_file = st.session_state.uploaded_image
    
    if st.button("Recognize Faces"):
        with st.spinner("Recognizing faces..."):
            try:
                # Prepare file for API
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                
                # Call API
                response = requests.post(f"{api_base_url}/recognize/faces", files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"✅ Found {result['count']} faces")
                    
                    # Display results
                    display_face_recognition_results(result, uploaded_file)
                else:
                    st.error(f"Error: {response.status_code}")
            
            except Exception as e:
                st.error(f"Error recognizing faces: {e}")


def display_face_recognition_results(result: Dict[str, Any], uploaded_file):
    """Display face recognition results"""
    # Load original image
    image = Image.open(uploaded_file)
    
    # Create visualization
    fig = go.Figure()
    
    # Add image
    fig.add_layout_image(
        dict(
            source=image,
            xref="x",
            yref="y",
            x=0,
            y=image.height,
            sizex=image.width,
            sizey=image.height,
            sizing="stretch",
            opacity=0.8,
            layer="below"
        )
    )
    
    # Add face bounding boxes
    for face in result["faces"]:
        location = face["location"]
        fig.add_shape(
            type="rect",
            x0=location["left"], y0=location["top"],
            x1=location["right"], y1=location["bottom"],
            line=dict(color="blue", width=2),
        )
        
        # Add label
        fig.add_annotation(
            x=location["left"], y=location["bottom"],
            text=f"{face['name']} ({face['confidence']:.2f})",
            showarrow=False,
            font=dict(color="blue", size=12),
            bgcolor="white",
            bordercolor="blue",
            borderwidth=1
        )
    
    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        width=image.width,
        height=image.height,
        title="Face Recognition Results"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Display face details
    if result["faces"]:
        st.subheader("Face Details")
        for face in result["faces"]:
            with st.expander(f"Face: {face['name']} (Confidence: {face['confidence']:.2f})"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Location:**")
                    st.write(f"Top: {face['location']['top']}")
                    st.write(f"Left: {face['location']['left']}")
                    st.write(f"Bottom: {face['location']['bottom']}")
                    st.write(f"Right: {face['location']['right']}")
                
                with col2:
                    st.write("**Attributes:**")
                    attributes = face.get("attributes", {})
                    st.write(f"Age: {attributes.get('age', 'Unknown')}")
                    st.write(f"Gender: {attributes.get('gender', 'Unknown')}")
                    st.write(f"Emotion: {attributes.get('emotion', 'Unknown')}")
                    st.write(f"Glasses: {'Yes' if attributes.get('glasses', False) else 'No'}")
                    st.write(f"Smile: {'Yes' if attributes.get('smile', False) else 'No'}")


def ocr_page(api_base_url: str):
    st.header("📝 OCR - Text Extraction")
    
    if 'uploaded_image' not in st.session_state:
        st.warning("Please upload an image first.")
        return
    
    uploaded_file = st.session_state.uploaded_image
    
    # Configuration
    col1, col2 = st.columns(2)
    with col1:
        language = st.selectbox("Language", ["en", "pt", "es", "fr", "de", "it", "ru", "zh", "ja", "ko", "ar", "hi"])
    with col2:
        if st.button("Extract Text"):
            with st.spinner("Extracting text..."):
                try:
                    # Prepare file for API
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data = {"language": language}
                    
                    # Call API
                    response = requests.post(f"{api_base_url}/extract/text", files=files, data=data)
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.success("✅ Text extracted successfully!")
                        
                        # Display results
                        display_ocr_results(result, uploaded_file)
                    else:
                        st.error(f"Error: {response.status_code}")
                
                except Exception as e:
                    st.error(f"Error extracting text: {e}")


def display_ocr_results(result: Dict[str, Any], uploaded_file):
    """Display OCR results"""
    # Display extracted text
    st.subheader("Extracted Text")
    st.text_area("Text", result["text"], height=200)
    
    # Display confidence
    st.metric("Confidence", f"{result['confidence']:.2f}")
    
    # Display structured data
    if "structured_data" in result:
        structured_data = result["structured_data"]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if structured_data.get("emails"):
                st.write("**Emails:**")
                for email in structured_data["emails"]:
                    st.write(f"• {email}")
        
        with col2:
            if structured_data.get("phones"):
                st.write("**Phone Numbers:**")
                for phone in structured_data["phones"]:
                    st.write(f"• {phone}")
        
        with col3:
            if structured_data.get("urls"):
                st.write("**URLs:**")
                for url in structured_data["urls"]:
                    st.write(f"• {url}")
    
    # Display bounding boxes
    if result["bounding_boxes"]:
        st.subheader("Text Regions")
        
        # Load original image
        image = Image.open(uploaded_file)
        
        # Create visualization
        fig = go.Figure()
        
        # Add image
        fig.add_layout_image(
            dict(
                source=image,
                xref="x",
                yref="y",
                x=0,
                y=image.height,
                sizex=image.width,
                sizey=image.height,
                sizing="stretch",
                opacity=0.8,
                layer="below"
            )
        )
        
        # Add text bounding boxes
        for bbox in result["bounding_boxes"]:
            bbox_data = bbox["bbox"]
            fig.add_shape(
                type="rect",
                x0=bbox_data["x"], y0=bbox_data["y"],
                x1=bbox_data["x"] + bbox_data["width"], y1=bbox_data["y"] + bbox_data["height"],
                line=dict(color="green", width=2),
            )
            
            # Add text label
            fig.add_annotation(
                x=bbox_data["x"], y=bbox_data["y"] + bbox_data["height"],
                text=bbox["text"][:20] + "..." if len(bbox["text"]) > 20 else bbox["text"],
                showarrow=False,
                font=dict(color="green", size=10),
                bgcolor="white",
                bordercolor="green",
                borderwidth=1
            )
        
        fig.update_layout(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            width=image.width,
            height=image.height,
            title="Text Detection Results"
        )
        
        st.plotly_chart(fig, use_container_width=True)


def image_enhancement_page(api_base_url: str):
    st.header("✨ Image Enhancement")
    
    if 'uploaded_image' not in st.session_state:
        st.warning("Please upload an image first.")
        return
    
    uploaded_file = st.session_state.uploaded_image
    
    # Configuration
    col1, col2 = st.columns(2)
    with col1:
        enhancement_type = st.selectbox("Enhancement Type", ["auto", "denoise", "sharpen", "brightness"])
    with col2:
        if st.button("Enhance Image"):
            with st.spinner("Enhancing image..."):
                try:
                    # Prepare file for API
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data = {"enhancement_type": enhancement_type}
                    
                    # Call API
                    response = requests.post(f"{api_base_url}/enhance/image", files=files, data=data)
                    
                    if response.status_code == 200:
                        st.success("✅ Image enhanced successfully!")
                        
                        # Display enhanced image
                        enhanced_image = Image.open(io.BytesIO(response.content))
                        st.image(enhanced_image, caption="Enhanced Image", use_column_width=True)
                        
                        # Download button
                        st.download_button(
                            label="Download Enhanced Image",
                            data=response.content,
                            file_name=f"enhanced_{uploaded_file.name}",
                            mime="image/jpeg"
                        )
                    else:
                        st.error(f"Error: {response.status_code}")
                
                except Exception as e:
                    st.error(f"Error enhancing image: {e}")


def style_transfer_page(api_base_url: str):
    st.header("🎨 Style Transfer")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Content Image")
        if 'uploaded_image' not in st.session_state:
            st.warning("Please upload a content image first.")
        else:
            content_image = Image.open(st.session_state.uploaded_image)
            st.image(content_image, caption="Content Image", use_column_width=True)
    
    with col2:
        st.subheader("Style Image")
        style_file = st.file_uploader(
            "Upload style image",
            type=['png', 'jpg', 'jpeg'],
            key="style_image"
        )
        
        if style_file is not None:
            style_image = Image.open(style_file)
            st.image(style_image, caption="Style Image", use_column_width=True)
            
            if st.button("Transfer Style"):
                with st.spinner("Transferring style..."):
                    try:
                        # Prepare files for API
                        files = {
                            "content_file": (st.session_state.uploaded_image.name, st.session_state.uploaded_image.getvalue(), st.session_state.uploaded_image.type),
                            "style_file": (style_file.name, style_file.getvalue(), style_file.type)
                        }
                        
                        # Call API (this would need to be implemented)
                        st.info("Style transfer API endpoint needs to be implemented")
                        
                    except Exception as e:
                        st.error(f"Error transferring style: {e}")


def image_generation_page(api_base_url: str):
    st.header("🎨 Image Generation")
    
    # Input form
    with st.form("image_generation_form"):
        prompt = st.text_area("Describe the image you want to generate", placeholder="A beautiful sunset over mountains...")
        
        col1, col2 = st.columns(2)
        with col1:
            style = st.selectbox("Style", ["realistic", "artistic", "cartoon", "abstract"])
        with col2:
            size = st.selectbox("Size", ["512x512", "768x768", "1024x1024"])
        
        submitted = st.form_submit_button("Generate Image")
        
        if submitted and prompt:
            with st.spinner("Generating image..."):
                try:
                    # Prepare data for API
                    data = {
                        "prompt": prompt,
                        "style": style,
                        "size": size
                    }
                    
                    # Call API
                    response = requests.post(f"{api_base_url}/generate/image", data=data)
                    
                    if response.status_code == 200:
                        st.success("✅ Image generated successfully!")
                        
                        # Display generated image
                        generated_image = Image.open(io.BytesIO(response.content))
                        st.image(generated_image, caption=f"Generated: {prompt}", use_column_width=True)
                        
                        # Download button
                        st.download_button(
                            label="Download Generated Image",
                            data=response.content,
                            file_name=f"generated_{prompt[:20]}.png",
                            mime="image/png"
                        )
                    else:
                        st.error(f"Error: {response.status_code}")
                
                except Exception as e:
                    st.error(f"Error generating image: {e}")
        elif submitted and not prompt:
            st.warning("Please enter a prompt for image generation.")


if __name__ == "__main__":
    main()

