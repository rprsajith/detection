"""
Streamlit UI for Recipient Detection API
"""

import streamlit as st
import requests
import json
from PIL import Image
import io
import time

# Configuration
API_BASE_URL = "http://localhost:8000"
API_ENDPOINT = f"{API_BASE_URL}/api/v1/labels/identify"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"

# Page configuration
st.set_page_config(
    page_title="📦 Recipient Detection",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

def check_api_status():
    """Check if the FastAPI server is running"""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=3)
        if response.status_code == 200:
            return True, response.json()
        return False, None
    except requests.exceptions.RequestException:
        return False, None

def call_api(image_file):
    """Call the recipient detection API"""
    try:
        files = {"file": ("image.jpg", image_file, "image/jpeg")}
        response = requests.post(API_ENDPOINT, files=files, timeout=30)
        return response.status_code, response.json()
    except requests.exceptions.RequestException as e:
        return None, {"error": "CONNECTION_ERROR", "message": str(e)}

def format_confidence(confidence):
    """Format confidence score with color coding"""
    conf_percent = confidence * 100
    if conf_percent >= 80:
        return f"🟢 **{conf_percent:.1f}%** (High)"
    elif conf_percent >= 60:
        return f"🟡 **{conf_percent:.1f}%** (Medium)"
    else:
        return f"🔴 **{conf_percent:.1f}%** (Low)"

def main():
    # Header
    st.title("📦 Shipping Label Recipient Detection")
    st.markdown("Upload a shipping label image to automatically detect TO and FROM information")
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Settings")
        
        # API Status
        st.subheader("🌐 API Status")
        status_placeholder = st.empty()
        
        # Check API status
        api_online, api_info = check_api_status()
        if api_online:
            status_placeholder.success("✅ API is online")
            if api_info:
                st.json(api_info)
        else:
            status_placeholder.error("❌ API is offline")
            st.warning("Make sure the FastAPI server is running on port 8000")
            st.code("python app.py", language="bash")
        
        st.divider()
        
        # Instructions
        st.subheader("📋 Instructions")
        st.markdown("""
        1. **Start the API server** (if not running)
        2. **Upload an image** of a shipping label
        3. **Click Process** to detect recipients
        4. **View results** with confidence scores
        """)
        
        st.subheader("✅ Supported Formats")
        st.markdown("- JPG/JPEG\n- PNG\n- Max size: 16MB")
        
        st.subheader("🎯 Tips for Best Results")
        st.markdown("""
        - Use clear, high-resolution images
        - Ensure text is readable
        - Avoid blurry or dark images
        - Include full shipping label
        """)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a shipping label image",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of a shipping label (max 16MB)"
        )
        
        # Display uploaded image
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                # Image info
                st.info(f"📊 **File Info:**\n- Name: {uploaded_file.name}\n- Size: {uploaded_file.size / (1024*1024):.2f} MB\n- Dimensions: {image.size[0]} × {image.size[1]}")
                
            except Exception as e:
                st.error(f"Error loading image: {str(e)}")
                uploaded_file = None
    
    with col2:
        st.header("🔍 Detection Results")
        
        if uploaded_file is not None and api_online:
            # Process button
            if st.button("🚀 Process Image", type="primary", use_container_width=True):
                with st.spinner("🔄 Processing image... This may take a few seconds."):
                    # Progress bar
                    progress = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress.progress(i + 1)
                    
                    # Reset file pointer
                    uploaded_file.seek(0)
                    
                    # Call API
                    status_code, result = call_api(uploaded_file)
                    
                    # Clear progress bar
                    progress.empty()
                
                # Display results
                if status_code == 200:
                    st.success("✅ Detection completed successfully!")
                    
                    # Results in cards
                    st.markdown("### 📋 Detected Information")
                    
                    # TO field
                    with st.container():
                        st.markdown("**📦 TO (Recipient):**")
                        if result['to'] != "Not detected":
                            st.success(f"**{result['to']}**")
                        else:
                            st.warning("Not detected")
                    
                    # FROM field
                    with st.container():
                        st.markdown("**📤 FROM (Sender):**")
                        if result['from'] != "Not detected":
                            st.success(f"**{result['from']}**")
                        else:
                            st.warning("Not detected")
                    
                    # Confidence
                    st.markdown("**🎯 Confidence Score:**")
                    st.markdown(format_confidence(result['confidence']))
                    
                    # Additional info
                    with st.expander("🔧 Technical Details"):
                        st.json({
                            "model_version": result.get('model_version', 'N/A'),
                            "timestamp": result.get('timestamp', 'N/A'),
                            "confidence_raw": result['confidence']
                        })
                
                elif status_code == 422:
                    st.warning("⚠️ Low confidence detection")
                    st.error(f"**Error:** {result.get('message', 'Unknown error')}")
                    if 'confidence' in result:
                        st.info(f"Confidence: {format_confidence(result['confidence'])}")
                    
                    if 'extracted_text' in result:
                        with st.expander("🔍 Extracted Text (for debugging)"):
                            st.text(result['extracted_text'])
                
                elif status_code == 400:
                    st.error("❌ Invalid image")
                    st.error(f"**Error:** {result.get('message', 'Invalid image format')}")
                
                else:
                    st.error("❌ Processing failed")
                    st.error(f"**Error:** {result.get('message', 'Unknown error')}")
                    
                    with st.expander("🐛 Debug Information"):
                        st.json(result)
        
        elif uploaded_file is not None and not api_online:
            st.error("❌ Cannot process image - API is offline")
            st.info("Please start the FastAPI server first")
        
        else:
            st.info("👆 Upload an image to begin detection")
    
    # Footer
    st.divider()
    
    # Example images section
    st.header("📸 Example Usage")
    
    example_col1, example_col2, example_col3 = st.columns(3)
    
    with example_col1:
        st.markdown("""
        **✅ Good Image Example:**
        - Clear, readable text
        - High contrast
        - Well-lit
        - Complete label visible
        """)
    
    with example_col2:
        st.markdown("""
        **⚠️ Poor Image Example:**
        - Blurry or pixelated
        - Low contrast
        - Partial label
        - Dark or shadowy
        """)
    
    with example_col3:
        st.markdown("""
        **🔧 API Commands:**
        ```bash
        # Start API server
        python app.py
        
        # Test with curl
        curl -X POST -F "file=@label.jpg" \\
        http://localhost:8000/api/v1/labels/identify
        ```
        """)
    
    # Performance metrics (if available)
    if api_online and api_info:
        st.markdown("---")
        st.markdown("**🚀 API Information:**")
        info_col1, info_col2, info_col3 = st.columns(3)
        with info_col1:
            st.metric("Status", "Online", delta="✅")
        with info_col2:
            st.metric("Version", api_info.get('version', 'N/A'))
        with info_col3:
            st.metric("Endpoint", "http://localhost:8000")

if __name__ == "__main__":
    main()