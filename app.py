"""
FastAPI Recipient Detection API
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pytesseract
from PIL import Image
import re
import os
import logging
import tempfile
import shutil
from datetime import datetime
from typing import Optional
import uvicorn
import platform
from model import load_default_model

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Recipient Detection API",
    description="API for detecting TO and FROM information from shipping labels",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
MODEL_VERSION = "v1.0"

# Tesseract configuration (auto-detect on Windows)
TESSETACT_PATHS = [
    r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe",
    r"C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe"
]

def ensure_tesseract_available() -> dict:
    """Ensure pytesseract is configured with a valid tesseract executable.
    Returns diagnostics for health endpoint.
    """
    diagnostics = {
        "os": platform.system(),
        "configured": False,
        "path": None,
        "error": None
    }

    try:
        # If on Windows, try common install paths when not already configured
        if platform.system() == "Windows":
            current_cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", None)
            if not current_cmd or not os.path.exists(current_cmd):
                for candidate in TESSETACT_PATHS:
                    if os.path.exists(candidate):
                        pytesseract.pytesseract.tesseract_cmd = candidate
                        diagnostics["path"] = candidate
                        diagnostics["configured"] = True
                        break
            else:
                diagnostics["path"] = current_cmd
                diagnostics["configured"] = os.path.exists(current_cmd)
        else:
            # On non-Windows systems, assume available via PATH
            diagnostics["configured"] = True
    except Exception as e:
        diagnostics["error"] = str(e)

    return diagnostics

# Run Tesseract availability check at import time
TESSERACT_STATUS = ensure_tesseract_available()

# Load lightweight trained model
MODEL = load_default_model()

def validate_image(file: UploadFile) -> bool:
    """Validate uploaded image file"""
    if not file.filename:
        return False
    
    extension = file.filename.split('.')[-1].lower()
    return extension in ALLOWED_EXTENSIONS

def extract_text_from_image(image_path: str) -> Optional[str]:
    """Extract text from image using OCR"""
    try:
        # Quick guard if tesseract isn't configured
        if not TESSERACT_STATUS.get("configured"):
            logger.error("Tesseract is not configured or not found. Please install it and ensure it's on PATH.")
            return None
        # Open and process image
        image = Image.open(image_path)
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Use OCR to extract text with custom config for better accuracy
        custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .,()-/'
        text = pytesseract.image_to_string(image, config=custom_config)
        
        return text.strip()
    except Exception as e:
        logger.error(f"OCR processing failed: {str(e)}")
        return None

def detect_recipient_info(text: str) -> dict:
    """
    Detect 'to' and 'from' information from extracted text
    Enhanced rule-based approach with better pattern matching
    """
    if not text:
        return {
            'to': None,
            'from': None,
            'confidence': 0.0,
            'raw_text': text
        }
    
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    to_recipient = None
    from_sender = None
    confidence = 0.0
    
    # Enhanced patterns for detection
    to_patterns = [
        r'TO\s*[:]\s*(.+)',
        r'TO\s+(.+)',
        r'DELIVER\s+TO\s*[:]\s*(.+)',
        r'RECIPIENT\s*[:]\s*(.+)',
        r'SHIP\s+TO\s*[:]\s*(.+)',
        r'DELIVER\s*[:]\s*(.+)'
    ]
    
    from_patterns = [
        r'FROM\s*[:]\s*(.+)',
        r'FROM\s+(.+)',
        r'SENDER\s*[:]\s*(.+)',
        r'RETURN\s+TO\s*[:]\s*(.+)',
        r'SHIP\s+FROM\s*[:]\s*(.+)',
        r'RETURN\s*[:]\s*(.+)'
    ]
    
    full_text = text.upper()
    
    # Look for explicit TO/FROM labels with higher confidence
    for pattern in to_patterns:
        match = re.search(pattern, full_text, re.IGNORECASE | re.MULTILINE)
        if match:
            to_recipient = match.group(1).strip()
            confidence += 0.5
            logger.info(f"Found TO pattern: {pattern} -> {to_recipient}")
            break
    
    for pattern in from_patterns:
        match = re.search(pattern, full_text, re.IGNORECASE | re.MULTILINE)
        if match:
            from_sender = match.group(1).strip()
            confidence += 0.4
            logger.info(f"Found FROM pattern: {pattern} -> {from_sender}")
            break
    
    # If no explicit labels found, use enhanced heuristics
    if not to_recipient or not from_sender:
        # Look for names and addresses with better patterns
        name_patterns = [
            r'([A-Z][a-z]+(?: [A-Z][a-z]+){1,3})',  # Proper names (2-4 words)
            r'([A-Z]{2,}(?: [A-Z]{2,}){0,2})',      # ALL CAPS names (1-3 words)
        ]
        
        address_indicators = [
            'ST', 'STREET', 'AVE', 'AVENUE', 'RD', 'ROAD', 'LN', 'LANE', 
            'DR', 'DRIVE', 'BLVD', 'BOULEVARD', 'CT', 'COURT', 'PL', 'PLACE',
            'WAY', 'CIRCLE', 'CIR'
        ]
        
        company_indicators = [
            'INC', 'LLC', 'CORP', 'COMPANY', 'CO', 'LTD', 'CORPORATION',
            '.COM', 'SERVICES', 'GROUP', 'ENTERPRISES'
        ]
        
        potential_recipients = []
        potential_companies = []
        
        for i, line in enumerate(lines):
            line_clean = line.strip()
            line_upper = line_clean.upper()
            
            # Skip lines that are clearly addresses or tracking numbers
            if any(indicator in line_upper for indicator in address_indicators):
                continue
            if re.search(r'\d{5}(?:-\d{4})?', line_clean):  # ZIP codes
                continue
            if re.search(r'^[A-Z0-9]{10,}$', line_clean):  # Tracking numbers
                continue
            
            # Check for company names
            if any(indicator in line_upper for indicator in company_indicators):
                potential_companies.append(line_clean)
                confidence += 0.1
                continue
            
            # Check for personal names
            for pattern in name_patterns:
                matches = re.findall(pattern, line_clean)
                for match in matches:
                    if len(match) > 3 and not match.isdigit():
                        potential_recipients.append(match.strip())
                        confidence += 0.2
        
        # Assign recipients based on heuristics
        if potential_recipients and not to_recipient:
            to_recipient = potential_recipients[0]
            confidence += 0.3
            logger.info(f"Heuristic TO: {to_recipient}")
        
        if potential_companies and not from_sender:
            from_sender = potential_companies[0]
            confidence += 0.3
            logger.info(f"Heuristic FROM (company): {from_sender}")
        elif len(potential_recipients) > 1 and not from_sender:
            from_sender = potential_recipients[1]
            confidence += 0.2
            logger.info(f"Heuristic FROM (person): {from_sender}")
    
    # Boost confidence based on text quality and shipping indicators
    shipping_indicators = ['FEDEX', 'UPS', 'USPS', 'DHL', 'AMAZON', 'SHIPPING', 'LABEL']
    if any(indicator in full_text for indicator in shipping_indicators):
        confidence += 0.1
    
    if len(lines) > 5:  # Good amount of text extracted
        confidence += 0.1
    
    # Clean up extracted names
    if to_recipient:
        to_recipient = re.sub(r'[^\w\s.-]', '', to_recipient).strip()
        # Remove common OCR artifacts
        to_recipient = re.sub(r'\s+', ' ', to_recipient)
    
    if from_sender:
        from_sender = re.sub(r'[^\w\s.-]', '', from_sender).strip()
        from_sender = re.sub(r'\s+', ' ', from_sender)
    
    return {
        'to': to_recipient,
        'from': from_sender,
        'confidence': min(confidence, 1.0),
        'raw_text': text
    }

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "service": "Recipient Detection API",
        "version": MODEL_VERSION,
        "endpoints": {
            "identify": "/api/v1/labels/identify (POST)",
            "health": "/health (GET)",
            "docs": "/docs (GET)"
        },
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": MODEL_VERSION,
        "tesseract": {
            "configured": TESSERACT_STATUS.get("configured"),
            "path": TESSERACT_STATUS.get("path"),
            "os": TESSERACT_STATUS.get("os"),
            "error": TESSERACT_STATUS.get("error")
        }
    }

@app.post("/api/v1/labels/identify")
async def identify_recipient(file: UploadFile = File(...)):
    """
    Main API endpoint for recipient detection
    Upload an image file and get TO/FROM information
    """
    try:
        # Validate file
        if not validate_image(file):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "INVALID_IMAGE",
                    "message": "Invalid file type. Only JPG, JPEG, PNG allowed"
                }
            )
        
        # Check file size
        file_size = 0
        content = await file.read()
        file_size = len(content)
        
        if file_size > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail={
                    "error": "FILE_TOO_LARGE",
                    "message": f"File size exceeds {MAX_FILE_SIZE // (1024*1024)}MB limit"
                }
            )
        
        # Reset file pointer
        await file.seek(0)
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            temp_path = tmp_file.name
        
        try:
            # Extract text using OCR
            extracted_text = extract_text_from_image(temp_path)
            
            if not extracted_text:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": "OCR_FAILED",
                        "message": "Failed to extract text from image. Please ensure image is clear and contains readable text."
                    }
                )
            
            logger.info(f"Extracted text (first 100 chars): {extracted_text[:100]}...")
            
            # Detect recipient information via model first, fallback to heuristics
            to_model, from_model, model_conf = MODEL.predict(extracted_text)
            result = detect_recipient_info(extracted_text)
            # Prefer model outputs when available and with reasonable confidence
            to_value = to_model or result['to']
            from_value = from_model or result['from']
            combined_conf = max(model_conf, result['confidence'])
            
            # Check confidence threshold
            if combined_conf < 0.3:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": "LOW_CONFIDENCE",
                        "message": "Unable to detect recipients with sufficient confidence. Please try with a clearer image.",
                        "confidence": round(combined_conf, 2),
                        "extracted_text": extracted_text[:200] + "..." if len(extracted_text) > 200 else extracted_text
                    }
                )
            
            # Post-process for cleaner display
            def strip_cues(val: Optional[str]) -> Optional[str]:
                if not val:
                    return val
                v = re.sub(r"\b(SHIP\s+TO|DELIVER\s+TO|RECIPIENT|TO|FROM|SENDER|RETURN\s+TO)\b[:\s]*","", val, flags=re.IGNORECASE).strip()
                return v

            def titlecase_name(name: str) -> str:
                if not name:
                    return name
                particles = {"de","da","del","della","van","von","der","la","le","du","di","of","the"}
                parts = re.split(r"([\s\-'])", name.strip())
                out = []
                for token in parts:
                    if not token or re.fullmatch(r"[\s\-']", token):
                        out.append(token)
                        continue
                    lower = token.lower()
                    out.append(lower if lower in particles else lower.capitalize())
                return "".join(out)

            def add_periods_to_initials(name: str) -> str:
                def repl(m: re.Match) -> str:
                    return f"{m.group(1)}."
                name = re.sub(r"\b([A-Za-z])\b", repl, name)
                name = re.sub(r"(?<=-)\b([A-Za-z])\b", repl, name)
                return name

            def smart_split_allcaps(value: str, company: bool=False) -> str:
                if not value:
                    return value
                if " " in value:
                    return value
                if re.fullmatch(r"[A-Z]{6,}", value):
                    if company:
                        # Common company words
                        known = ["UNIVERSITY","COLLEGE","INC","LLC","LTD","CORP","COMPANY"]
                        for kw in known:
                            if value.endswith(kw):
                                head = value[: -len(kw)].title().strip()
                                tail = kw
                                return f"{head} {tail.title()}".strip()
                    m = re.match(r"^([A-Z]{2,})([A-Z])([A-Z]{2,})$", value)
                    if m:
                        first, mid, last = m.groups()
                        return f"{first.title()} {mid}. {last.title()}"
                return value

            def clean_person(val: Optional[str]) -> Optional[str]:
                if not val:
                    return val
                v = strip_cues(val)
                v = smart_split_allcaps(v, company=False)
                v = titlecase_name(v)
                v = add_periods_to_initials(v)
                v = re.sub(r"\s+"," ", v).strip()
                return v

            def clean_company(val: Optional[str]) -> Optional[str]:
                if not val:
                    return val
                v = strip_cues(val)
                v = smart_split_allcaps(v, company=True)
                v = titlecase_name(v)
                for suf in ["INC","LLC","LTD","CO","CORP","PLC","UNIVERSITY","COLLEGE"]:
                    v = re.sub(rf"\b{re.escape(suf.title())}\b", suf.title(), v)
                v = re.sub(r"\s+"," ", v).strip()
                return v

            to_display = clean_person(to_value or result['to'])
            from_display = clean_company(from_value or result['from'])

            return {
                "to": to_display or "Not detected",
                "from": from_display or "Not detected",
                "confidence": round(combined_conf, 2),
                "model_version": MODEL_VERSION,
                "timestamp": datetime.now().isoformat()
            }
        
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"API error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "INTERNAL_ERROR",
                "message": "Internal server error occurred"
            }
        )

# if __name__ == "__main__":
#     print("🚀 Starting Recipient Detection API (FastAPI)...")
#     print("📖 API Documentation: http://localhost:8000/docs")
#     print("📋 Alternative Docs: http://localhost:8000/redoc")
#     print("❤️  Health Check: http://localhost:8000/health")
#     print("🔧 Main Endpoint: POST /api/v1/labels/identify")
    
#     uvicorn.run(
#         "app:app",
#         host="0.0.0.0",
#         port=8000,
#         reload=True,
#         log_level="info"
#     )


if __name__ == "__main__":
    print("🚀 Starting Recipient Detection API (FastAPI)...")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("📋 Alternative Docs: http://localhost:8000/redoc")
    print("❤️  Health Check: http://localhost:8000/health")
    print("🔧 Main Endpoint: POST /api/v1/labels/identify")
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,   # changed from 8000 → 8001
        reload=True,
        log_level="info"
    )



