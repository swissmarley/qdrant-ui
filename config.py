"""
Configuration settings for Qdrant Vector Database Manager
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Qdrant Configuration
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)

# Default embedding model
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "all-MiniLM-L6-v2")

# OpenAI models
OPENAI_EMBEDDING_MODELS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072
}

# Supported file types
SUPPORTED_FILE_TYPES = {
    "application/pdf": "PDF",
    "text/plain": "TXT", 
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "DOCX"
}

# Default processing settings
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_VECTOR_SIZE = 384
DEFAULT_SEARCH_LIMIT = 10

# Streamlit configuration
STREAMLIT_CONFIG = {
    "page_title": "Qdrant Vector Database Manager",
    "page_icon": "🔍",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}
