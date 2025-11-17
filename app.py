import streamlit as st
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import pandas as pd
import numpy as np
import PyPDF2
from docx import Document
import tempfile
import uuid
from typing import List, Dict, Any
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import openai
from config import OPENAI_EMBEDDING_MODELS

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Qdrant Vector Database Manager",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

class QdrantManager:
    def __init__(self):
        self.client = None
        self.embedder = None
        self.embedding_model = None
        self.connected = False
        
    def connect(self, host: str, port: int, api_key: str = None, use_https: bool = False):
        """Connect to Qdrant instance"""
        try:
            params = {"api_key": api_key} if api_key else {}
            
            if "://" in host:
                # User provided a full URL
                params["url"] = host
                if port != 6333: # If port is not default, append it if not already in url
                    if f":{port}" not in host.split("://")[1]:
                        st.warning(f"Port {port} is specified but a full URL is provided. The port in the URL will be used.")
            else:
                # Use host, port, and https flag
                params["host"] = host
                params["port"] = port
                if use_https:
                    params["https"] = True

            self.client = QdrantClient(**params)
            # Test connection
            self.client.get_collections()
            self.connected = True
            return True
        except Exception as e:
            st.error(f"Connection failed: {str(e)}")
            return False
    
    def initialize_embedder(self, model_name: str, openai_api_key: str = None):
        """Initialize the selected embedding model"""
        self.embedding_model = model_name
        
        if model_name == "TF-IDF":
            try:
                self.embedder = TfidfVectorizer(
                    max_features=1000,
                    stop_words='english',
                    ngram_range=(1, 2)
                )
                return True
            except Exception as e:
                st.error(f"Failed to load TF-IDF vectorizer: {str(e)}")
                return False
        elif model_name in OPENAI_EMBEDDING_MODELS:
            if not openai_api_key:
                st.error("OpenAI API key is required for this model.")
                return False
            try:
                self.embedder = openai.OpenAI(api_key=openai_api_key)
                # Test connection by making a dummy call
                self.embedder.embeddings.create(input=["test"], model=model_name)
                return True
            except Exception as e:
                st.error(f"Failed to initialize OpenAI model: {str(e)}")
                return False
        else:
            st.error(f"Unknown model: {model_name}")
            return False

    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings for a list of texts"""
        if self.embedding_model == "TF-IDF":
            return self.embedder.transform(texts).toarray()
        elif self.embedding_model in OPENAI_EMBEDDING_MODELS:
            response = self.embedder.embeddings.create(input=texts, model=self.embedding_model)
            return np.array([item.embedding for item in response.data])
    
    def get_collections(self):
        """Get list of collections"""
        if not self.connected:
            return []
        try:
            collections = self.client.get_collections()
            return [col.name for col in collections.collections]
        except Exception as e:
            st.error(f"Failed to get collections: {str(e)}")
            return []
    
    def create_collection(self, name: str, vector_size: int = 1000):
        """Create a new collection"""
        if not self.connected:
            return False
        try:
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
            return True
        except Exception as e:
            st.error(f"Failed to create collection: {str(e)}")
            return False
    
    def delete_collection(self, name: str):
        """Delete a collection"""
        if not self.connected:
            return False
        try:
            self.client.delete_collection(name)
            return True
        except Exception as e:
            st.error(f"Failed to delete collection: {str(e)}")
            return False
    
    def extract_text_from_file(self, file_path: str, file_type: str) -> str:
        """Extract text from uploaded file"""
        try:
            if file_type == "application/pdf":
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text = ""
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
                return text
            elif file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                doc = Document(file_path)
                text = ""
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"
                return text
            elif file_type == "text/plain":
                with open(file_path, 'r', encoding='utf-8') as file:
                    return file.read()
            else:
                return ""
        except Exception as e:
            st.error(f"Failed to extract text: {str(e)}")
            return ""
    
    def process_documents(self, files: List, collection_name: str, chunk_size: int = 1000):
        """Process uploaded documents and store vectors"""
        if not self.connected or not self.embedder:
            st.error("Not connected to Qdrant or embedder not initialized")
            return False
        
        try:
            points = []
            all_texts = []
            
            # First pass: extract all texts
            for uploaded_file in files:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                # Extract text
                text = self.extract_text_from_file(tmp_file_path, uploaded_file.type)
                os.unlink(tmp_file_path)  # Clean up temp file
                
                if not text.strip():
                    st.warning(f"No text extracted from {uploaded_file.name}")
                    continue
                
                # Split text into chunks
                chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
                all_texts.extend(chunks)
            
            if not all_texts:
                st.error("No text extracted from any files")
                return False
            
            # Fit TF-IDF vectorizer if using it
            if self.embedding_model == "TF-IDF":
                self.embedder.fit(all_texts)

            # Create and upload points
            batch_size = 100 # Process in batches
            for i in range(0, len(all_texts), batch_size):
                batch_texts = all_texts[i:i+batch_size]
                batch_vectors = self.get_embeddings(batch_texts)

                points = []
                for j, (text, vector) in enumerate(zip(batch_texts, batch_vectors)):
                    # This part is tricky as we don't have file context here.
                    # For simplicity, we'll just store the text.
                    # A more robust solution would map chunks back to files.
                    point = PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector.tolist(),
                        payload={
                            "text": text,
                        }
                    )
                    points.append(point)
                
                if points:
                    self.client.upsert(
                        collection_name=collection_name,
                        points=points
                    )
            
            st.success(f"Successfully processed and uploaded {len(all_texts)} chunks from {len(files)} files.")
            return True
            
        except Exception as e:
            st.error(f"Failed to process documents: {str(e)}")
            return False
    
    def search_vectors(self, collection_name: str, query: str, limit: int = 10):
        """Search for similar vectors"""
        if not self.connected or not self.embedder:
            return []
        
        try:
            # Transform query using the selected embedder
            query_vector = self.get_embeddings([query])[0]
            
            results = self.client.search(
                collection_name=collection_name,
                query_vector=query_vector.tolist(),
                limit=limit
            )
            return results
        except Exception as e:
            st.error(f"Search failed: {str(e)}")
            return []

def main():
    st.title("🔍 Qdrant Vector Database Manager")
    st.markdown("Upload documents and manage your Qdrant vector database with ease!")
    
    # Initialize session state
    if 'qdrant_manager' not in st.session_state:
        st.session_state.qdrant_manager = QdrantManager()
    
    manager = st.session_state.qdrant_manager
    
    # Sidebar for connection
    with st.sidebar:
        st.header("🔗 Connection Settings")
        
        if not manager.connected:
            st.info("Connect to your Qdrant instance to get started")
            
            host = st.text_input("Host", value="localhost", help="Qdrant server host")
            port = st.number_input("Port", value=6333, min_value=1, max_value=65535)
            use_https = st.checkbox("Use HTTPS", value=False)
            api_key = st.text_input("API Key (optional)", type="password", help="Qdrant API Key")
            
            if st.button("Connect", type="primary"):
                with st.spinner("Connecting..."):
                    if manager.connect(host, int(port), api_key, use_https):
                        st.success("Connected successfully!")
                        st.rerun()
        else:
            st.success("✅ Connected to Qdrant")
            
            if st.button("Disconnect"):
                manager.connected = False
                manager.client = None
                st.rerun()

        st.header("🤖 Embedding Model")
        
        embedding_model = st.selectbox(
            "Select Embedding Model",
            ["TF-IDF"] + list(OPENAI_EMBEDDING_MODELS.keys())
        )

        openai_api_key = None
        if embedding_model in OPENAI_EMBEDDING_MODELS:
            openai_api_key = st.text_input("OpenAI API Key", type="password", help="Required for OpenAI models")

        if st.button("Initialize Embedder"):
            with st.spinner("Initializing embedder..."):
                if manager.initialize_embedder(embedding_model, openai_api_key):
                    st.success("Embedder initialized successfully!")
                    st.session_state.embedding_model = embedding_model
    
    # Main content area
    if manager.connected:
        # Navigation tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📁 Collections", "📄 Upload Documents", "🔍 Search", "📊 Statistics"])
        
        with tab1:
            st.header("Collection Management")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Create New Collection")
                new_collection_name = st.text_input("Collection Name", help="Enter a unique name for your collection")
                
                vector_size = 1000 # Default for TF-IDF
                if 'embedding_model' in st.session_state and st.session_state.embedding_model in OPENAI_EMBEDDING_MODELS:
                    vector_size = OPENAI_EMBEDDING_MODELS[st.session_state.embedding_model]
                
                st.info(f"Vector size for selected model: **{vector_size}**")
                
                if st.button("Create Collection", type="primary"):
                    if new_collection_name:
                        if manager.create_collection(new_collection_name, vector_size):
                            st.success(f"Collection '{new_collection_name}' created successfully!")
                            st.rerun()
                    else:
                        st.error("Please enter a collection name")
            
            with col2:
                st.subheader("Existing Collections")
                collections = manager.get_collections()
                
                if collections:
                    selected_collection = st.selectbox("Select Collection", collections)
                    
                    col_del1, col_del2 = st.columns([1, 1])
                    with col_del1:
                        if st.button("Delete Collection", type="secondary"):
                            if manager.delete_collection(selected_collection):
                                st.success(f"Collection '{selected_collection}' deleted!")
                                st.rerun()
                    with col_del2:
                        if st.button("Refresh", type="secondary"):
                            st.rerun()
                else:
                    st.info("No collections found. Create one to get started!")
        
        with tab2:
            st.header("Document Upload & Processing")
            
            if not manager.embedder:
                st.warning("Please initialize an embedding model from the sidebar first.")
            
            collections = manager.get_collections()
            if not collections:
                st.warning("Please create a collection first before uploading documents.")
            else:
                selected_collection = st.selectbox("Select Collection for Upload", collections)
                
                st.subheader("Upload Documents")
                uploaded_files = st.file_uploader(
                    "Choose files",
                    type=['pdf', 'txt', 'docx'],
                    accept_multiple_files=True,
                    help="Supported formats: PDF, TXT, DOCX"
                )
                
                if uploaded_files:
                    st.subheader("Processing Options")
                    chunk_size = st.slider("Chunk Size", min_value=100, max_value=2000, value=1000, 
                                         help="Size of text chunks for processing")
                    
                    if st.button("Process Documents", type="primary"):
                        if manager.embedder is None:
                            st.error("Please initialize the embedder first!")
                        else:
                            with st.spinner("Processing documents..."):
                                # Process documents
                                if manager.process_documents(uploaded_files, selected_collection, chunk_size):
                                    st.success("Processing complete!")
                                else:
                                    st.error("Processing failed!")
        
        with tab3:
            st.header("Vector Search")
            
            collections = manager.get_collections()
            if not collections:
                st.warning("No collections available for search.")
            else:
                selected_collection = st.selectbox("Select Collection for Search", collections)
                
                query = st.text_area("Search Query", placeholder="Enter your search query here...")
                limit = st.slider("Number of Results", min_value=1, max_value=50, value=10)
                
                if st.button("Search", type="primary") and query:
                    if manager.embedder is None:
                        st.error("Please initialize the embedder first!")
                    else:
                        with st.spinner("Searching..."):
                            results = manager.search_vectors(selected_collection, query, limit)
                            
                            if results:
                                st.subheader("Search Results")
                                for i, result in enumerate(results):
                                    with st.expander(f"Result {i+1} (Score: {result.score:.4f})"):
                                        st.write(f"**File:** {result.payload.get('filename', 'Unknown')}")
                                        st.write(f"**Chunk:** {result.payload.get('chunk_index', 'Unknown')}")
                                        st.write(f"**Text:** {result.payload.get('text', 'No text available')}")
                            else:
                                st.info("No results found.")
        
        with tab4:
            st.header("Database Statistics")
            
            collections = manager.get_collections()
            if collections:
                st.subheader("Collection Overview")
                
                for collection_name in collections:
                    try:
                        count_result = manager.client.count(collection_name=collection_name, exact=False)
                        st.metric(
                            label=f"Collection: {collection_name}",
                            value=f"{count_result.count} vectors"
                        )
                    except Exception as e:
                        st.error(f"Failed to get info for {collection_name}: {str(e)}")
            else:
                st.info("No collections found.")
    
    else:
        st.info("👈 Please connect to your Qdrant instance using the sidebar to get started!")

if __name__ == "__main__":
    main()
