import os
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- Configuration for Pinecone ---
# Make sure to set these environment variables or replace with your actual values
# It's best practice to use environment variables for sensitive info
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "YOUR_PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.environ.get("PINECONE_ENVIRONMENT", "YOUR_PINECONE_ENVIRONMENT") # e.g., "gcp-starter" or "us-west-2"
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "my-chatbot-documents") # Must match your created index

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Load the same index
vectorstore = PineconeVectorStore.from_existing_index(
    index_name=PINECONE_INDEX_NAME,
    embedding=embedding_model
)