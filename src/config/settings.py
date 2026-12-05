import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

API_PORT = int(os.getenv("API_PORT", 8000))
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_URL = f"http://{API_HOST}:{API_PORT}"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))).resolve()

EMBEDDING_REQUEST_INTERVAL_SECONDS = 0.8
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google").casefold()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_MODEL_FOR_AGENT = os.getenv(
    "GEMINI_MODEL_FOR_AGENT",
    "google_genai:gemini-3.5-flash-lite",
)
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-2",
)
VECTORSTORE_PERSIST_DIR = os.getenv("VECTORSTORE_PERSIST_DIR", str(DATA_DIR / "chroma_db"))
VECTORSTORE_COLLECTION_NAME = os.getenv("VECTORSTORE_COLLECTION_NAME", "veltrix_hr_documents")
VECTORSTORE_RETRIEVER_TOP_K = int(os.getenv("VECTORSTORE_RETRIEVER_TOP_K", 3))
SOURCE_VIDEO_DIR = os.getenv("SOURCE_VIDEO_DIR", str(DATA_DIR / "videos"))
SOURCE_VIDEO_CHUNKS_DIR = os.getenv("SOURCE_VIDEO_CHUNKS_DIR", str(DATA_DIR / "video_chunks"))