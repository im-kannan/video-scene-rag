import time
import logging
import threading
from google import genai
from google.genai import types

from src.config.settings import EMBEDDING_REQUEST_INTERVAL_SECONDS

logger = logging.getLogger(__name__)


class EmbeddingClient:
    def __init__(self, api_key: str | None, model: str) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY must be set to create embeddings.")
        self._client = genai.Client(api_key=api_key)
        self.model = model
        self._request_lock = threading.Lock()
        self._last_request_started: float | None = None

    def _wait_for_request_slot(self) -> None:
        with self._request_lock:
            now = time.monotonic()
            if self._last_request_started is not None:
                wait_seconds = (
                    self._last_request_started
                    + EMBEDDING_REQUEST_INTERVAL_SECONDS
                    - now
                )
                if wait_seconds > 0:
                    time.sleep(wait_seconds)
            self._last_request_started = time.monotonic()

    def embed_contents(self, content: bytes | list[str]) -> list[float]:
        self._wait_for_request_slot()
        if isinstance(content, bytes):
            content = [
                types.Part.from_bytes(
                    data=content,
                    mime_type='video/mp4',
                )
            ] 
        response = self._client.models.embed_content(
            model=self.model,
            contents=content,
        )
        if not response.embeddings or not response.embeddings[0].values:
            raise RuntimeError("Embedding Model Provider returned an empty embedding.")
        return list(response.embeddings[0].values)
