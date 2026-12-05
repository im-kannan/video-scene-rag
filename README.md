# Video Scene RAG

A prototype for retrieving scene-level video clips with text queries. It detects scene changes, extracts clips, embeds each clip with Gemini, and stores the vectors and metadata in a persistent Chroma collection. A FastAPI service exposes ingestion and search, and a Streamlit UI lets users ingest local videos, search, and preview retrieved scenes.

> **Status:** Retrieval and clip preview are implemented. The UI presents search history in a chat-style layout, but the project does not yet generate natural-language answers. The separate pipeline, reranking, and generation modules remain placeholders.

## What it does today

1. Detects scenes with PySceneDetect's `ContentDetector`.
2. Splits the source video into clips with FFmpeg and extracts basic file metadata with TinyTag.
3. Creates one Gemini multimodal embedding per clip.
4. Upserts the embeddings, metadata, and a clip-path reference into Chroma.
5. Embeds a text query with the same Gemini embedding model and retrieves the nearest clips.
6. Returns the matching clip previews through FastAPI for display in Streamlit.

The current `documents` value is the clip's file path, not a caption or transcript. Retrieval is based on the stored video embedding; use captions or transcripts as documents if a later generation step needs textual context.

## Requirements

- Python 3.12 or newer
- FFmpeg installed and available on `PATH` (`ffmpeg -version` should work)
- A Gemini API key with access to the configured embedding model
- `uv` (recommended), or `pip`
- Jupyter with the project environment selected to run the notebook

## Setup

From the repository root:

```powershell
uv sync
Copy-Item .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY`. The code also accepts `GOOGLE_API_KEY`. Keep `.env` private; it is ignored by Git.

With pip instead of `uv`:

```powershell
python -m pip install -r requirements.txt
```

## Configure and run

Configuration is loaded from environment variables and `.env` by [settings.py](src/config/settings.py).

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | — | Required for video and text embeddings |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Gemini embedding model |
| `DATA_DIR` | `data` | Root for local data |
| `SOURCE_VIDEO_DIR` | `data/videos` | Source video directory |
| `SOURCE_VIDEO_CHUNKS_DIR` | `data/video_chunks` | Output directory for scene clips |
| `VECTORSTORE_PERSIST_DIR` | `data/chroma_db` | Persistent Chroma database |
| `VECTORSTORE_COLLECTION_NAME` | `veltrix_hr_documents` | Chroma collection |
| `VECTORSTORE_RETRIEVER_TOP_K` | `3` | Default number of retrieval results |
| `API_HOST` | `0.0.0.0` | FastAPI bind address |
| `API_PORT` | `8000` | FastAPI port |
| `VIDEO_RAG_API_URL` | `http://127.0.0.1:8000` | Optional Streamlit API URL override |

Put MP4 source videos in `SOURCE_VIDEO_DIR`. Run the API and UI from the repository root in separate terminals:

```powershell
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

```powershell
uv run python -m streamlit run src\ui.py
```

The UI loads the video library from the API, previews each MP4, and provides an **Ingest video** button beside it. The API detects scenes, embeds the selected video's clips with bounded concurrency, and upserts them into Chroma before returning. The UI refreshes ingestion status every two seconds and disables ingest buttons while a video is processing. The API also rejects concurrent ingestion requests.

Ingestion status is persisted in `data/ingestion_status.json` (under `DATA_DIR`). An unchanged completed video cannot be ingested again; a changed file can be re-indexed, and a failed ingestion can be retried. The status file is updated atomically. Run a single Uvicorn worker when using this JSON tracker. The API and UI must have access to the same source, chunk, and data directories.

Enter a text query in the UI to retrieve and preview matching clips. The equivalent API routes are:

- `GET /health` — API health.
- `GET /videos` — list source videos and their ingestion status.
- `GET /videos/preview?video_path=...` — stream a source MP4 for preview; the path must be relative to `SOURCE_VIDEO_DIR`.
- `POST /ingest?video_path=...` — ingest one MP4 selected from `SOURCE_VIDEO_DIR`.
- `GET /query?query=...&k=...` — retrieve the top `k` clips.

Ingestion runs until complete before the API responds; the UI displays a progress spinner while waiting. The query endpoint returns clip data as Base64, so large clips or top-k values can produce large responses.

The notebook remains available for experimentation. Refer [notebook.ipynb](notebook.ipynb) for sample flow.

Example Python query from the notebook:

```python
response = vector_db.retrieve("to view recent tickets", k=3)

for match in response:
    print(match["metadata"]["name"], match["document"])
```

Each result contains the record ID, metadata, document path, embedding, and Chroma distance. Distances are not confidence scores; smaller distances indicate closer vectors. The returned document path is a source reference, not human-readable video content.

## Project layout

```text
src/
  chunking/       Scene detection, clip extraction, and metadata
  config/         Environment-backed settings
  embeddings/     Gemini embedding client and request throttling
  vectorstore/    Persistent Chroma ingestion and retrieval
  main.py         FastAPI health, ingestion, and retrieval routes
  ui.py           Streamlit ingestion and search interface
  generation/     Placeholder
  pipelines/      Placeholder
notebook.ipynb    Notebook-based experimentation workflow
data/             Local videos, clips, and Chroma data (ignored by Git)
```

Retrieved `document` values are clip paths, not captions or transcripts. The project currently returns video search results but does not pass them to an LLM to generate grounded answers.
