# Design

## Status and scope

This repository implements a video chunking, embedding, and retrieval prototype with FastAPI and Streamlit interfaces. The design below describes the code that exists today, not a complete conversational RAG service.

The API and UI support video ingestion, text search, and clip preview. The separate `src/api`, generation, pipeline, and reranking modules are placeholders. The Streamlit chat-style interface displays search results; it does not generate natural-language answers. Transcript/caption production is not implemented.

## Goals

- Split a video at detected scene boundaries so retrieval can return a focused clip.
- Embed video clips and text queries in the same Gemini embedding space.
- Persist vectors and clip metadata locally with Chroma.
- Make ingestion repeatable by upserting records with stable IDs.

## Current data flow

```mermaid
flowchart LR
    A[Source MP4] --> B[PySceneDetect]
    B --> C[Scene time ranges]
    C --> D[FFmpeg clip extraction]
    D --> E[Clip files and metadata]
    E --> F[Gemini video embeddings]
    F --> G[Chroma PersistentClient]
    H[Text query] --> I[Gemini text embedding]
    I --> J[Chroma top-k query]
    G --> J
    J --> K[IDs, metadata, clip path, embedding, distance]
    K --> L[FastAPI response with Base64 clip]
    L --> M[Streamlit search result preview]
    N[FastAPI video catalog] --> O[Streamlit video preview and ingest controls]
    O --> P[Single-video ingestion request]
    P --> D
```

### Chunking

`src/chunking/detect_scenes.py` uses PySceneDetect's `ContentDetector` with a default threshold of `27.0`. `src/chunking/splitters.py` extracts each detected scene to a separate file with FFmpeg and records its path, name, duration, size, and extension.

The API selects MP4 files below `SOURCE_VIDEO_DIR` (one relative path or all files when omitted) and writes clips below `SOURCE_VIDEO_CHUNKS_DIR`. The notebook uses a hard-coded filename (`HelpDesk Demo.mp4`) that must match the user's input or be edited. The embedding client labels input bytes as `video/mp4`, so the current API restricts ingestion to MP4 files.

### Embeddings

`src/embeddings/embedder.py` sends clip bytes as `video/mp4` parts to the configured Gemini embedding model. Text queries are sent to the same model so Chroma can compare query and clip vectors. The client spaces request starts by at least `0.8` seconds to reduce request-rate pressure.

The API computes embeddings with bounded concurrency (three in-flight chunk tasks) and sends one video's vectors to Chroma in a batch upsert. The client also spaces request starts by at least `0.8` seconds. Only one video ingestion can run at a time in the API process. The notebook computes embeddings sequentially before its batch upsert.

### Vector store and record shape

`src/vectorstore/store.py` uses a local `chromadb.PersistentClient` and gets or creates the configured collection. Ingestion uses `upsert`, so submitting the same ID replaces that record; new IDs create new records.

Each ingested record has:

- **ID:** an existing ID in chunk metadata, or a UUID5 derived from the resolved clip path.
- **Embedding:** one vector for the clip.
- **Metadata:** clip properties such as name, duration, size, extension, ID, and path.
- **Document:** the clip's resolved filesystem path. This is a source reference, not a caption, transcript, or semantic text description.

Retrieval embeds the text query and asks Chroma for the top `k` records, including documents, metadata, embeddings, and distances. The returned distance is a vector distance rather than a probability or confidence score; lower values indicate closer vectors.

### API and UI

`src/main.py` exposes:

- `GET /health` for service health.
- `GET /videos` to list source MP4 files and their ingestion status.
- `GET /videos/preview` to stream one source-relative MP4 for the UI.
- `POST /ingest` to ingest one source-relative MP4 path.
- `GET /query` to retrieve clips and return their metadata, distance, and Base64-encoded video bytes.

The ingestion handler awaits scene extraction and embedding work before responding; it is not a background job API. A process-local lock rejects overlapping ingestion requests. A JSON tracker under `DATA_DIR` records each relative video path, file size/modification fingerprint, status, timestamps, and failure details. An unchanged completed video is rejected; changed videos and failed ingestions can be retried. Tracker writes use an atomic file replacement.

`src/ui.py` loads the catalog from the API, offers a preview and per-video ingest button, polls for status every two seconds, disables ingest controls while a job is active, and presents query results. The UI and API must see the same data and chunk directories. The UI can override the API base URL with `VIDEO_RAG_API_URL`. Since the lock is process-local, run one Uvicorn worker when using the JSON tracker.

## Configuration and persistence

Settings are defined in `src/config/settings.py` and loaded from the environment, including `.env`.

- `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) authenticates embedding requests.
- `GEMINI_EMBEDDING_MODEL` selects the embedding model.
- `DATA_DIR` controls the local data root.
- `SOURCE_VIDEO_DIR` and `SOURCE_VIDEO_CHUNKS_DIR` control video and clip locations.
- `VECTORSTORE_PERSIST_DIR`, `VECTORSTORE_COLLECTION_NAME`, and `VECTORSTORE_RETRIEVER_TOP_K` configure Chroma and retrieval.

Default persistent data is stored under `data/`, which is ignored by Git. Reuse the same collection and stable IDs to update existing records. Changing an ID creates another record rather than replacing the old one.

## Current limitations and next design steps

- **Textual grounding:** Documents are file paths. Add captions or transcripts if the generator should receive readable evidence; keep the clip path in metadata for source lookup.
- **Generation:** Implement a retrieval-to-generation component that loads the selected clip or its caption and grounds responses in that content.
- **Ingestion scale:** The API has bounded embedding concurrency, but ingestion is still one request that waits for completion. Larger datasets may need background jobs, progress reporting, retry policy, and resumability while respecting provider quotas.
- **Distributed workers:** The JSON tracker and process-local lock are intended for a single API worker. Use shared transactional storage and a distributed lock before deploying multiple workers or replicas.
- **Response size:** Query responses include Base64 clip bytes, which can grow with clip size and top-k. Consider a clip-serving endpoint or shared file access for larger deployments.
- **Evaluation:** Add a labeled query/expected-clip set and measure retrieval quality (for example, recall at `k`) rather than relying only on visual inspection.
- **Media robustness:** Validate FFmpeg availability and extraction results, and surface failures instead of persisting metadata for missing or incomplete clips.