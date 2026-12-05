# Video Scene RAG

A prototype for retrieving scene-level video clips with text queries. It detects scene changes, extracts clips, embeds each clip with Gemini, and stores the vectors and metadata in a persistent Chroma collection.

> **Status:** The current workflow is notebook-based. The API, pipeline, reranking, and generation modules are placeholders; there is not yet an implemented chatbot or grounded response-generation endpoint.

## What it does today

1. Detects scenes with PySceneDetect's `ContentDetector`.
2. Splits the source video into clips with FFmpeg and extracts basic file metadata with TinyTag.
3. Creates one Gemini multimodal embedding per clip.
4. Upserts the embeddings, metadata, and a clip-path reference into Chroma.
5. Embeds a text query with the same Gemini embedding model and retrieves the nearest clips.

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

Open [notebook.ipynb](notebook.ipynb) in Jupyter and select the project's Python environment. The notebook currently expects a source file named `HelpDesk Demo.mp4` in `SOURCE_VIDEO_DIR`; edit that cell if your video has another name. Run the cells in order to split the video, initialize the embedder and vector store, and ingest the chunks.

The ingestion cell embeds chunks sequentially, then sends them to Chroma in one batch. Its IDs are retained in the chunk metadata (or derived from the resolved clip path when missing), so re-running ingestion with the same IDs updates records instead of adding duplicates.

Example query:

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
  api/            Placeholder
  generation/     Placeholder
  pipelines/      Placeholder
notebook.ipynb    Current end-to-end experimentation workflow
data/             Local videos, clips, and Chroma data (ignored by Git)
```

The API and generation-related dependencies/configuration are present for future work, but those components do not currently implement a runnable service.
