# Design

## Status and scope

This repository currently implements a notebook-driven video chunking, embedding, and retrieval prototype. The design below describes the code that exists today, not a fully implemented conversational RAG service.

The FastAPI, generation, pipeline, and reranking modules are empty placeholders. There is no HTTP API, automatic answer generation, transcript/caption production, or end-to-end chat flow yet.

## Goals

- Split a video at detected scene boundaries so retrieval can return a focused clip.
- Embed video clips and text queries in the same Gemini embedding space.
- Persist vectors and clip metadata locally with Chroma.
- Make ingestion repeatable by upserting records with stable IDs.

## Current data flow

```mermaid
flowchart LR
    A[Source video] --> B[PySceneDetect]
    B --> C[Scene time ranges]
    C --> D[FFmpeg clip extraction]
    D --> E[Clip files and metadata]
    E --> F[Gemini video embeddings]
    F --> G[Chroma PersistentClient]
    H[Text query] --> I[Gemini text embedding]
    I --> J[Chroma top-k query]
    G --> J
    J --> K[IDs, metadata, clip path, embedding, distance]
```

### Chunking

`src/chunking/detect_scenes.py` uses PySceneDetect's `ContentDetector` with a default threshold of `27.0`. `src/chunking/splitters.py` extracts each detected scene to a separate file with FFmpeg and records its path, name, duration, size, and extension.

The notebook selects a source video from `SOURCE_VIDEO_DIR`, writes clips below `SOURCE_VIDEO_CHUNKS_DIR`, and currently uses a hard-coded filename (`HelpDesk Demo.mp4`) that must match the user's input or be edited.

### Embeddings

`src/embeddings/embedder.py` sends clip bytes as `video/mp4` parts to the configured Gemini embedding model. Text queries are sent to the same model so Chroma can compare query and clip vectors. The client spaces request starts by at least `0.8` seconds to reduce request-rate pressure.

The current notebook computes one embedding per clip sequentially. It collects those vectors before issuing a single batch upsert to Chroma. Async bulk orchestration is not part of the checked-in notebook or embedding client.

### Vector store and record shape

`src/vectorstore/store.py` uses a local `chromadb.PersistentClient` and gets or creates the configured collection. Ingestion uses `upsert`, so submitting the same ID replaces that record; new IDs create new records.

Each ingested record has:

- **ID:** an existing ID in chunk metadata, or a UUID5 derived from the resolved clip path.
- **Embedding:** one vector for the clip.
- **Metadata:** clip properties such as name, duration, size, extension, ID, and path.
- **Document:** the clip's resolved filesystem path. This is a source reference, not a caption, transcript, or semantic text description.

Retrieval embeds the text query and asks Chroma for the top `k` records, including documents, metadata, embeddings, and distances. The returned distance is a vector distance rather than a probability or confidence score; lower values indicate closer vectors.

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
- **Service/API:** Implement the currently empty API and pipeline modules before documenting or exposing HTTP endpoints.
- **Ingestion scale:** The current notebook embeds clips sequentially and batches only the Chroma write. For larger datasets, add bounded concurrency, progress reporting, retry policy, and resumable ingestion while respecting provider quotas.
- **Evaluation:** Add a labeled query/expected-clip set and measure retrieval quality (for example, recall at `k`) rather than relying only on visual inspection.
- **Media robustness:** Validate FFmpeg availability and extraction results, and surface failures instead of persisting metadata for missing or incomplete clips.