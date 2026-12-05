import asyncio
import base64
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from src.config import settings
from src.chunking import chunk_video
from src.embeddings import EmbeddingClient
from src.vectorstore import VectorStore

app = FastAPI(title="Video Scene RAG API", version="1.0.0")
SUPPORTED_VIDEO_SUFFIXES = {".mp4"}
INGESTION_TRACKER_PATH = Path(settings.DATA_DIR) / "ingestion_status.json"
_INGESTION_LOCK = threading.Lock()
_TRACKER_LOCK = threading.Lock()

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the embedding client
embedding_client = EmbeddingClient(
    api_key=settings.GEMINI_API_KEY,
    model=settings.GEMINI_EMBEDDING_MODEL
)

# Initialize the vector store
vector_db = VectorStore(
    persist_directory=settings.VECTORSTORE_PERSIST_DIR,
    collection_name=settings.VECTORSTORE_COLLECTION_NAME,
    embedding_client=embedding_client,
)


@app.get("/health")
def health():
    return {"status": "healthy"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_tracker_unlocked() -> dict[str, Any]:
    if not INGESTION_TRACKER_PATH.exists():
        return {"version": 1, "videos": {}}

    try:
        tracker = json.loads(INGESTION_TRACKER_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read ingestion tracking file: {error}",
        ) from error

    if not isinstance(tracker, dict) or not isinstance(tracker.get("videos"), dict):
        raise HTTPException(
            status_code=500,
            detail="The ingestion tracking file has an invalid format.",
        )
    return tracker


def _save_tracker_unlocked(tracker: dict[str, Any]) -> None:
    INGESTION_TRACKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = INGESTION_TRACKER_PATH.with_name(
        f".{INGESTION_TRACKER_PATH.name}.{uuid4().hex}.tmp"
    )
    try:
        temporary_path.write_text(
            json.dumps(tracker, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary_path, INGESTION_TRACKER_PATH)
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not update ingestion tracking file: {error}",
        ) from error
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _update_video_tracking(relative_path: str, record: dict[str, Any]) -> None:
    with _TRACKER_LOCK:
        tracker = _load_tracker_unlocked()
        tracker["videos"][relative_path] = record
        _save_tracker_unlocked(tracker)


def _get_video_tracking() -> tuple[dict[str, Any], bool]:
    with _TRACKER_LOCK:
        tracker = _load_tracker_unlocked()
        ingestion_active = _INGESTION_LOCK.locked()
        changed = False

        if not ingestion_active:
            for record in tracker["videos"].values():
                if record.get("status") == "in_progress":
                    record["status"] = "failed"
                    record["error"] = "The previous ingestion was interrupted."
                    record["finished_at"] = _utc_now()
                    changed = True

        if changed:
            _save_tracker_unlocked(tracker)
        return tracker, ingestion_active

async def embed_chunk(chunk: dict, semaphore: asyncio.Semaphore) -> tuple:
    path = Path(chunk["path"])
    metadata = dict(chunk["metadata"])

    chunk_id = metadata.get("id") or str(
        uuid5(NAMESPACE_URL, str(path.resolve()))
    )
    metadata["id"] = chunk_id
    metadata["path"] = str(path.resolve())

    async with semaphore:
        video_bytes = await asyncio.to_thread(path.read_bytes)
        vector = await asyncio.to_thread(
            embedding_client.embed_contents,
            video_bytes,
        )

    return vector, metadata, chunk_id, str(path.resolve())


async def ingest_all_chunks(chunks: list[dict]) -> int:
    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="No scenes were detected in the selected video.",
        )

    semaphore = asyncio.Semaphore(3)
    records = await asyncio.gather(
        *(embed_chunk(chunk, semaphore) for chunk in chunks)
    )

    embeddings, metadatas, ids, documents = map(list, zip(*records))

    await asyncio.to_thread(
        vector_db.ingest,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
        documents=documents,
    )

    return await asyncio.to_thread(
        lambda: vector_db._collection().count()
    )


def resolve_source_video(video_path: str) -> Path:
    source_dir = Path(settings.SOURCE_VIDEO_DIR).resolve()
    requested_path = Path(video_path)
    if not requested_path.is_absolute():
        requested_path = source_dir / requested_path
    requested_path = requested_path.resolve()

    if not requested_path.is_relative_to(source_dir):
        raise HTTPException(
            status_code=400,
            detail="The video path must be inside SOURCE_VIDEO_DIR.",
        )
    if not requested_path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found.")
    if requested_path.suffix.casefold() not in SUPPORTED_VIDEO_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail="Only MP4 source videos are supported.",
        )
    return requested_path


@app.get("/videos")
def list_videos():
    source_dir = Path(settings.SOURCE_VIDEO_DIR).resolve()
    if not source_dir.is_dir():
        return {
            "videos": [],
            "ingestion_in_progress": _INGESTION_LOCK.locked(),
        }

    tracker, ingestion_active = _get_video_tracking()
    videos = []
    for path in sorted(
        (
            candidate
            for candidate in source_dir.rglob("*")
            if candidate.is_file()
            and candidate.suffix.casefold() in SUPPORTED_VIDEO_SUFFIXES
        ),
        key=lambda candidate: str(candidate).casefold(),
    ):
        relative_path = path.relative_to(source_dir).as_posix()
        stat = path.stat()
        record = tracker["videos"].get(relative_path, {})
        same_file = (
            record.get("size_bytes") == stat.st_size
            and record.get("modified_time_ns") == stat.st_mtime_ns
        )

        if not record:
            status = "available"
        elif not same_file:
            status = "modified"
        else:
            status = record.get("status", "available")

        videos.append(
            {
                "path": relative_path,
                "name": path.name,
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(
                    stat.st_mtime,
                    timezone.utc,
                ).isoformat(),
                "status": status,
                "ingested_at": record.get("completed_at") if same_file else None,
                "error": record.get("error") if same_file else None,
            }
        )

    return {
        "videos": videos,
        "ingestion_in_progress": ingestion_active,
    }


@app.get("/videos/preview")
def preview_video(video_path: str = Query(..., min_length=1)):
    source_video = resolve_source_video(video_path)
    return FileResponse(
        source_video,
        media_type="video/mp4",
        filename=source_video.name,
    )


@app.post("/ingest")
async def ingest_video(
    video_path: str = Query(
        ...,
        min_length=1,
        description="A path relative to SOURCE_VIDEO_DIR.",
    ),
):
    if not _INGESTION_LOCK.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Another video ingestion is already in progress.",
        )

    tracking_started = False
    try:
        source_video = resolve_source_video(video_path)
        source_dir = Path(settings.SOURCE_VIDEO_DIR).resolve()
        relative_path = source_video.relative_to(source_dir).as_posix()
        stat = source_video.stat()
        file_size = stat.st_size
        modified_time_ns = stat.st_mtime_ns

        with _TRACKER_LOCK:
            tracker = _load_tracker_unlocked()
            previous_record = tracker["videos"].get(relative_path, {})
            same_file = (
                previous_record.get("size_bytes") == file_size
                and previous_record.get("modified_time_ns") == modified_time_ns
            )
            if same_file and previous_record.get("status") == "completed":
                raise HTTPException(
                    status_code=409,
                    detail="This video has already been ingested.",
                )

            started_at = _utc_now()
            tracker["videos"][relative_path] = {
                "status": "in_progress",
                "size_bytes": file_size,
                "modified_time_ns": modified_time_ns,
                "started_at": started_at,
            }
            _save_tracker_unlocked(tracker)
            tracking_started = True

        relative_source = source_video.relative_to(source_dir)
        output_dir = (
            Path(settings.SOURCE_VIDEO_CHUNKS_DIR)
            / relative_source.parent
            / source_video.stem
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        chunk_details = await asyncio.to_thread(
            chunk_video,
            str(source_video),
            str(output_dir),
        )
        collection_count = await ingest_all_chunks(chunk_details)

        completed_at = _utc_now()
        _update_video_tracking(
            relative_path,
            {
                "status": "completed",
                "size_bytes": file_size,
                "modified_time_ns": modified_time_ns,
                "started_at": started_at,
                "completed_at": completed_at,
                "chunks_ingested": len(chunk_details),
            },
        )
        return {
            "message": "Video ingestion completed.",
            "video_path": relative_path,
            "chunks_ingested": len(chunk_details),
            "collection_count": collection_count,
            "completed_at": completed_at,
        }
    except HTTPException as error:
        if tracking_started:
            _update_video_tracking(
                relative_path,
                {
                    "status": "failed",
                    "size_bytes": file_size,
                    "modified_time_ns": modified_time_ns,
                    "started_at": started_at,
                    "finished_at": _utc_now(),
                    "error": str(error.detail)[:500],
                },
            )
        raise
    except Exception as error:
        if tracking_started:
            _update_video_tracking(
                relative_path,
                {
                    "status": "failed",
                    "size_bytes": file_size,
                    "modified_time_ns": modified_time_ns,
                    "started_at": started_at,
                    "finished_at": _utc_now(),
                    "error": str(error)[:500],
                },
            )
        raise HTTPException(
            status_code=500,
            detail=f"Video ingestion failed: {error}",
        ) from error
    finally:
        _INGESTION_LOCK.release()


@app.get("/query")
async def query_video(
    query: str = Query(..., min_length=1, max_length=1000),
    k: int = Query(
        default=settings.VECTORSTORE_RETRIEVER_TOP_K,
        ge=1,
        le=10,
    ),
):
    records = await asyncio.to_thread(vector_db.retrieve, query, k)
    results = []

    for record in records:
        metadata = record["metadata"] or {}
        clip_path_value = metadata.get("path")
        if not clip_path_value:
            raise HTTPException(
                status_code=500,
                detail=f"Retrieved record {record['id']} has no clip path.",
            )

        clip_path = Path(clip_path_value)
        if not clip_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Retrieved clip is missing: {clip_path}",
            )

        source_file = metadata.get("source_file") or metadata.get("name")
        clip_bytes = await asyncio.to_thread(clip_path.read_bytes)
        results.append(
            {
                "id": record["id"],
                "source_file": Path(source_file).name if source_file else clip_path.name,
                "video_base64": base64.b64encode(
                    clip_bytes
                ).decode("ascii"),
                "metadata": metadata,
                "distance": round(float(record["distances"]), 4),
            }
        )

    return {"query": query, "results": results}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
    )