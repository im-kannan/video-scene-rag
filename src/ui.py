import base64
import binascii
import os
from typing import Any

import requests
import streamlit as st

from src.config import settings

DEFAULT_API_URL = os.getenv(
    "VIDEO_RAG_API_URL",
    f"http://127.0.0.1:{settings.API_PORT}",
)
API_TIMEOUT = (3, 180)
INGEST_TIMEOUT = (3, 1800)
PREVIEW_TIMEOUT = (3, 120)

st.set_page_config(
    page_title="Video Scene RAG",
    page_icon="🎬",
    layout="wide",
)


class ApiError(RuntimeError):
    pass


def request_json(
    method: str,
    api_url: str,
    endpoint: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: tuple[int, int] = API_TIMEOUT,
) -> dict[str, Any]:
    url = f"{api_url.rstrip('/')}/{endpoint.lstrip('/')}"

    try:
        response = requests.request(method, url, params=params, timeout=timeout)
    except requests.RequestException as error:
        raise ApiError(f"Could not connect to the API at {api_url}: {error}") from error

    try:
        payload = response.json()
    except ValueError as error:
        if not response.ok:
            detail = response.text[:500] or response.reason
            raise ApiError(f"API returned HTTP {response.status_code}: {detail}") from error
        raise ApiError("The API returned a response that was not valid JSON.") from error

    if not response.ok:
        detail = (
            payload.get("detail", response.reason)
            if isinstance(payload, dict)
            else response.reason
        )
        raise ApiError(f"API returned HTTP {response.status_code}: {detail}")
    if not isinstance(payload, dict):
        raise ApiError("The API returned an unexpected response format.")
    return payload


def request_video(api_url: str, video_path: str) -> bytes:
    try:
        response = requests.get(
            f"{api_url.rstrip('/')}/videos/preview",
            params={"video_path": video_path},
            timeout=PREVIEW_TIMEOUT,
        )
    except requests.RequestException as error:
        raise ApiError(f"Could not load the video preview: {error}") from error

    if not response.ok:
        try:
            payload = response.json()
        except ValueError:
            detail = response.text[:500] or response.reason
        else:
            detail = (
                payload.get("detail", response.reason)
                if isinstance(payload, dict)
                else response.reason
            )
        raise ApiError(
            f"Preview request failed with HTTP {response.status_code}: {detail}"
        )
    if not response.content:
        raise ApiError("The preview endpoint returned an empty video.")
    return response.content


def render_video_results(results: list[dict[str, Any]]) -> None:
    if not results:
        st.info("No matching video scenes were found.")
        return

    for index, item in enumerate(results, start=1):
        metadata = item.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}

        source_file = (
            item.get("source_file")
            or metadata.get("source_file")
            or metadata.get("name")
            or f"Video scene {index}"
        )

        with st.container(border=True):
            st.subheader(f"{index}. {source_file}")
            distance = item.get("distance")
            if isinstance(distance, (int, float)):
                st.caption(f"Vector distance: {distance:.4f} (lower is closer)")

            encoded_video = item.get("video_base64")
            if not isinstance(encoded_video, str) or not encoded_video:
                st.warning("The API did not return video content for this result.")
            else:
                try:
                    video_bytes = base64.b64decode(encoded_video, validate=True)
                except (binascii.Error, ValueError):
                    st.error("The API returned invalid Base64 video content.")
                else:
                    st.video(video_bytes, format="video/mp4")

            with st.expander("Retrieval metadata"):
                st.json(metadata)


@st.fragment(run_every="2s")
def render_video_library(api_url: str, api_available: bool) -> None:
    st.header("Video library")
    if not api_available:
        st.info("Connect to the API to view available videos.")
        return

    try:
        catalog = request_json("GET", api_url, "/videos", timeout=(3, 10))
    except ApiError as error:
        st.error(f"Could not load the video library: {error}")
        return

    videos = catalog.get("videos")
    if not isinstance(videos, list) or any(
        not isinstance(video, dict) for video in videos
    ):
        st.error("The API returned an invalid video list.")
        return

    ingestion_active = bool(catalog.get("ingestion_in_progress"))
    if ingestion_active:
        st.warning("A video is being ingested. Other ingest buttons are disabled.")

    if not videos:
        st.info("No MP4 videos are available in the API's SOURCE_VIDEO_DIR.")
        return

    previews = st.session_state.setdefault("video_previews", {})
    status_labels = {
        "available": "Not ingested",
        "modified": "Video changed since last ingestion",
        "in_progress": "Ingestion in progress",
        "completed": "Ingested",
        "failed": "Previous ingestion failed",
    }

    for video in videos:
        relative_path = video.get("path")
        if not isinstance(relative_path, str) or not relative_path:
            st.warning("The API returned a video without a valid relative path.")
            continue

        name = video.get("name") or relative_path
        status = video.get("status", "available")
        status_label = status_labels.get(status, status)
        size_bytes = video.get("size_bytes")
        size_label = (
            f"{size_bytes / (1024 * 1024):.1f} MB"
            if isinstance(size_bytes, (int, float))
            else "Size unavailable"
        )

        with st.container(border=True):
            video_info, preview_controls, ingest_control = st.columns([5, 2, 2])
            with video_info:
                st.subheader(name)
                st.caption(f"{relative_path} · {size_label} · {status_label}")
                if video.get("ingested_at"):
                    st.caption(f"Last ingested: {video['ingested_at']}")
                if video.get("error"):
                    st.warning(video["error"])

            with preview_controls:
                preview_label = (
                    "Hide preview" if relative_path in previews else "Preview"
                )
                if st.button(preview_label, key=f"preview:{relative_path}"):
                    if relative_path in previews:
                        del previews[relative_path]
                    else:
                        try:
                            previews[relative_path] = request_video(
                                api_url,
                                relative_path,
                            )
                        except ApiError as error:
                            st.error(str(error))

            ingest_disabled = (
                not api_available
                or ingestion_active
                or status in {"completed", "in_progress"}
            )
            ingest_label = {
                "completed": "Ingested",
                "in_progress": "In progress",
                "failed": "Retry ingestion",
                "modified": "Ingest updated video",
            }.get(status, "Ingest video")
            with ingest_control:
                if st.button(
                    ingest_label,
                    key=f"ingest:{relative_path}",
                    type="primary" if not ingest_disabled else "secondary",
                    disabled=ingest_disabled,
                ):
                    with st.spinner(f"Ingesting {name}..."):
                        try:
                            result = request_json(
                                "POST",
                                api_url,
                                "/ingest",
                                params={"video_path": relative_path},
                                timeout=INGEST_TIMEOUT,
                            )
                        except ApiError as error:
                            st.session_state["ingest_error"] = str(error)
                        else:
                            st.session_state["ingest_notice"] = result.get(
                                "message",
                                f"Ingested {name}.",
                            )
                        st.rerun()

            if relative_path in previews:
                st.video(previews[relative_path], format="video/mp4")


st.title("🎬 Video Scene RAG")
st.caption("Browse, ingest, and search scene-level video clips.")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("video_previews", {})

if notice := st.session_state.pop("ingest_notice", None):
    st.success(notice)
if ingest_error := st.session_state.pop("ingest_error", None):
    st.error(f"Ingestion failed: {ingest_error}")

with st.sidebar:
    st.header("Connection")
    api_url = st.text_input("FastAPI base URL", value=DEFAULT_API_URL).strip().rstrip("/")
    try:
        request_json("GET", api_url, "/health", timeout=(2, 5))
    except ApiError as error:
        st.error(str(error))
        api_available = False
    else:
        st.success("API is healthy.")
        api_available = True

    st.header("Retrieval")
    default_top_k = min(max(settings.VECTORSTORE_RETRIEVER_TOP_K, 1), 10)
    top_k = st.slider("Number of scenes", min_value=1, max_value=10, value=default_top_k)

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

render_video_library(api_url, api_available)
st.header("Search")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("results") is not None:
            render_video_results(message["results"])

if not st.session_state.messages:
    st.info("Select Preview to inspect a video. Use its Ingest button to add it to the search index.")

prompt = st.chat_input("Ask about the indexed videos")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    assistant_message: dict[str, Any] = {
        "role": "assistant",
        "content": "",
        "results": None,
    }
    with st.chat_message("assistant"):
        with st.spinner("Searching video scenes..."):
            try:
                query_result = request_json(
                    "GET",
                    api_url,
                    "/query",
                    params={"query": prompt, "k": top_k},
                    timeout=API_TIMEOUT,
                )
                results = query_result.get("results")
                if not isinstance(results, list) or any(
                    not isinstance(item, dict) for item in results
                ):
                    raise ApiError("The API query response did not contain valid results.")
            except ApiError as error:
                assistant_message["content"] = f"Search failed: {error}"
                st.error(assistant_message["content"])
            else:
                assistant_message["content"] = (
                    f"Found {len(results)} matching scene(s)."
                    if results
                    else "No matching scenes were found."
                )
                assistant_message["results"] = results
                st.markdown(assistant_message["content"])
                render_video_results(results)

    st.session_state.messages.append(assistant_message)
