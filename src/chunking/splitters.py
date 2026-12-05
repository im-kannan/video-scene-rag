from tinytag import TinyTag
from pathlib import Path
import subprocess
import os

from src.chunking.detect_scenes import detect_scenes

def chunk_video(video_path: str, output_dir: str) -> list:
    """
    Split video into chunks based on scene detected timestamps.

    Args:
        video_path (str): Path to the source video
        output_dir (str): Directory to save video chunks
        
    Returns:
        list: Paths to generated video chunks.
    """
    chunk_paths = []
    file_extension = Path(video_path).suffix
    
    # Detect scenes in the video
    timestamps = detect_scenes(video_path)
    
    for idx, (start, end) in enumerate(timestamps):
        output_path = os.path.join(output_dir, f"chunk_{idx}{file_extension}")
        
        # Use ffmpeg to extract the chunk
        command = [
            'ffmpeg', '-i', video_path,
            '-ss', str(start),
            '-t', str(end - start),
            '-c', 'copy',
            output_path
        ]
        
        subprocess.run(command, capture_output=True)
        chunk_paths.append(output_path)
        
    chunk_details = []
    for chunk in chunk_paths:
        metadata = extract_video_metadata(chunk)
        metadata["path"] = chunk
        metadata["source_file"] = video_path
        chunk_details.append({
            "path": chunk,
            "metadata": metadata
        })
    return chunk_details

def extract_video_metadata(video_path: str) -> dict:
    """
    Extract metadata of video file.
    
    Args:
        video_path (str): Path to the source video
        
    Returns:
        dict: 
    """
    try:
        video_path = Path(video_path)
        
        # Get basic file system metadata
        file_name = video_path.name
        file_size_bytes = video_path.stat().st_size
        file_size_mb = file_size_bytes / (1024 * 1024)
        file_extension = video_path.suffix
        
        # Get media duration using TinyTag
        tag = TinyTag.get(str(video_path))
        duration_in_sec = tag.duration
        
        metadata = {
            "name": file_name,
            "duration_in_seconds": round(duration_in_sec, 2),
            "size": f"{file_size_mb} MB",
            "extension": file_extension
        }
        return metadata
    except Exception as e:
        print(f"Failed to extract details of {video_path}. Error details: {e}")
        return {}    