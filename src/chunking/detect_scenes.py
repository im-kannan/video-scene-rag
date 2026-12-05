from scenedetect import detect, ContentDetector

def detect_scenes(video_path: str, threshold: float = 27.0) -> list:
    """
    Detect scene changes in a video file using content detection.

    Args:
        video_path (str): Path to the video file
        threshold (float, optional): Detection threshold (lower = more sensitive). Defaults to 27.0
        
    Returns:
        list: List of scene timestamps (start, end) in seconds.
    """
    # Detect scenes using content detection
    scenes = detect(video_path, ContentDetector(threshold=threshold))
    
    # Convert scenes to timestamp ranges
    scene_timestamps = []
    for scene in scenes:
        start_time = scene[0].get_seconds()
        end_time = scene[1].get_seconds()
        scene_timestamps.append((start_time, end_time))
        
    return scene_timestamps