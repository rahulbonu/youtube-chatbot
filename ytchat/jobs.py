"""The background job table, and progress reporting.

This lives apart from the loader because build_index and the Gemini
transcriber report progress too, and having storage import the loader
would be circular. Nothing here imports anything else in the package, so
it can be imported from anywhere.
"""

import threading


# Background loading jobs: video_id -> {"state", "stage", "error"}
JOBS = {}
_JOBS_LOCK = threading.Lock()


def _stage(video_id: str, message: str):
    """Record what a background load is currently doing, and log it."""
    job = JOBS.get(video_id)
    if job and job.get("state") == "processing":
        job["stage"] = message
    print(f"[{video_id}] {message}")
