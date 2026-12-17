# Coach View

Run the local read-only replay from the repository root:

```bash
uv sync --all-packages --extra dashboard
CONTROL_ROOM_REPOSITORY_ROOT="$PWD" \
CONTROL_ROOM_ARTIFACTS_ROOT="$PWD/artifacts" \
PYTHONPATH="apps/api:analytics/vision/src" \
uv run uvicorn control_room_api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

Coach View discovers ignored `validation-run.json` files and synchronizes the
rights-cleared local source video with persisted `TrackFrame`, pitch-control,
and coach-insight timelines. The primary surface explains what matters now,
what to review, the structural trade-off, and the strength of the evidence.
Changing `Our team` changes the interpretation without changing the evidence.

The source video remains the authority. When the replay is outside a measured
window, calibration fails, or the visible evidence is insufficient, the
interface withholds tactical guidance. The optional, closed-by-default
**Analyst Evidence** layer exposes quality scores, visible-object counts,
spatial control, runtime, and provenance.

## Video evidence modes

- **Clean** shows the original source video with no detection canvas.
- **Tracking** shows measured detector boxes, compact class and track labels,
  and confidence. Legacy artifacts without boxes use explicit position-only
  markers.
- **Tactical** shows only calibrated field detections. If pitch alignment is
  unreliable, the overlay is withheld rather than presenting raw detections as
  tactical evidence.

Opening a sampled replay seeks to its first measured moment. Switching modes
does not pause, seek, or reload the video.

This build is a historical replay. It does not run inference in the browser,
infer off-camera positions, imply access to a live match feed, or claim that
visible-area control is expected goals.
