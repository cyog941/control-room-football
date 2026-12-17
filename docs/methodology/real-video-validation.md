# Real-Video Validation Method

## Purpose

This milestone tests whether the Control Room perception foundation can produce useful, inspectable tactical state from real football video on lean local hardware. It is a historical replay evaluation, not a claim of live match-feed access.

## Footage

The shareable validation clip comes from the MUVY dataset:

- Pessoa, Larissa; Alencar, Elton; Costa, Fernanda; Souza, Guilherme; de Freitas, Rosiane.
- *Exploring multi-camera views from user-generated sports videos.*
- Zenodo, 2024. DOI: `10.5281/zenodo.13883315`.
- Dataset licence: Creative Commons Attribution 4.0 International.
- Selected member: `soccer_event_08/cam_01_S08/vid_nSlzNETOri0.mp4`.
- Local filename: `data/raw/video/muvy/soccer_event_08_cam_01.mp4`.
- Video: 54.33 seconds, 1280 × 720, approximately 29.97 fps.
- SHA-256: `64ee149d9f77966d93f4289841bcba2de74a1bc93ccdef3baf41f28777c996f4`.

The repository stores the manifest and downloader, not the video. The downloader reads the remote ZIP central directory with HTTP byte ranges and extracts only the selected member.

## Model Weights

Initial compatibility validation uses the player, pitch-keypoint, and ball weights referenced by the MIT-licensed Roboflow Sports soccer example. The weight files are external research artifacts and are not committed. Their source URLs, checksums, and use scope must be added to a local manifest after download.

Ultralytics is an optional AGPL research dependency in this prototype. A deployable commercial product must use appropriately licensed weights and inference software or obtain a suitable commercial licence.

| Model | Roboflow Sports setup file ID | SHA-256 |
| --- | --- | --- |
| Player detection v9 | `17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q` | `75b09c377fbf9d0791d23f6cfb689f5aed6eaa43a6818bd1fb884cf7507fffaf` |
| Pitch detection v5 | `1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf` | `28f68f7c4056d6d9b137efd2e7ab5f3c494039380c63831649126ced25628b36` |
| Ball detection v2 | `1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V` | `678fbad05134f19c5094cb8d273812ec9c6691228180d46832551ecf99ed2912` |

## Evidence Standard

A validation run must record:

- source and model checksums;
- selected hardware device and dependency versions;
- frame count and per-stage timing;
- detection, calibration, tracking, and radar outputs;
- every rejected/degraded frame and its reason;
- frozen annotation-sample identity;
- metric definitions and values;
- representative failure cases.

No accuracy value may be reported from visual inspection alone. No off-camera player position may be inferred or presented as observed truth.
