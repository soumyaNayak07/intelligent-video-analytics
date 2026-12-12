# Intelligent Video Analytics — Stage 1

Stage 1 is a **video ingestion ETL pipeline**. It finds videos in `data/raw/`, validates them, extracts metadata with OpenCV, saves JPG frames at a configurable interval, and loads video plus frame metadata into PostgreSQL.

This stage does **not** include YOLO, object detection, tracking, OCR, NLP, Airflow, dbt, or dashboards.

For a detailed, paste-ready technical context for ChatGPT, see [CHATGPT_PROJECT_CONTEXT.md](CHATGPT_PROJECT_CONTEXT.md).

## 1. Project overview

You drop video files into a folder, run one Python command, and get:

- JPG frames on disk under `data/frames/{video_id}/`
- One `videos` row and many `frames` rows in PostgreSQL
- Logs in `logs/` and the console

The pipeline is designed for a Windows laptop with **8 GB RAM** and **CPU-only** processing. Videos are read **frame by frame**. The whole file is never loaded into memory.

## 2. Architecture

```
data/raw/*.mp4
        |
        v
  Discover & validate          EXTRACT
        |
        v
  Metadata + JPG frames        TRANSFORM
        |
        v
  PostgreSQL videos/frames     LOAD
```

| Step | What happens |
| --- | --- |
| Extract | Discover `.mp4`, `.avi`, `.mov`, `.mkv` files. Open each with OpenCV `VideoCapture`. |
| Transform | Validate FPS, size, and readable frames. Hash the file (SHA-256). Calculate duration as `total_frames / fps`. Extract frames every N seconds. |
| Load | Insert or update the `videos` row and its `frames` rows in one SQLAlchemy transaction. |

Duplicate protection: a SHA-256 **file hash** identifies the same video even if you rename it. Successfully processed videos are skipped unless you turn on reprocessing.

If one video is corrupt, the pipeline logs the error and continues with the next file.

## 3. Project folder structure

```
Intelligent-Video-Analytics/
├── data/
│   ├── raw/              # Put source videos here
│   ├── frames/           # Extracted JPG frames (generated)
│   └── processed/        # Local success/failure markers (generated)
├── logs/                 # Pipeline log files
├── src/
│   ├── ingestion/
│   │   └── video_ingestion.py
│   └── database/
│       └── database.py
├── sql/
│   └── create_tables.sql
├── tests/
│   └── test_video_ingestion.py
├── .env                  # Your secrets (not committed)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 4. Prerequisites

- Windows 10 or 11
- Python 3.12 or later (this project was also verified on Python 3.14)
- PostgreSQL (with pgAdmin)
- VS Code (optional, but this project is set up for it)

You will create the PostgreSQL **database** yourself in pgAdmin. The pipeline does not create databases.

## 5. Installation (Windows PowerShell)

Open PowerShell and run:

```powershell
cd "C:\Users\USER\Desktop\Data Engineering\New folder (2)\Intelligent-Video-Analytics"

python --version
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If script activation is blocked, run this once in the same PowerShell window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## 6. PostgreSQL database creation

1. Open **pgAdmin**.
2. Connect to your local PostgreSQL server.
3. Right-click **Databases** → **Create** → **Database**.
4. Name it `video_analytics` (or another name you will put in `.env`).
5. Leave owner as your usual user (often `postgres`).
6. Save.

Then run the table script:

1. Open `sql/create_tables.sql` in pgAdmin **Query Tool** (connected to `video_analytics`).
2. Execute the script.
3. Confirm that tables `videos` and `frames` appear under **Schemas → public → Tables**.

You can also run it from PowerShell if `psql` is on your PATH:

```powershell
psql -h localhost -U postgres -d video_analytics -f .\sql\create_tables.sql
```

## 7. Configure `.env`

Copy the example file if needed, then edit `.env`:

```powershell
Copy-Item .env.example .env
notepad .env
```

Fill in values that match pgAdmin:

```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=video_analytics
DB_USER=postgres
DB_PASSWORD=your_real_password

FRAME_INTERVAL_SECONDS=2
REPROCESS_VIDEOS=false
LOG_LEVEL=INFO
```

Never commit `.env`. It is already listed in `.gitignore`.

Test the database connection:

```powershell
python -m src.database.database
```

A successful run prints that the connection test succeeded and exits with code 0.

## 8. Place videos in `data/raw/`

Copy files into the raw folder:

```powershell
Copy-Item "C:\path\to\your\video.mp4" ".\data\raw\"
```

Supported extensions: **MP4, AVI, MOV, MKV**. Other files are skipped.

Keep test clips short (a few seconds) on an 8 GB machine.

## 9. Run the pipeline

From the project root, with the virtual environment activated:

```powershell
python -m src.ingestion.video_ingestion
```

Useful options:

```powershell
# Extract frames only (no PostgreSQL)
python -m src.ingestion.video_ingestion --skip-database

# Force re-extraction of videos that already succeeded
python -m src.ingestion.video_ingestion --reprocess

# Extract one frame every second
python -m src.ingestion.video_ingestion --frame-interval 1
```

## 10. Verify extracted frames

After a successful run:

```powershell
Get-ChildItem .\data\frames\ -Recurse -Filter *.jpg
```

You should see folders named with a UUID (`video_id`) and JPG files such as:

```
{video_id}_frame_00000000.jpg
{video_id}_frame_00000060.jpg
```

With the default interval of **2 seconds**, a 10-second 30 FPS video yields about 6 images, not hundreds.

## 11. Verify database records

In pgAdmin Query Tool:

```sql
SELECT video_id, video_name, file_size_mb, duration_seconds, fps,
       total_frames, resolution, processing_status, ingestion_timestamp
FROM videos
ORDER BY ingestion_timestamp DESC;
```

```sql
SELECT f.frame_id, v.video_name, f.frame_number, f.timestamp_seconds, f.frame_path
FROM frames f
JOIN videos v ON v.video_id = f.video_id
ORDER BY v.video_name, f.frame_number;
```

```sql
SELECT processing_status, COUNT(*) AS video_count
FROM videos
GROUP BY processing_status;
```

```sql
SELECT v.video_name, COUNT(f.frame_id) AS frame_count
FROM videos v
LEFT JOIN frames f ON f.video_id = v.video_id
GROUP BY v.video_name
ORDER BY v.video_name;
```

## 12. Run tests

Tests generate tiny videos with OpenCV. They **do not** need your PostgreSQL password.

```powershell
python -m pytest tests\test_video_ingestion.py -v
```

## 13. Common errors and troubleshooting

| Symptom | What to check |
| --- | --- |
| `Missing database settings in .env` | `.env` exists in the project root and every `DB_*` value is filled in, including password. |
| PostgreSQL connection test failed | PostgreSQL service is running. Host/port/user/password match pgAdmin. The database name exists. |
| `relation "videos" does not exist` | You connected to the right database and ran `sql/create_tables.sql`. |
| `invalid input syntax for type bigint` on `video_id` | Your tables use SERIAL/BIGINT ids. This pipeline requires UUID. In pgAdmin, run `sql/reset_tables.sql` against `video_analytics`, then run the pipeline again. |
| Pipeline skipped my video | It was processed successfully before. Use `--reprocess` or set `REPROCESS_VIDEOS=true`. |
| No JPG files | Validation failed (see `logs/`). Codec/file may be unreadable by OpenCV. Try another MP4. |
| `Activate.ps1` cannot be loaded | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then activate again. |
| High memory or slow laptop | Increase `FRAME_INTERVAL_SECONDS` (for example `5`) and use short clips. |

### Processing status values

- `success` — metadata and frames loaded
- `failed` — validation or processing error (see `error_message`)
- `skipped` — not stored as a new row; the existing successful row is left unchanged

Failed videos can be retried on the next run. Successful videos are not overwritten unless reprocessing is enabled.

# Stage 2 — YOLO Object Detection

Stage 2 reads the JPG frames already created by Stage 1. It does not open the original videos again.

## Stage 2 setup

Install the detection dependencies:

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create the additive detection tables in the existing `video_analytics` database:

```sql
-- In pgAdmin Query Tool, open and execute:
sql/create_detections_table.sql
```

The migration creates `detections` and `frame_detection_status`. It does not recreate or delete the Stage 1 `videos` or `frames` tables.

## Stage 2 configuration

Add or confirm these values in `.env`:

```dotenv
YOLO_MODEL=yolo11n.pt
YOLO_CONFIDENCE=0.25
YOLO_IMAGE_SIZE=640
YOLO_DEVICE=cpu
REPROCESS_DETECTION_FRAMES=false
```

`yolo11n.pt` is downloaded automatically by Ultralytics if it is not already present. It is excluded from Git.

## Run Stage 2

```powershell
python -m src.detection.object_detection
```

Reprocess every frame:

```powershell
python -m src.detection.object_detection --reprocess
```

Override confidence or image size:

```powershell
python -m src.detection.object_detection --confidence 0.30 --image-size 640
```

The pipeline loads one YOLO model, processes one frame at a time, and saves annotated JPG images under:

```text
data/processed/detections/<video_id>/<frame_id>_frame_<frame_number>.jpg
```

## Verify Stage 2

```sql
SELECT *
FROM detections
ORDER BY detection_timestamp DESC;
```

```sql
SELECT processing_status, COUNT(*) AS frame_count
FROM frame_detection_status
GROUP BY processing_status;
```

```sql
SELECT f.frame_number, f.timestamp_seconds,
       COUNT(d.detection_id) AS detection_count
FROM frames f
LEFT JOIN detections d ON d.frame_id = f.frame_id
GROUP BY f.frame_id, f.frame_number, f.timestamp_seconds
ORDER BY f.frame_number;
```

## Stage 2 rerun behavior

A frame is skipped after a successful `frame_detection_status` row exists. Failed frames are eligible for retry. Reprocessing deletes and replaces existing detections for the selected frame in a transaction. Running Stage 2 again without `--reprocess` does not create duplicate detections.

## Run all tests

```powershell
python -m pytest tests/test_video_ingestion.py tests/test_object_detection.py -v
```

# Stage 3 — ByteTrack Object Tracking

Stage 3 consumes the existing PostgreSQL `detections` records. It does not rerun YOLO inference or modify Stage 1/JPG or Stage 2 detection records.

## Stage 3 setup

Apply the additive migration in pgAdmin by executing:

```text
sql/create_tracking_tables.sql
```

The migration creates `tracks`, `tracked_detections`, `frame_tracking_status`, and `video_tracking_status`. It does not reset or modify Stage 1 or Stage 2 tables.

## Stage 3 configuration

Add or confirm these values in `.env`:

```dotenv
BYTETRACK_HIGH_THRESH=0.25
BYTETRACK_LOW_THRESH=0.10
BYTETRACK_NEW_TRACK_THRESH=0.25
BYTETRACK_MATCH_THRESH=0.8
BYTETRACK_TRACK_BUFFER=30
REPROCESS_TRACKING=false
```

## Run Stage 3

```powershell
python -m src.tracking.object_tracking
```

Process one known video UUID:

```powershell
python -m src.tracking.object_tracking --video-id 00000000-0000-0000-0000-000000000000
```

Replace Stage 3 tracking results:

```powershell
python -m src.tracking.object_tracking --reprocess
```

The pipeline processes each frame chronologically and instantiates one Ultralytics BYTETracker per video.

## Stage 3 verification

Execute the easy-to-use verification queries in pgAdmin:

```text
sql/verify_stage3.sql
```

## Stage 3 rerun behavior

- Successful video tracking is skipped unless `--reprocess` is supplied.
- Failed videos are retried.
- Reprocessing deletes only Stage 3 `tracked_detections` and `tracks` for the selected video.
- Stage 1 and Stage 2 records are preserved.

## Continuous video tracking upgrade

Stage 3 now also supports continuous tracking through the original source video:

```text
Original MP4
  -> OpenCV sequential frames
  -> YOLO11n prediction
  -> ByteTrack association
  -> Annotated MP4
  -> continuous_tracks
  -> continuous_tracking_observations
```

The continuous pipeline does not use only the sparse Stage 1 extraction frames and does not rerun or modify Stage 2 detections.

Configure the continuous CPU pipeline in `.env`:

```dotenv
YOLO_MODEL=yolo11n.pt
YOLO_CONFIDENCE=0.25
YOLO_IMAGE_SIZE=640
YOLO_DEVICE=cpu
CONTINUOUS_TRACK_FRAME_STRIDE=1
CONTINUOUS_TRACK_CONFIDENCE=0.25
CONTINUOUS_TRACK_IMAGE_SIZE=640
BYTETRACK_TRACK_BUFFER=30
REPROCESS_TRACKING=false
```

Run continuous tracking:

```powershell
python -m src.tracking.object_tracking
```

Process one video:

```powershell
python -m src.tracking.object_tracking --video-id <video-uuid>
```

Replace continuous tracking results:

```powershell
python -m src.tracking.object_tracking --reprocess
```

The default frame stride is `1`, which processes every original video frame. Increasing the stride reduces inference and write time, but skips frames and can reduce tracking continuity. For example, a stride of `2` processes frames 0, 2, 4, and so on.

Output is written under:

```text
data/processed/tracking/<video_id>/<video_name>_tracked.mp4
```

Continuous tracking uses separate additive tables:

- `continuous_tracks`
- `continuous_tracking_observations`
- `continuous_tracking_status`

These tables preserve the earlier sparse tracking tables and Stage 1/Stage 2 records.

## Run all tests

```powershell
python -m pytest tests/ -v
```
