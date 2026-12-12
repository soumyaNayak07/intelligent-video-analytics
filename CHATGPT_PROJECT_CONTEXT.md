# Intelligent Video Analytics — Stage 1 Project Context

Use this document as detailed context when asking ChatGPT to explain, modify, test, or extend this project.

> Current implementation includes completed Stage 1 ingestion, Stage 2 YOLO detection, and Stage 3 ByteTrack object tracking. Stage 4 is not started.

## 1. Project Identity

- Project: **Intelligent Video Analytics & AI Data Pipeline**
- Stage: **Stage 1 — Video Ingestion ETL**
- Language: Python
- Operating system: Windows 10/11
- Target environment: Python 3.12, VS Code, 8 GB RAM, Intel i3 11th generation CPU, CPU-only processing
- Observed verification environment: a local virtual environment using Python 3.14.7
- Database: PostgreSQL
- Database administration: pgAdmin
- Main libraries:
  - OpenCV (`opencv-python-headless`)
  - SQLAlchemy
  - psycopg2-binary
  - python-dotenv
  - pytest

Stage 1 is intentionally limited to video ingestion, validation, frame extraction, logging, duplicate detection, and database loading. It does not contain object detection, YOLO, tracking, OCR, NLP, Airflow, dbt, or dashboards.

## 2. Confirmed Current State

The following facts were confirmed during implementation and verification:

- The unit suite contains 9 tests.
- All 9 unit tests passed.
- Python source and tests compile successfully.
- A `.env` file exists in the project root.
- The PostgreSQL connection test succeeded.
- The PostgreSQL schema check succeeded and confirmed UUID keys in `videos` and `frames`.
- One sample file, `data/raw/traffic_video.mp4`, was discovered.
- A pipeline run was performed.
- The sample video was skipped because PostgreSQL already contained a successful record identified by its file hash.
- The pipeline result was: 1 discovered, 0 success, 0 failed, 1 skipped, 0 frames extracted in that rerun.

Do not repeat these as generic installation guarantees for other machines. They describe the current workspace at verification time.

## 3. Repository Structure

```text
Intelligent-Video-Analytics/
|
|-- data/
|   |-- raw/
|   |   |-- traffic_video.mp4
|   |   |-- README.md
|   |-- frames/
|   |-- processed/
|
|-- logs/
|
|-- src/
|   |-- __init__.py
|   |-- ingestion/
|   |   |-- __init__.py
|   |   `-- video_ingestion.py
|   `-- database/
|       |-- __init__.py
|       `-- database.py
|
|-- sql/
|   |-- create_tables.sql
|   `-- reset_tables.sql
|
|-- tests/
|   `-- test_video_ingestion.py
|
|-- .env
|-- .env.example
|-- .gitignore
|-- requirements.txt
|-- README.md
|-- CHATGPT_PROJECT_CONTEXT.md
`-- pytest.ini
```

Generated frame JPG files and pipeline log files are intentionally ignored by Git.

## 4. Pipeline Architecture

```text
data/raw/
    |
    | Discover supported files
    v
Video validation
    |
    |+ FPS
    |+ frame count
    |+ width and height
    |+ readable first frame
    |+ calculated duration
    v
Metadata transformation
    |
    |+ SHA-256 file hash
    |+ deterministic UUID video_id
    |+ frame interval calculation
    v
Frame extraction
    |
    |+ one frame at every N seconds
    |+ JPG output under data/frames/<video_id>/
    v
PostgreSQL load
    |
    |+ videos row
    `+ frames rows
```

The pipeline uses separate Extract, Transform, and Load stages:

1. **Extract**
   - Discover files in `data/raw/`.
   - Open each file with `cv2.VideoCapture`.
   - Read frames one at a time.
2. **Transform**
   - Validate metadata and calculate duration.
   - Hash file contents.
   - Generate stable UUID identifiers.
   - Generate frame filenames and timestamps.
3. **Load**
   - Insert or update one `videos` row.
   - Insert the associated `frames` rows.
   - Use one SQLAlchemy transaction for video/frame updates.

The pipeline does not load an entire video into memory.

## 5. Supported Inputs

Supported extensions are:

- `.mp4`
- `.avi`
- `.mov`
- `.mkv`

Extension matching is case-insensitive. Unsupported files are discovered, logged, and skipped. Subdirectories in `data/raw/` are not recursively scanned.

If `data/raw/` does not exist, it is created automatically. An empty directory produces a graceful success summary with 0 discovered videos.

## 6. Video Ingestion Module

Primary implementation: `src/ingestion/video_ingestion.py`

### 6.1 Key functions

| Function | Responsibility |
|---|---|
| `load_pipeline_config()` | Loads frame interval, reprocessing, and log settings from `.env`. |
| `setup_logging()` | Adds console and timestamped file logging. |
| `get_file_hash()` | Reads the file in chunks and calculates a SHA-256 hash. |
| `make_video_id()` | Converts a file hash to a deterministic UUID v5. |
| `make_frame_id()` | Converts video ID plus frame number to a deterministic UUID v5. |
| `calculate_duration_seconds()` | Calculates `total_frames / fps`. |
| `calculate_timestamp_seconds()` | Calculates `frame_number / fps`. |
| `discover_videos()` | Finds supported files in `data/raw/`. |
| `validate_video()` | Checks OpenCV access and basic video properties. |
| `build_video_metadata()` | Builds a structured video dictionary. |
| `extract_frames()` | Reads sequential frames and writes interval-selected JPG files. |
| `should_skip_video()` | Checks PostgreSQL and local marker files for duplicate success. |
| `process_video()` | Processes one video independently and catches per-video failures. |
| `run_pipeline()` | Discovers and processes a batch of videos. |
| `main()` | Parses CLI arguments and controls logging and exit status. |

### 6.2 Video validation

`validate_video()` performs these checks:

- The path exists and is a file.
- OpenCV can open the file.
- At least one frame can be read.
- FPS is greater than zero.
- Width and height are greater than zero.
- Frame count is available or can be counted by scanning.
- Duration can be calculated.

The implementation does not crash the complete batch for an invalid video. It creates a local failed marker and, when database loading is enabled, writes a failed `videos` row.

### 6.3 Video metadata fields

The video record contains:

| Field | Meaning |
|---|---|
| `video_id` | Deterministic UUID derived from file hash. |
| `file_hash` | SHA-256 of file contents. |
| `video_name` | File name. |
| `video_path` | Absolute resolved path. |
| `file_size_mb` | File size in MiB, rounded to 4 decimal places. |
| `duration_seconds` | `total_frames / fps`, rounded to 4 decimal places. |
| `fps` | OpenCV-reported FPS. |
| `total_frames` | OpenCV frame count or counted frame count fallback. |
| `width` | First-readable/video-width property. |
| `height` | First-readable/video-height property. |
| `resolution` | String such as `1920x1080`. |
| `ingestion_timestamp` | UTC timestamp. |
| `processing_status` | `success`, `failed`, or `skipped`. |
| `error_message` | Validation or processing error, if present. |

### 6.4 Frame extraction algorithm

The interval in seconds is converted to a frame interval:

```python
interval_frames = max(1, round(fps * interval_seconds))
```

At FPS 30 and an interval of 2 seconds, frames are sampled approximately every 60 frames. The loop starts at frame 0, uses the frame number modulo the interval, and saves only matching frames.

For a frame at frame number N:

```text
timestamp_seconds = frame_number / fps
```

`cv2.imwrite()` determines whether the JPG write succeeded. One frame buffer is reused at a time and deleted after processing.

Frame filenames follow this pattern:

```text
<video_id>_frame_<8-digit-frame-number>.jpg
```

Example:

```text
fd4aaa69-2c37-5bb1-8330-9a1d1daa1891_frame_00000120.jpg
```

Files are stored under:

```text
data/frames/<video_id>/
```

The extraction function deletes an existing output directory for the video before recreating it. This is only reached after duplicate checks allow reprocessing or processing a video not already marked successful.

### 6.5 Frame metadata fields

| Field | Meaning |
|---|---|
| `frame_id` | Deterministic UUID derived from video ID and frame number. |
| `video_id` | Foreign key to the video row. |
| `frame_number` | Original sequential frame index. |
| `timestamp_seconds` | Frame time relative to the start of the video. |
| `frame_path` | Absolute resolved JPG path. |
| `width` | JPG frame width. |
| `height` | JPG frame height. |
| `extraction_timestamp` | UTC timestamp. |

## 7. Idempotency and Duplicate Handling

The stable duplicate key is the SHA-256 file hash, not the file name or path.

The pipeline also generates a deterministic UUID v5 from the hash:

```text
SHA-256(file bytes) -> file_hash
file_hash -> UUIDv5(namespace + file_hash) -> video_id
```

Duplicate protection has two layers:

1. `processed/<file_hash>.json`
   - A local marker for successful or failed processing.
2. PostgreSQL `videos.file_hash`
   - Unique database identity for the file.

By default:

- A successful database record is skipped.
- A successful local marker is skipped.
- A failed record or marker is not considered a successful duplicate and can be retried.
- Reprocessing is disabled unless `.env` sets `REPROCESS_VIDEOS=true` or `--reprocess` is supplied.

When reprocessing is enabled, frame extraction replaces existing JPGs in the video's frame directory and PostgreSQL replaces existing frame rows in a transaction.

This is a content-based strategy: renaming a video does not create a duplicate, while changing one byte produces a new file hash.

## 8. PostgreSQL Module

Primary implementation: `src/database/database.py`

### 8.1 Connection settings

The database module loads:

- `DB_HOST`
- `DB_PORT`
- `DB_NAME`
- `DB_USER`
- `DB_PASSWORD`

It builds a SQLAlchemy URL using `postgresql+psycopg2://` and creates an engine with `pool_pre_ping=True`.

`get_engine()` is reusable. `test_connection()` executes `SELECT 1`. `verify_schema()` checks that required UUID key columns exist and that `videos` and `frames` exist.

The database module does not create PostgreSQL databases or intentionally create missing tables. Run `sql/create_tables.sql` manually in pgAdmin or psql.

### 8.2 Connection behavior

Before processing, the pipeline:

1. Creates a SQLAlchemy engine.
2. Executes a connection test.
3. Verifies the schema.
4. Stops the pipeline if the database or schema is unusable.

Database loading can be bypassed with `--skip-database`; in that mode, frame extraction and local processed markers still operate.

## 9. Database Schema

Schema script: `sql/create_tables.sql`

Reset script: `sql/reset_tables.sql`

### 9.1 `videos`

| Column | PostgreSQL type | Constraint |
|---|---|---|
| `video_id` | UUID | Primary key |
| `file_hash` | VARCHAR(64) | Unique, not null |
| `video_name` | VARCHAR(512) | Not null |
| `video_path` | TEXT | Not null |
| `file_size_mb` | NUMERIC(12,4) | Not null |
| `duration_seconds` | NUMERIC(12,4) | Nullable |
| `fps` | NUMERIC(10,4) | Nullable |
| `total_frames` | INTEGER | Nullable |
| `width` | INTEGER | Nullable |
| `height` | INTEGER | Nullable |
| `resolution` | VARCHAR(32) | Nullable |
| `ingestion_timestamp` | TIMESTAMPTZ | Not null |
| `processing_status` | VARCHAR(32) | Restricted to success/failed/skipped |
| `error_message` | TEXT | Nullable |

Indexes exist for:

- `processing_status`
- `video_name`

### 9.2 `frames`

| Column | PostgreSQL type | Constraint |
|---|---|---|
| `frame_id` | UUID | Primary key |
| `video_id` | UUID | Foreign key, not null |
| `frame_number` | INTEGER | Non-negative, not null |
| `timestamp_seconds` | NUMERIC(12,4) | Not null |
| `frame_path` | TEXT | Not null |
| `width` | INTEGER | Not null |
| `height` | INTEGER | Not null |
| `extraction_timestamp` | TIMESTAMPTZ | Not null |

The `(video_id, frame_number)` pair is unique. Deleting a video cascades to its frame rows.

## 10. Transaction and Load Behavior

`upsert_video_and_frames()` performs one SQLAlchemy transaction:

1. Insert or update the video by `file_hash`.
2. Delete existing frame rows for the video.
3. Insert the new frame rows.
4. Commit only after all statements succeed.

The video upsert updates metadata and status on a hash conflict.

Database errors are logged and rolled back. A database failure in one video does not silently mark it as complete. The process function catches database and general exceptions and continues with the next video.

## 11. Logging

The pipeline creates timestamped log files in `logs/`, such as:

```text
logs/ingestion_20261211_170030.log
```

It sends the same log format to the console and file:

```text
timestamp | level | logger | message
```

The log records:

- Pipeline start and finish
- Raw-directory discovery
- Unsupported files
- Validation pass/fail
- Metadata extraction
- Frame save progress
- Database connection and schema checks
- Database loads
- Duplicate skips
- Frame write failures
- Per-video and pipeline exceptions

## 12. Configuration

The `.env.example` template is:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=video_analytics
DB_USER=postgres
DB_PASSWORD=your_password_here

FRAME_INTERVAL_SECONDS=2
REPROCESS_VIDEOS=false
LOG_LEVEL=INFO
```

Configuration behavior:

- `FRAME_INTERVAL_SECONDS` must be a positive number.
- `REPROCESS_VIDEOS` accepts `1`, `true`, `yes`, or `y` to enable reprocessing.
- `LOG_LEVEL` is passed to Python logging and defaults to `INFO`.
- `.env` is excluded from Git.

CLI overrides:

```powershell
python -m src.ingestion.video_ingestion --frame-interval 1
python -m src.ingestion.video_ingestion --reprocess
python -m src.ingestion.video_ingestion --skip-database
python -m src.ingestion.video_ingestion --frame-interval 1 --reprocess
```

The CLI frame interval override takes precedence over `.env`. The `--reprocess` flag takes precedence over `REPROCESS_VIDEOS`.

## 13. Windows Setup

From PowerShell:

```powershell
cd "C:\Users\USER\Desktop\Data Engineering\New folder (2)\Intelligent-Video-Analytics"

python --version
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

PostgreSQL setup:

1. Create a database in pgAdmin.
2. Name it `video_analytics`, or use another name in `.env`.
3. Open `sql/create_tables.sql` in pgAdmin Query Tool.
4. Execute it against that database.

Test database access:

```powershell
python -m src.database.database
```

Run all unit tests:

```powershell
python -m pytest tests/test_video_ingestion.py -v
```

Run the pipeline:

```powershell
python -m src.ingestion.video_ingestion
```

## 14. Unit Test Coverage

Test file: `tests/test_video_ingestion.py`

The test suite currently covers:

- Empty raw directory
- Discovery of supported video files
- Skipping unsupported files
- Valid synthetic video metadata
- Invalid/corrupt video handling
- A corrupt video that does not stop a valid video
- Frame extraction
- Timestamp calculation
- Duration calculation
- Duplicate video handling in local and reprocessing modes
- SHA-256 hash stability

Tests generate small MP4 videos using `cv2.VideoWriter`; they do not require a real PostgreSQL database or credentials.

## 15. Inspection Queries

Inspect videos:

```sql
SELECT
    video_id,
    video_name,
    file_size_mb,
    duration_seconds,
    fps,
    total_frames,
    resolution,
    processing_status,
    ingestion_timestamp
FROM videos
ORDER BY ingestion_timestamp DESC;
```

Inspect frames:

```sql
SELECT
    f.frame_id,
    v.video_name,
    f.frame_number,
    f.timestamp_seconds,
    f.frame_path,
    f.width,
    f.height,
    f.extraction_timestamp
FROM frames AS f
JOIN videos AS v ON v.video_id = f.video_id
ORDER BY v.video_name, f.frame_number;
```

Count frames per video:

```sql
SELECT
    v.video_name,
    COUNT(f.frame_id) AS frame_count
FROM videos AS v
LEFT JOIN frames AS f ON f.video_id = v.video_id
GROUP BY v.video_name
ORDER BY v.video_name;
```

Inspect status totals:

```sql
SELECT processing_status, COUNT(*) AS video_count
FROM videos
GROUP BY processing_status;
```

## 16. Troubleshooting

| Problem | Likely cause or action |
|---|---|
| Missing database settings | Copy `.env.example` to `.env` and fill in all values. |
| Database connection failure | Check PostgreSQL service, host, port, database name, user, and password. |
| Missing `videos` or `frames` | Run `sql/create_tables.sql` against the selected database. |
| UUID/bigint mismatch | Run `sql/reset_tables.sql` against the correct database to replace old tables. It deletes existing rows. |
| Video is skipped | It was already marked successful. Use `--reprocess` or set `REPROCESS_VIDEOS=true`. |
| Unsupported file ignored | Confirm it has `.mp4`, `.avi`, `.mov`, or `.mkv` extension. |
| No readable frames | Codec or file may be corrupt or unsupported by OpenCV. |
| No frame files | Check logs, frame interval, and validation status. |
| Activation blocked | Use process-level Bypass execution policy. |
| Slow extraction | Increase `FRAME_INTERVAL_SECONDS` or use a shorter test clip. |
| Invalid frame interval | The `.env` value must be numeric and greater than zero. |

## 17. Memory and Performance Decisions

The implementation is suitable for the stated low-memory environment because:

- It streams the video through `cv2.VideoCapture`.
- It retains only the current frame in the extraction loop.
- It hashes files in 1 MB chunks.
- It uses SQLAlchemy row dictionaries instead of pandas.
- It avoids writing every frame unless requested.
- Frame extraction defaults to one frame every 2 seconds.

It may be slower on CPU-only machines, especially for high-resolution, high-FPS videos.

## 18. Deliberate Stage 1 Boundaries

Do not add these features when maintaining Stage 1 unless the user explicitly starts a new stage:

- YOLO or other models
- Object detection
- Tracking
- OCR
- NLP
- Vector databases
- Airflow
- dbt
- Dashboards
- Redis or RabbitMQ
- Full video buffering
- pandas ETL
- Automatic database creation

## 19. Safe Change Instructions for Future ChatGPT Work

Before changing code, ChatGPT should:

1. Read the relevant source and test files.
2. Preserve existing CLI behavior unless explicitly asked to change it.
3. Keep database credentials in `.env`.
4. Keep file hashing chunked and frame extraction streaming.
5. Add focused tests for behavior changes.
6. Run:

```powershell
python -m compileall -q src tests
python -m pytest tests/test_video_ingestion.py -v
```

7. Run `python -m src.database.database` before a database pipeline run.
8. Report real test and database results, not assumed results.
9. Never print or commit database passwords.
10. Avoid destructive SQL except when explicitly requested and warn that `sql/reset_tables.sql` deletes data.

## 20. Recommended ChatGPT Prompt

Copy and use this prompt with this project context:

```text
You are working as a senior Python Data Engineer on the Intelligent Video Analytics Stage 1 project described in CHATGPT_PROJECT_CONTEXT.md.

The project uses OpenCV, SQLAlchemy, psycopg2, python-dotenv, and PostgreSQL. Keep Stage 1 boundaries: do not add YOLO, detection, tracking, OCR, NLP, Airflow, dbt, dashboards, or unnecessary dependencies.

Before editing:
1. Inspect the relevant files.
2. Preserve existing behavior unless I explicitly request a change.
3. Keep secrets in .env.
4. Keep video and file processing memory-efficient.
5. Use the existing SHA-256 hash and UUID conventions.
6. Make database operations transactional.
7. Add focused tests only for behavior that changes.

After editing:
1. Run Python syntax validation.
2. Run the Stage 1 unit tests.
3. Test the PostgreSQL connection if credentials are available.
4. Run the pipeline if the database and a sample video are available.
5. Report the exact command results.
6. Clearly identify missing credentials or files rather than assuming success.

First inspect the project and tell me:
- Which files are relevant to my request.
- What behavior may be affected.
- What tests should be added or changed.
```

## 21. Stage 2 Implementation

Stage 2 is implemented as an independent pipeline that consumes Stage 1 JPG files. It does not open original videos.

Technology added for Stage 2:

- Ultralytics
- PyTorch CPU runtime
- YOLO11n
- OpenCV annotation rendering

Observed package versions:

- Ultralytics `8.4.234`
- PyTorch `2.15.0+cpu`
- Workspace Python `3.14.7`

The target environment remains Windows with Python 3.12; the live verification used the workspace virtual environment.

## 22. Stage 2 Project Structure

```text
src/
|-- detection/
|   |-- __init__.py
|   `-- object_detection.py
`-- database/
    `-- database.py

sql/
|-- create_tables.sql
|-- reset_tables.sql
`-- create_detections_table.sql

data/
`-- processed/
    `-- detections/
        `-- <video_id>/

tests/
|-- test_video_ingestion.py
`-- test_object_detection.py
```

Important responsibilities:

- `src/detection/object_detection.py`
  - Loads Stage 2 configuration.
  - Loads one YOLO model.
  - Fetches unprocessed Stage 1 frame metadata.
  - Reads one JPG through OpenCV.
  - Runs YOLO inference on CPU.
  - Converts boxes and classes into database records.
  - Saves an annotated JPG.
  - Updates detection status and detections.
- `src/database/database.py`
  - Preserves Stage 1 connection and load logic.
  - Adds Stage 2 schema verification.
  - Fetches unprocessed frames.
  - Replaces detections transactionally.
  - Records frame success or failure.
- `sql/create_detections_table.sql`
  - Additively creates the Stage 2 tables.
  - Does not recreate Stage 1 tables or delete existing rows.

## 23. Stage 2 Database Tables

### `detections`

| Column | PostgreSQL type | Constraint |
|---|---|---|
| `detection_id` | UUID | Primary key |
| `video_id` | UUID | Foreign key to `videos.video_id` |
| `frame_id` | UUID | Foreign key to `frames.frame_id` |
| `class_id` | INTEGER | Not null |
| `class_name` | VARCHAR(128) | Not null |
| `confidence` | NUMERIC(6,4) | Between 0 and 1 |
| `x1` | NUMERIC(12,4) | Bounding-box coordinate |
| `y1` | NUMERIC(12,4) | Bounding-box coordinate |
| `x2` | NUMERIC(12,4) | Bounding-box coordinate |
| `y2` | NUMERIC(12,4) | Bounding-box coordinate |
| `detection_timestamp` | TIMESTAMPTZ | Not null |

Constraints:

- Video and frame foreign keys cascade on delete.
- `(frame_id, class_id, x1, y1, x2, y2)` is unique.
- `x2 >= x1` and `y2 >= y1`.
- Confidence must be from 0 through 1.

Indexes exist on `video_id` and `frame_id`.

### `frame_detection_status`

| Column | PostgreSQL type | Constraint |
|---|---|---|
| `frame_id` | UUID | Primary key and foreign key to `frames.frame_id` |
| `video_id` | UUID | Foreign key to `videos.video_id` |
| `processing_status` | VARCHAR(32) | `success` or `failed` |
| `object_count` | INTEGER | Default 0 |
| `processing_timestamp` | TIMESTAMPTZ | Not null |
| `error_message` | TEXT | Nullable |

Indexes exist on `video_id` and `processing_status`.

## 24. Stage 2 Detection Workflow

```text
Stage 1 frame row
    |
    v
Frame status check
    |
    +-- success status + no --reprocess -> skip
    |
    `-- missing status or failed status
            |
            v
Read JPG with OpenCV
            |
            v
YOLO11n prediction on CPU
            |
            v
Convert boxes/classes/confidence
            |
            +--> annotated JPG under data/processed/detections/
            |
            `--> PostgreSQL detections transaction
                    |
                    `--> frame_detection_status success/failed
```

The pipeline uses one model instance for the complete run. Only one frame image is loaded and processed at a time.

## 25. Stage 2 Configuration

Environment variables:

```dotenv
YOLO_MODEL=yolo11n.pt
YOLO_CONFIDENCE=0.25
YOLO_IMAGE_SIZE=640
YOLO_DEVICE=cpu
REPROCESS_DETECTION_FRAMES=false
```

- `YOLO_CONFIDENCE` must be between 0 and 1.
- `YOLO_IMAGE_SIZE` must be at least 32.
- `YOLO_DEVICE=cpu` forces CPU inference.
- `REPROCESS_DETECTION_FRAMES=true` processes successful frames again.
- `--reprocess` overrides the `.env` rerun setting.
- `--confidence` and `--image-size` override `.env` values for the CLI run.

The first run downloads `yolo11n.pt` from the Ultralytics assets host if it is not cached locally.

## 26. Stage 2 Rerun Strategy

1. Successful `frame_detection_status` rows are skipped.
2. Missing status rows are processed.
3. Failed status rows are retried.
4. Reprocessing mode processes all Stage 1 successful-frame rows.
5. Reprocessing replaces existing detections for that frame in one transaction.
6. The frame status is then updated to success or failed.

A failed frame removes stale detections and records an error message for retry.

## 27. Stage 2 Commands

Install dependencies:

```powershell
cd "C:\Users\USER\Desktop\Data Engineering\New folder (2)\Intelligent-Video-Analytics"
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Apply the additive migration in pgAdmin:

```text
sql/create_detections_table.sql
```

Run detection:

```powershell
python -m src.detection.object_detection
```

Reprocess all frames:

```powershell
python -m src.detection.object_detection --reprocess
```

Override configuration:

```powershell
python -m src.detection.object_detection --confidence 0.30 --image-size 640
```

Run tests:

```powershell
python -m pytest tests/test_video_ingestion.py tests/test_object_detection.py -v
```

## 28. Stage 2 Verified Status

- Ultralytics package imported successfully.
- PyTorch reported CPU-only build `2.15.0+cpu`.
- PostgreSQL connectivity succeeded.
- The additive migration was applied successfully.
- Both Stage 2 tables exist.
- Existing Stage 1 tables and records were preserved.
- Six extracted JPG frames were found.
- Six frames were processed successfully.
- 110 object detections were inserted.
- Six detection status rows are successful.
- Six annotated images were saved.
- There were zero invalid video/frame/detection cross-links.
- A rerun found zero unprocessed frames.
- The rerun left detection and status counts unchanged at 110 and 6.
- Combined tests: 17 passed.
- Stage 1-only tests: 9 passed.
- Stage 2 tests: 8 passed.

Live Stage 2 run:

- Model: `yolo11n.pt`
- Device: CPU
- Confidence: 0.25
- Image size: 640
- Frames found: 6
- Frames processed: 6
- Frames failed: 0
- Objects detected: 110
- Annotated images: 6

## 29. Stage 2 SQL Verification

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
SELECT
    f.frame_number,
    f.timestamp_seconds,
    COUNT(d.detection_id) AS detection_count
FROM frames f
LEFT JOIN detections d ON d.frame_id = f.frame_id
GROUP BY f.frame_id, f.frame_number, f.timestamp_seconds
ORDER BY f.frame_number;
```

```sql
SELECT
    v.video_name,
    COUNT(DISTINCT d.frame_id) AS detected_frames,
    COUNT(d.detection_id) AS detection_count
FROM detections d
JOIN videos v ON v.video_id = d.video_id
GROUP BY v.video_name;
```

## 30. Current Project Status

- Stage 1: completed and verified.
- Stage 2: completed and verified against live PostgreSQL and six existing frames.
- Stage 3: completed and verified against live PostgreSQL and existing Stage 2 detections.
- Stage 3 continuous-video upgrade: completed and verified against the original MP4.
- Stage 4: not started.

## 39. Continuous Video Tracking Upgrade

Stage 3 was upgraded from sparse extracted-frame tracking to original-video continuous tracking.

The continuous workflow is:

```text
data/raw/<video>.mp4
    -> OpenCV frame-by-frame reading
    -> YOLO11n prediction on each processed frame
    -> Ultralytics ByteTrack association
    -> Tracking IDs and bounding boxes
    -> Annotated MP4 output
    -> continuous_tracks
    -> continuous_tracking_observations
    -> continuous_tracking_status
```

The pipeline uses one YOLO model and one ByteTracker instance per video. It does not load the full video or all frames into memory. It processes one OpenCV frame at a time.

Default continuous settings:

```dotenv
CONTINUOUS_TRACK_FRAME_STRIDE=1
CONTINUOUS_TRACK_CONFIDENCE=0.25
CONTINUOUS_TRACK_IMAGE_SIZE=640
BYTETRACK_TRACK_BUFFER=30
YOLO_MODEL=yolo11n.pt
YOLO_DEVICE=cpu
```

The frame stride controls which original frames are processed:

- Stride `1`: every frame
- Stride `2`: frames 0, 2, 4, and so on
- Stride `5`: frames 0, 5, 10, and so on

Larger strides reduce CPU time and output data size but reduce temporal continuity and tracking accuracy.

## 40. Continuous Tracking Database Tables

### `continuous_tracks`

Stores one aggregate row for each tracker-generated object:

- `continuous_track_id` UUID primary key
- `video_id` foreign key to `videos.video_id`
- `tracker_id`
- `class_id`
- `class_name`
- `first_frame_number`
- `last_frame_number`
- `first_seen_timestamp`
- `last_seen_timestamp`
- `total_observations`
- `created_at`
- `updated_at`

The `(video_id, tracker_id)` pair is unique.

### `continuous_tracking_observations`

Stores every individual continuous-frame track observation:

- `observation_id` UUID primary key
- `continuous_track_id` foreign key
- `video_id` foreign key
- `frame_number`
- `timestamp_seconds`
- `tracker_id`
- `class_id`
- `class_name`
- `confidence`
- `x1`, `y1`, `x2`, `y2`
- `created_at`

The `(video_id, frame_number, tracker_id)` pair is unique. These observations do not reference sparse Stage 2 detection IDs because continuous YOLO detections are newly generated from original video frames.

### `continuous_tracking_status`

Stores video-level continuous processing state:

- `video_id`
- `processing_status`
- `total_frames`
- `frames_processed`
- `frame_stride`
- `fps`
- `confidence`
- `image_size`
- `unique_track_count`
- `observation_count`
- `output_video_path`
- `processing_timestamp`
- `error_message`

## 41. Continuous Tracking Output

Annotated output MP4 files are stored at:

```text
data/processed/tracking/<video_id>/<video_name>_tracked.mp4
```

The generated box labels include:

- Tracking ID
- Class name
- Confidence score

## 42. Continuous Tracking Commands

Normal continuous tracking:

```powershell
python -m src.tracking.object_tracking
```

Process one video:

```powershell
python -m src.tracking.object_tracking --video-id <video-uuid>
```

Reprocess and replace continuous tracking results:

```powershell
python -m src.tracking.object_tracking --reprocess
```

Run tests:

```powershell
python -m pytest tests/ -v
```

## 43. Verified Continuous Tracking Results

Live verification for `traffic_video.mp4`:

- Total source frames: 310
- FPS: 30
- Frame stride: 1
- Frames processed: 310
- YOLO/image size: 640
- Confidence: 0.25
- CPU device
- Unique continuous tracks: 88
- Continuous observations: 5,333
- Failed continuous processing status rows: 0
- Duplicate `(video_id, frame_number, tracker_id)` observations: 0
- Annotated MP4: present
- Annotated MP4 size: 23,586,849 bytes

Continuous track class totals:

- Car: 47
- Truck: 14
- Person: 12
- Bus: 9
- Motorcycle: 6

The older sparse tracking result remains in PostgreSQL and was not overwritten:

- Sparse tracks: 19
- Sparse tracked detections: 71

Normal rerun behavior was verified: the successful continuous video was skipped. `--reprocess` was also verified and replaced the continuous results without changing Stage 1 or Stage 2 data. Reprocessing returned the same live counts of 310 frames, 88 tracks, and 5,333 observations.

Full test suite: 28 tests passed.

The actual annotated MP4 should be visually inspected before claiming improved accuracy. The higher observation count demonstrates denser processing, not automatic proof that every tracking identity is correct.

## 31. Stage 3 Implementation

Stage 3 associates existing Stage 2 detections across the chronological Stage 1 frame sequence using the Ultralytics implementation of ByteTrack. It does not rerun YOLO inference and does not change Stage 1 or Stage 2 records.

The implementation uses existing PostgreSQL detections as the ByteTrack input:

```text
detections table
    -> convert to Ultralytics Boxes
    -> one BYTETracker instance per video
    -> chronological frame update
    -> tracks and tracked_detections
```

Tracker configuration is:

- High threshold: `0.25`
- Low threshold: `0.10`
- New-track threshold: `0.25`
- Match threshold: `0.8`
- Track buffer: `30`
- Device: CPU; no model inference is performed by Stage 3

## 32. Stage 3 Project Structure

```text
src/
|-- tracking/
|   |-- __init__.py
|   `-- object_tracking.py
`-- database/
    `-- database.py

sql/
|-- create_tracking_tables.sql
`-- verify_stage3.sql

tests/
`-- test_object_tracking.py
```

The tracking module separates concerns:

- Configuration loading
- ByteTrack tracker creation
- PostgreSQL detection conversion
- Chronological frame processing
- Track aggregation
- Transactional Stage 3 database replacement
- Per-frame and per-video status handling

## 33. Stage 3 Database Tables

### `tracks`

| Column | PostgreSQL type | Constraint |
|---|---|---|
| `track_id` | UUID | Primary key |
| `video_id` | UUID | Foreign key to `videos.video_id` |
| `tracker_id` | INTEGER | Tracker-generated ID |
| `class_id` | INTEGER | Not null |
| `class_name` | VARCHAR(128) | Not null |
| `first_seen_timestamp` | NUMERIC(12,4) | Relative frame timestamp |
| `last_seen_timestamp` | NUMERIC(12,4) | Relative frame timestamp |
| `total_detections` | INTEGER | Non-negative observation count |
| `created_at` | TIMESTAMPTZ | Not null |

The `(video_id, tracker_id)` pair is unique.

### `tracked_detections`

| Column | PostgreSQL type | Constraint |
|---|---|---|
| `tracked_detection_id` | UUID | Primary key |
| `track_id` | UUID | Foreign key to `tracks.track_id` |
| `video_id` | UUID | Foreign key to `videos.video_id` |
| `frame_id` | UUID | Foreign key to `frames.frame_id` |
| `detection_id` | UUID | Foreign key to `detections.detection_id` |
| `tracker_id` | INTEGER | Tracker-generated ID |
| `frame_timestamp` | NUMERIC(12,4) | Relative frame timestamp |
| `x1/y1/x2/y2` | NUMERIC(12,4) | ByteTrack box coordinates |
| `confidence` | NUMERIC(6,4) | Original Stage 2 confidence |
| `created_at` | TIMESTAMPTZ | Not null |

The `(frame_id, detection_id)` pair is unique.

### `frame_tracking_status`

Stores success or failure for every processed frame. It includes:

- `frame_id`
- `video_id`
- `processing_status`
- `tracked_object_count`
- `processing_timestamp`
- `error_message`

### `video_tracking_status`

Stores success or failure for one video. It includes:

- `video_id`
- `processing_status`
- `processed_frame_count`
- `unique_track_count`
- `processing_timestamp`
- `error_message`

## 34. Tracking ID Assignment

The Ultralytics ByteTrack update method assigns tracker IDs independently for each ByteTracker instance. Therefore IDs are unique within a video.

Deterministic database identity is also derived:

```text
track_id = UUID5(video_id + tracker_id)
tracked_detection_id = UUID5(frame_id + detection_id + tracker_id)
```

Sparse Stage 1 sampling means two detections separated by two seconds may be associated only if ByteTrack's Kalman filtering and matching heuristics consider them compatible. The implementation does not claim continuous real-time identity.

## 35. Stage 3 Reprocessing

Normal execution:

- A video with successful `video_tracking_status` is skipped.
- A failed video is retried.

Reprocessing:

- `--reprocess` processes all applicable videos.
- Only Stage 3 records for the selected video are replaced.
- Existing Stage 1 and Stage 2 rows remain unchanged.
- Existing tracks and tracked detections are deleted and recreated transactionally for that video.

## 36. Stage 3 Commands

Run normal tracking:

```powershell
python -m src.tracking.object_tracking
```

Process one video:

```powershell
python -m src.tracking.object_tracking --video-id 00000000-0000-0000-0000-000000000000
```

Reprocess:

```powershell
python -m src.tracking.object_tracking --reprocess
```

Run all tests:

```powershell
python -m pytest tests/ -v
```

Execute SQL verification:

```text
sql/verify_stage3.sql
```

## 37. Stage 3 Verified Results

Live verification in PostgreSQL:

- PostgreSQL connection: succeeded
- Stage 3 schema: succeeded
- Videos processed: 1
- Frames processed: 6
- Failed frames: 0
- Unique tracks: 19
- Tracked detection records: 71
- Invalid Stage 3 cross-links: 0
- Normal rerun: skipped the already-successful video
- Reprocessing: processed 1 video and replaced Stage 3 rows
- Reprocessing remained stable at 19 tracks and 71 tracked detections

Tracked detections by frame:

| Frame number | Tracked detections |
|---|---:|
| 0 | 17 |
| 60 | 16 |
| 120 | 16 |
| 180 | 8 |
| 240 | 7 |
| 300 | 7 |

Track class totals:

- Car: 14 tracks
- Bus: 4 tracks
- Truck: 1 track

Combined test suite:

- 26 tests passed
- Stage 1 tests: 9 passed
- Stage 2 tests: 8 passed
- Stage 3 tests: 9 passed

## 38. Stage 3 Known Limitations

- Stage 1 provides frames every two seconds, not continuous video frames.
- Vehicles may move substantially between frame timestamps.
- ByteTrack associations are therefore less reliable than real-time continuous tracking.
- Stage 3 uses existing Stage 2 detections and cannot recover objects missed by Stage 2.
- Tracking IDs are not guaranteed to represent the same physical object across long occlusions or large movements.
- Stage 3 processes only successfully ingested Stage 1 videos and frames.
- No annotated tracking images are currently generated; database relationships are the Stage 3 output.
