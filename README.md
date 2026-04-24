# Face Verification Check-In System

Real-time webcam face verification using MediaPipe face detection, ArcFace ONNX embeddings, cosine-distance matching, and PostgreSQL-backed enrollment.

This project is a local prototype for check-in and identity verification workflows. It is designed for learning, experimentation, and demonstration, not production access control.

## What It Does

- Enrolls a person from a webcam frame into PostgreSQL.
- Converts detected faces into 512-dimensional ArcFace embeddings.
- Verifies a live webcam face against enrolled identities.
- Requires a stable match for a configurable number of seconds before accepting.
- Avoids saving face images by default.

## Highlights

- Real-time webcam enrollment and verification.
- MediaPipe face detection with ArcFace ONNX embeddings.
- PostgreSQL-backed identity and embedding storage.
- Cosine-distance matching with configurable thresholds.
- Temporal match stabilization to reduce one-frame false accepts.
- Privacy-first defaults: local face snapshots are disabled and ignored by Git.

## Architecture

```text
webcam frame
  -> MediaPipe face detector
  -> face crop
  -> ArcFace ONNX embedding
  -> cosine-distance match against PostgreSQL embeddings
  -> OpenCV verification overlay
```

Main modules:

- `app/enroll.py`: webcam enrollment CLI.
- `app/verify.py`: webcam verification CLI.
- `app/face_model.py`: ArcFace ONNX preprocessing and embedding.
- `app/detector.py`: MediaPipe face detection.
- `app/matching.py`: embedding matching and temporal stability logic.
- `app/db.py`: PostgreSQL persistence.
- `sql/schema.sql`: database schema.

## Privacy And Security

Face images and face embeddings are biometric data. Treat them as sensitive.

- Do not commit real face images, embeddings, database dumps, or `.env` files.
- Get consent before enrolling anyone.
- Use only local demo data or synthetic/sample data for public demos.
- Rotate any database password that has ever been committed or shared.
- The default enrollment path stores embeddings in PostgreSQL and does not save face crops.
- If `FACE_VERIFY_SAVE_SNAPSHOTS=true` or `--save-snapshot` is used, local captures are written under `data/faces/`, which is gitignored.
- This project does not include liveness detection or anti-spoofing, so it should not be used for real access control.

## Setup

Use Python 3.12 or a recent Python 3.10+ environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
set -a
source .env
set +a
```

Create a PostgreSQL database and load the schema:

```bash
createdb face_verification
psql "$FACE_VERIFY_DATABASE_URL" -f sql/schema.sql
```

Place an ArcFace-compatible ONNX model at:

```text
app/models/arcface.onnx
```

Or set `FACE_VERIFY_MODEL_PATH` in `.env`. Model weights are intentionally ignored because they are large and may have separate license terms.

## Usage

For a new terminal, load environment variables first:

```bash
set -a
source .env
set +a
```

Enroll an identity:

```bash
python -m app.enroll --camera-index 0 --user-id demo-user --name "Demo User"
```

Verify a live face:

```bash
python -m app.verify --camera-index 0
```

Useful overrides:

```bash
python -m app.verify --threshold 0.35 --match-seconds 2.0 --frame-fps 15
python -m app.enroll --save-snapshot
```

## Tests

The unit tests cover non-camera logic such as config loading, cosine matching, identity selection, and stability tracking.

```bash
python -m unittest discover -s tests
```

## Limitations

- No liveness detection or spoof resistance.
- No formal accuracy evaluation yet.
- Threshold calibration depends on camera, lighting, model, and enrollment quality.
- PostgreSQL is required for the current enrollment/verification flow.
- OpenCV webcam windows require a local desktop session.
