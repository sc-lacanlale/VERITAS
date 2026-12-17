# VERITAS app — teammate setup

The UI classifies each detected face as real or fake (OpenForensics Full VERITAS) and draws a localization mask on fakes.

You need **Python 3.10+**, **Node 18+**, and the trained checkpoint. The weights are not in git.

## 1. Get the code

```bash
git clone https://github.com/sc-lacanlale/VERITAS.git
cd VERITAS
```

## 2. Download the model

Copy `veritas_v4_1_140k_best.pt` from the `04_full_veritas` notebook output (`checkpoints/veritas_v4_1_140k_best.pt`).

Put it here, exact name:

```text
models/veritas_v4_1_140k_best.pt
```

Optional: `MODEL_CHECKPOINT=C:\path\to\veritas_v4_1_140k_best.pt`

Do **not** commit the weights.

## 3. Backend

```bash
cd veritas-app/backend
pip install -r requirements.txt
python app.py
```

Wait for `VERITAS loaded` and `Inference service ready`. First start can take a minute. GPU is used if CUDA is installed; otherwise CPU.

Check: http://localhost:8000/health

You should see `"ok": true`, `"checkpoint": "veritas_v4_1_140k_best.pt"`.

## 4. Frontend

In a second terminal:

```bash
cd veritas-app/frontend
npm install
npm run dev
```

Open http://localhost:3000

Upload a `.jpg` / `.png` / `.webp` → **Analyze Image**.

## 5. If it fails

| Symptom | Fix |
| --- | --- |
| `/health` says `MODEL_NOT_CONFIGURED` | Checkpoint missing or wrong folder. Path must be `models/veritas_v4_1_140k_best.pt` |
| Port 8000 in use | Stop the other `python app.py` |
| Frontend cannot reach API | Backend must be on port 8000. Frontend is 3000 |
| First load is slow | Normal (~800 MB weights) |

Tests (no checkpoint needed):

```bash
cd veritas-app/backend
pytest tests/test_inference.py -q
```
