# VERITAS inference app

Upload one image. Each face is classified independently (OpenForensics Full VERITAS). Fake faces get a localization mask.

**Teammates: start at [`../APP_SETUP.md`](../APP_SETUP.md)** — copy `veritas_v4_1_140k_best.pt` from the `04_full_veritas` notebook into `models/`, then start backend and frontend.

```text
Next.js (localhost:3000)
        │  POST /predict
        ↓
FastAPI (localhost:8000)
        │
Face detector → crop / letterbox 600px → Full VERITAS → masks
```

The app loads `models/veritas_v4_1_140k_best.pt`. Weights are not in git.
