# Deploying the Event Probability Engine API

`api.py` wraps the whole framework in a FastAPI app. Once deployed, you get a
public link like `https://your-app.onrender.com` with interactive docs at
`https://your-app.onrender.com/docs`.

## Test it locally first

```bash
pip install -r requirements.txt
uvicorn api:app --reload
```

Open http://127.0.0.1:8000/docs — Swagger UI, click any endpoint, "Try it out".

Quick smoke test:
```bash
curl -X POST http://127.0.0.1:8000/demo
curl "http://127.0.0.1:8000/probability/event_070?days=30&with_confidence=true"
```

## Option A — Render (recommended, free tier, easiest)

1. Push this folder to a GitHub repo.
2. Go to https://render.com → New → Web Service → connect the repo.
3. Settings:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
   - **Instance type:** Free
4. Deploy. You'll get a URL like `https://event-probability-engine.onrender.com`.

Note: Render's free tier sleeps after inactivity — first request after a
while takes ~30s to wake up.

## Option B — Railway

1. Push to GitHub.
2. https://railway.app → New Project → Deploy from GitHub repo.
3. Railway auto-detects the `Procfile` and Python app — no config needed.
4. It assigns a public domain under Settings → Networking → Generate Domain.

## Option C — Fly.io

```bash
fly launch      # auto-detects Python, creates fly.toml
fly deploy
```

## Option D — PythonAnywhere (simplest for beginners, no GitHub needed)

1. Sign up at pythonanywhere.com, open a Bash console.
2. Upload all files (or `git clone` your repo).
3. `pip install -r requirements.txt --user`
4. Configure a new Web App → Manual config → point the WSGI file to load
   `api:app` via an ASGI adapter (PythonAnywhere free tier is WSGI-only, so
   this option needs a bit more setup than the others — Render/Railway are
   simpler for FastAPI specifically).

## How the API is structured (once live)

- `POST /demo` — builds a session on the built-in synthetic dataset (fast way to try it)
- `POST /build` — upload your own CSV (multipart file), builds a session from it
- `GET /events` — list queryable event_ids
- `GET /probability/{event_id}?days=30&with_confidence=true`
- `GET /joint?event_a=...&event_b=...&days=...`
- `GET /conditional?event_a=...&event_b=...&days=...`
- `GET /union?event_ids=A&event_ids=B&days=...`
- `GET /relationship?event_a=...&event_b=...`
- `GET /report/{event_id}` — full diagnostic text
- `GET /top-events?days=30&top_n=10`
- `GET /dependency-summary`
- `DELETE /session/{session_id}` — free memory

All endpoints accept a `session_id` query param (default `"default"`) so
multiple datasets can be built and queried independently in the same
deployment.

## Important limitation to know before hosting publicly

Sessions are stored **in memory** (`_SESSIONS` dict in `api.py`). This means:
- Anyone hitting your public link shares the same sessions unless they pass
  a unique `session_id`.
- Restarting the server (e.g., a free-tier host sleeping/waking, or a new
  deploy) wipes all built sessions — callers need to re-run `/demo` or
  `/build` after that.
- For a real multi-user product, swap `_SESSIONS` for a persistent/shared
  store (Redis, or pickling fitted models to disk) — not required for a
  demo or personal-use link.
