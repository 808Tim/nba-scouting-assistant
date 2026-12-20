# Deploy

Public demo = two free services:

| Part | Host | Source |
|---|---|---|
| API (FastAPI, models, `predictions.sqlite`) | Render, free web service (512 MB) | image `ghcr.io/808tim/nba-scouting-api:latest` |
| Web app (React build) | Cloudflare Pages | `web/` in this repo, built on every push to `main` |

Trained models are not in git, so the API image is built locally with the models inside and pushed
to GitHub Container Registry; Render only pulls it.

Memory: the container peaks at about 450 MB, Render's free instance has 512 MB. Enough for a demo with
a few users at a time. If the service restarts with "out of memory", the same image runs on
Google Cloud Run with 1-2 GB (free quota, needs a billing account).
(Hugging Face Docker Spaces were the first choice: they now need a paid plan.)

## 1. Build and push the API image (after every retrain)

```powershell
venv\Scripts\python -m src.pipeline                  # trains M1-M3, writes artifacts/predictions.sqlite
docker build --target release -t ghcr.io/808tim/nba-scouting-api:latest .
docker push ghcr.io/808tim/nba-scouting-api:latest
```

First time only:
- GitHub > Settings > Developer settings > Personal access tokens > **Tokens (classic)** > a token
  with `write:packages` (fine-grained tokens do not work with GHCR).
- `docker login ghcr.io -u 808Tim` and paste the token as the password.
- After the first push: GitHub > your profile > Packages > `nba-scouting-api` > Package settings >
  Change visibility > **Public** (Render pulls it without credentials).

Check the image locally before pushing:

```powershell
docker run --rm -p 8001:8000 ghcr.io/808tim/nba-scouting-api:latest
# http://localhost:8001/health -> "predictions": {"players": ...}, every model "stub": false
```

## 2. Render (first time)

render.com > New > **Web Service** > **Existing Image**:

| Setting | Value |
|---|---|
| Image URL | `ghcr.io/808tim/nba-scouting-api:latest` |
| Instance type | **Free** |
| Health check path (Advanced) | `/health` |
| Environment | `GEMINI_API_KEY` (secret; without it `/ask` uses the offline parser and template answers), `LLM_PROVIDER` = `gemini`, `LLM_MODEL` = the chain from `.env.example`, `CORS_ORIGINS` = the site URL (step 3) |

Render sets `$PORT` itself; the image listens on it. The API is then at `https://<service>.onrender.com`
(`/docs`, `/health`).

After a new image push: service > **Manual Deploy** > Deploy latest reference.
A free service sleeps after 15 minutes without requests; the first request then takes about a minute.

## 3. Cloudflare Pages (first time)

Cloudflare dashboard > Compute > Workers & Pages > Create > **Pages** tab (or "Looking to deploy
Pages? Get started") > Import an existing Git repository > `nba-scouting-assistant`.
Pick Pages, not a Worker: the Worker flow serves the raw `web/` folder without building it.

| Setting | Value |
|---|---|
| Production branch | `main` |
| Framework preset | `None` |
| Build command | `npm run build` |
| Build output directory | `dist` |
| Root directory (Advanced) | `web` |
| Environment variables | `VITE_API_URL` = the Render URL (no trailing slash), `NODE_VERSION` = `24` |

`VITE_API_URL` is read at build time: after changing it, retry the deployment.
Client-side routes (`/players`, `/player/123`) work without extra config: with no `404.html`,
Pages serves `index.html` for unknown paths. Site: `https://<project>.pages.dev`; put it into
Render's `CORS_ORIGINS`. Every push to `main` rebuilds the site.

## Local run with Docker (the methodology document's setup)

```powershell
docker compose --profile train run --rm trainer   # once: trains the models into ./artifacts
docker compose up --build                          # http://localhost:8080 (site), :8000/docs (API)
```
