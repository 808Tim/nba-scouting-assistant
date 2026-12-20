# Deploy

Public demo = two free services:

| Part | Host | Source |
|---|---|---|
| API (FastAPI, models, `predictions.sqlite`) | Hugging Face Space (Docker, 16 GB RAM) | image `ghcr.io/808tim/nba-scouting-api:latest` |
| Web app (React build) | Cloudflare Pages | `web/` in this repo, built on every push to `main` |

Why not Render: the API container peaks at about 450 MB and Render's free tier allows 512 MB.
Trained models are not in git, so the API image is built locally with the models inside and pushed
to GitHub Container Registry; the Space only pulls it.

## 1. Build and push the API image (after every retrain)

```powershell
venv\Scripts\python -m src.pipeline                  # trains M1-M3, writes artifacts/predictions.sqlite
docker build --target release -t ghcr.io/808tim/nba-scouting-api:latest .
docker push ghcr.io/808tim/nba-scouting-api:latest
```

First time only:
- GitHub > Settings > Developer settings > Personal access tokens (classic) > a token with `write:packages`.
- `docker login ghcr.io -u 808Tim` and paste the token as the password.
- After the first push: GitHub > your profile > Packages > `nba-scouting-api` > Package settings >
  Change visibility > **Public** (the Space pulls it without credentials).

Check the image locally before pushing:

```powershell
docker run --rm -p 8001:8000 ghcr.io/808tim/nba-scouting-api:latest
# http://localhost:8001/health -> "predictions": {"players": ...}, every model "stub": false
```

## 2. Hugging Face Space (first time)

1. huggingface.co > New Space: SDK **Docker**, template Blank, hardware **CPU basic (free)**, public.
2. Put the two files from `deploy/hf-space/` (`Dockerfile`, `README.md`) into the Space repo
   (upload in the web UI, or clone the Space repo and push them).
3. Space > Settings > Variables and secrets:
   - secret `GEMINI_API_KEY` (without it `/ask` answers with the offline parser and template text);
   - variable `LLM_PROVIDER` = `gemini`;
   - variable `LLM_MODEL` = the chain from `.env.example`;
   - variable `CORS_ORIGINS` = the Cloudflare Pages URL, e.g. `https://nba-scouting.pages.dev`.
4. The API is then at `https://<hf-user>-<space-name>.hf.space` (`/docs`, `/health`).

After a new image push: Space > Settings > **Factory rebuild**.
A free Space sleeps after 48 h without visits; the first request then takes about a minute.

## 3. Cloudflare Pages (first time)

Cloudflare dashboard > Workers & Pages > Create > Pages > Connect to Git > `nba-scouting-assistant`:

| Setting | Value |
|---|---|
| Production branch | `main` |
| Root directory | `web` |
| Build command | `npm run build` |
| Build output directory | `dist` |
| Environment variables | `VITE_API_URL` = the Space URL (no trailing slash), `NODE_VERSION` = `24` |

Client-side routes (`/players`, `/player/123`) work without extra config: with no `404.html`,
Pages serves `index.html` for unknown paths. Then put the Pages URL into the Space's `CORS_ORIGINS`.

## Local run with Docker (the methodology document's setup)

```powershell
docker compose --profile train run --rm trainer   # once: trains the models into ./artifacts
docker compose up --build                          # http://localhost:8080 (site), :8000/docs (API)
```
