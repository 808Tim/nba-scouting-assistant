# NBA Scouting Assistant: web app

React + TypeScript + Vite front end of the [NBA Scouting Assistant](../README.md).

Pages: landing, ask the assistant, player search, player page (archetype, similar players, potential,
fair salary, career forecast), compare, and the draft-pick simulator.

## Run locally

Start the API first (from the repository root): `uvicorn src.api.main:app --reload`. Then:

```bash
npm install
npm run dev        # http://localhost:5173
```

In development, requests to `/api/*` are proxied to the API on `http://127.0.0.1:8000`
(see `vite.config.ts`), so no CORS setup is needed.

## Build

```bash
npm run build      # type-check, then build into dist/
npm run preview    # serve the build locally
```

In production the site calls the API directly: set `VITE_API_URL` to the API URL (no trailing slash)
at build time. See [`../deploy/README.md`](../deploy/README.md).
