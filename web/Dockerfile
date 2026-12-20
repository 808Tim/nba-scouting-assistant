# Web frontend for docker compose (T7.4): build the static site, serve it with nginx.
# nginx proxies /api/* to the api service, like the Vite dev server does, so the default
# VITE_API_URL ('/api') works and no CORS setup is needed. The public deploy is Cloudflare Pages.

FROM node:24-alpine AS build
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:1.29-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /web/dist /usr/share/nginx/html
EXPOSE 80
