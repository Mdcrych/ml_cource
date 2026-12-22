FROM node:22.12.0-alpine3.21 AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY index.html vite.config.js ./
COPY src ./src
# APP = search | forecast | ocr: every image contains only its own application
ARG APP
ENV VITE_APP=$APP
RUN test -n "$APP" && npx vite build

FROM nginxinc/nginx-unprivileged:1.27.3-alpine
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
ENV API_UPSTREAM=api:8000
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=4 \
  CMD wget -qO- http://127.0.0.1:8080/health >/dev/null || exit 1
