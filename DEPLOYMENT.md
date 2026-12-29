# Deployment Guide — ClassifAI ISCO-08 Search

This guide describes a production deployment of the ClassifAI Qdrant-backed
occupation search service on a Linux Cloud VPS that already runs Nginx as a
reverse proxy for `lmis.solutions`.

The example subdomain is **`classifai.lmis.solutions`**. Replace it with the
subdomain you prefer (for example `isco08.lmis.solutions`) throughout this guide
and the Nginx configuration.

## Architecture

```text
Internet / browser
        │ HTTPS (443)
        ▼
Existing Nginx reverse proxy on the Cloud VPS
  server_name: classifai.lmis.solutions
  TLS certificate (wildcard or per-subdomain)
        │ HTTP to 127.0.0.1:8000
        ▼
Docker container: classifai-isco08 (FastAPI + uvicorn)
  - built from this repository
  - non-root user, read-only root filesystem, dropped capabilities
  - serves GET / (search UI), /docs, GET /healthz, POST /<endpoint>/search
        │ HTTPS + API key
        ├─────────────────────────────► Qdrant Cloud collection (isco08_large)
        └─────────────────────────────► OpenRouter embeddings API
                                         (openai/text-embedding-3-large, 3072 dims)
```

The container does not persist data locally: the knowledgebase stays in Qdrant
and query embeddings are generated through OpenRouter. Only the `.env` file on
the VPS contains configuration/secrets.

## Repository files used

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage build: installs `classifai[qdrant,openrouter]` into `/opt/venv`; runs non-root with health check |
| `.dockerignore` | Keeps `.env`, git data, tests, demos, and caches out of the build context |
| `docker-compose.prod.yml` | Production Compose service, loopback-only port binding, resource/log limits, hardening |
| `src/classifai/servers/qdrant_app.py` | ASGI factory: `classifai.servers.qdrant_app:create_app` |
| `.env.template` | Environment variable reference |
| `src/classifai/servers/ui.py` | Built-in search UI served at `/` |

## 1. Prerequisites on the VPS

- A Linux Cloud VPS with Docker Engine and Docker Compose v2 (`docker compose version`).
- Existing Nginx reverse proxy with TLS (Certbot/Let's Encrypt or your existing wildcard certificate for `*.lmis.solutions`).
- DNS `A`/`AAAA` record for `classifai.lmis.solutions` pointing to the VPS.
- Firewall allowing only `22` (restricted), `80`, and `443`; do **not** expose port `8000` publicly.
- Read-only Qdrant Cloud API key and OpenRouter API key.
- Outbound HTTPS access from the VPS/container to Qdrant Cloud and OpenRouter.
- Python is not required on the host: everything runs inside the container.

## 2. Get the code

```bash
git clone --branch chore/init-and-operational-risks \
  https://github.com/wc-lei/classifai.git classifai
cd classifai
```

## 3. Configure environment variables

Copy the template and fill in the values. The `.env` file is git-ignored and
must not be committed.

```bash
cp .env.template .env
chmod 600 .env
nano .env
```

Minimum required production values:

```dotenv
QDRANT_URL=https://4de1bf78-0526-43c6-afe0-25c3818fef34.europe-west6-0.gcp.cloud.qdrant.io
QDRANT_API_KEY=<readonly-qdrant-key>
QDRANT_COLLECTION=isco08_large
QDRANT_VECTOR_NAME=combined_embedding
QDRANT_MAX_N_RESULTS=100
QDRANT_TIMEOUT=30

OPENROUTER_API_KEY=<openrouter-key>
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-large
OPENROUTER_EMBEDDING_DIMENSIONS=3072

QDRANT_ENDPOINT_NAME=isco08_large
SERVER_MAX_QUERY_LENGTH=1000
API_LOG_LEVEL=warning

# Compose/runtime tuning
CLASSIFAI_IMAGE=classifai-isco08:latest
CLASSIFAI_HOST_PORT=8000
UVICORN_WORKERS=2
FORWARDED_ALLOW_IPS=*
CLASSIFAI_MEM_LIMIT=1g
CLASSIFAI_CPUS=1.0
QUIET_MODE=true
```

Notes:

- `QDRANT_URL` and `QDRANT_API_KEY` are read by `QdrantVectorStore.from_env()`.
- `OPENROUTER_EMBEDDING_MODEL` must match the stored vector space:
  `openai/text-embedding-3-large`, 3072 dimensions.
- `API_HOST` is overridden to `0.0.0.0` by Compose inside the container; the host
  port is published only on `127.0.0.1`.
- If you want EU/Azure in-region routing via OpenRouter, set
  `OPENROUTER_BASE_URL=https://eu.openrouter.ai/api/v1`.
- Keep Qdrant key read-only and store both API keys in a secret manager if available.

### Optional: prompt-free `.env` safety check

```bash
grep -E '^(QDRANT_URL|QDRANT_API_KEY|OPENROUTER_API_KEY|OPENROUTER_EMBEDDING_MODEL)=' .env
```

Ensure no `<...>` placeholders remain.

## 4. Build and start the container

```bash
docker compose -f docker-compose.prod.yml build
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml ps
```

Check container logs and health:

```bash
docker compose -f docker-compose.prod.yml logs -f classifai
curl -fsS http://127.0.0.1:${CLASSIFAI_HOST_PORT:-8000}/healthz
# expected: {"status":"ok"}
```

If startup fails due to Qdrant/OpenRouter configuration, the container will log a
clear `ConfigurationError`/`ExternalServiceError` and exit; inspect logs.

## 5. Configure Nginx reverse proxy

The container listens on host loopback only (`127.0.0.1:8000` by default).
Add a server block to your existing Nginx configuration.

### HTTP → HTTPS redirect

```nginx
server {
    listen 80;
    listen [::]:80;
    server_name classifai.lmis.solutions;

    return 301 https://$host$request_uri;
}
```

### HTTPS reverse proxy

```nginx
server {
    listen 443 ssl http2;
    listen [::]:443 ssl http2;
    server_name classifai.lmis.solutions;

    # Use your existing certificate paths. For a per-subdomain Let's Encrypt
    # certificate created with certbot, these are typically:
    ssl_certificate     /etc/letsencrypt/live/classifai.lmis.solutions/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/classifai.lmis.solutions/privkey.pem;
    # If you use an existing wildcard certificate for *.lmis.solutions,
    # point these two directives at that certificate instead.

    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_prefer_server_ciphers off;

    # The API accepts small JSON query payloads; keep the limit tight.
    client_max_body_size 1m;

    # Optional rate limiting (define in http {} block if not already present):
    # limit_req_zone $binary_remote_addr zone=classifai_limit:10m rate=5r/s;
    # limit_req zone=classifai_limit burst=10 nodelay;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;

        proxy_set_header Host              $host;
        proxy_set_header X-Real-IP         $remote_addr;
        proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        proxy_connect_timeout 5s;
        proxy_send_timeout    60s;
        proxy_read_timeout    60s;
    }
}
```

Adjust `proxy_pass` if you changed `CLASSIFAI_HOST_PORT` in `.env`, for example:

```nginx
proxy_pass http://127.0.0.1:8080;
```

If your Nginx runs inside another Docker Compose stack rather than directly on
the host, attach the ClassifAI container to the shared external Docker network
instead of publishing a host port.

Validate and reload Nginx:

```bash
sudo nginx -t
sudo systemctl reload nginx
```

### TLS certificate

If you do not already have a wildcard certificate covering
`classifai.lmis.solutions`, issue one with Certbot (or your existing certificate
process):

```bash
sudo certbot --nginx -d classifai.lmis.solutions
sudo nginx -t && sudo systemctl reload nginx
```

## 6. Verify the deployment

### Health check

```bash
curl -fsS https://classifai.lmis.solutions/healthz
# {"status":"ok"}
```

### UI

Open:

```text
https://classifai.lmis.solutions/
```

The page shows **ISCO-08 Occupation Search**, credit links, a query box capped
at `SERVER_MAX_QUERY_LENGTH` characters, and a search button.

### API

```bash
curl -fsS -X POST "https://classifai.lmis.solutions/isco08_large/search?n_results=5" \
  -H "Content-Type: application/json" \
  -d '{"entries":[{"id":"1","query":"woodworking machine operator"}]}'
```

Verify the top result returns `doc_label` = `"7523"` (woodworking machine tool
setters and operators). If not, stop and check the embedding model/provider
match before proceeding.

### Container hardening checks

```bash
docker inspect --format '{{.State.Health.Status}}' classifai-isco08
# healthy

docker inspect --format '{{.HostConfig.ReadonlyRootfs}}' classifai-isco08
# true

docker compose -f docker-compose.prod.yml ps
```

## 7. Operations

### View logs

```bash
docker compose -f docker-compose.prod.yml logs -f --tail=200 classifai
```

Logs are rotated by Docker (`10 MB`, 3 files). API keys should never appear in
logs.

### Update to a new revision

```bash
git pull
docker compose -f docker-compose.prod.yml build
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml ps
curl -fsS http://127.0.0.1:${CLASSIFAI_HOST_PORT:-8000}/healthz
```

### Rollback

Tag the previous image before rebuilding if you need quick rollback:

```bash
docker tag classifai-isco08:latest classifai-isco08:previous
# after a bad deploy:
docker tag classifai-isco08:previous classifai-isco08:latest
docker compose -f docker-compose.prod.yml up -d --no-build
```

### Restart / stop

```bash
docker compose -f docker-compose.prod.yml restart classifai
docker compose -f docker-compose.prod.yml down
```

### Scale workers / resources

- Set `UVICORN_WORKERS` in `.env` (each worker creates its own Qdrant/OpenRouter
  client; keep it appropriate for VPS CPU/memory).
- Adjust `CLASSIFAI_MEM_LIMIT` and `CLASSIFAI_CPUS` in `.env`.
- OpenRouter and Qdrant Cloud enforce their own rate limits; tune Nginx rate
  limiting accordingly.
- Because the image is read-only and has no local volumes, no application-data
  backups are needed on the VPS; back up `.env` in your secret manager and keep
  Qdrant collection backups/versioning on the Qdrant side.

## 8. Security hardening

- Publish the container port on `127.0.0.1` only (default in Compose). Never
  publish `8000` to `0.0.0.0` on the VPS firewall.
- Keep the built-in server behind Nginx/TLS. The application itself has no
  authentication; restrict access with your existing SSO/Basic Auth/IP allowlist
  in Nginx if the UI should not be public. `/docs` and `/openapi.json` should be
  protected or blocked if not needed publicly.
- Enforce `client_max_body_size`, Nginx rate limiting, and
  `SERVER_MAX_QUERY_LENGTH`; server-side Pydantic validation caps entries
  (1000), `n_results` (1000), and query length (1000 by default).
- Keep `.env` permissions `600`, exclude it from backups/logs, and rotate
  Qdrant/OpenRouter keys periodically. Use a read-only Qdrant key.
- The container runs as non-root UID/GID `10001`, with a read-only root
  filesystem, dropped Linux capabilities, `no-new-privileges`, and a small
  `/tmp` tmpfs.
- Rebuild regularly (`docker compose build --pull`) to pick up base image and
  Python dependency security updates.

## 9. Troubleshooting

| Symptom | Check |
|---|---|
| `ConfigurationError: OpenRouter embedding model name is required` | `.env` missing or `OPENROUTER_EMBEDDING_MODEL` not set in the container env; check `docker inspect <container> --format '{{range .Config.Env}}{{println .}}{{end}}' | cut -d= -f1 \| sort`, verify `.env` is next to the Compose file, then recreate with `docker compose -f docker-compose.prod.yml up -d --force-recreate`; if using `docker run`, add `--env-file .env` |
|`.env` changes not picked up after restart | Container environment is fixed at creation; use `up -d --force-recreate` / recreate the container |
| `Qdrant connection failed` / startup failure | `QDRANT_URL`, `QDRANT_API_KEY`, outbound HTTPS, collection name |
| Dimension mismatch error | `OPENROUTER_EMBEDDING_DIMENSIONS` and model must produce 3072 dims matching `combined_embedding` |
| Top result is not `7523` for woodworking query | Query embedding model/provider differs from original Azure OpenAI `text-embedding-3-large` space; verify model ID and optionally pin OpenRouter provider routing/EU endpoint |
| Nginx 502 Bad Gateway | Container health, `CLASSIFAI_HOST_PORT` vs Nginx `proxy_pass`, container logs |
| UI loads but search returns 422 | Query exceeds `SERVER_MAX_QUERY_LENGTH` or malformed payload |
| Search returns 500/503 | Qdrant/OpenRouter outage, invalid key, rate limit; inspect container logs |
| `nginx -t` fails | Certificate paths or duplicate `server_name`; check existing Nginx virtual hosts |

## 10. Related documentation

- [README.md](./README.md) — package usage and local Python run instructions
- [OPERATIONAL_RISKS.md](./OPERATIONAL_RISKS.md) — operational risk register
- [CLAUDE.md](./CLAUDE.md) — contributor/architecture notes
