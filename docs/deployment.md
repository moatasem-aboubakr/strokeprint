# Deployment

Strokeprint runs as one process: the FastAPI app with the model loaded once. It keeps no state on
disk, so deploying it means providing a model bundle and putting the process somewhere reachable.

## The model bundle

A bundle is a directory with `model.pth` and `thresholds.json`. It is not in the repository:
the weights are derived from datasets licensed for research and non-commercial use, and the
thresholds hold only for the weights, the preprocessing and the device they were calibrated
with. The server refuses to start on a mismatch, which is what makes a bundle safe to swap.

| Bundle | Device | How it is made |
|---|---|---|
| `weights/` | Apple GPU (`mps`) | `uv run python -m strokeprint.calibrate --weights runs/<run>/best.pth` |
| `weights-cpu/` | CPU (Linux, Docker) | `uv run python -m strokeprint.calibrate --weights weights/model.pth --device cpu --out weights-cpu` |

Calibration uses the validation writers in `data/`, so it runs where the data is, and writes its
report to `results/calibration/calibration.json` (or `results/calibration/calibration_<bundle>.json`).

## Local: a Mac and a phone on the same Wi-Fi

```
uv sync --python 3.12
caffeinate -i uv run python -m strokeprint.server
```

The server prints the address to open on the phone. `caffeinate -i` stops the Mac from sleeping
while it serves. `--host 127.0.0.1` keeps it to this computer; `--port` changes the port.
Without Wi-Fi it says so and serves on `localhost`.

## Container (CPU)

```
docker compose up --build -d
docker compose ps        # "healthy" once the model is loaded
```

Compose builds the image, mounts `./weights-cpu` read-only at `/app/weights`, and serves on
`http://127.0.0.1:8000`. The container runs as an unprivileged user with a read-only root
filesystem, no Linux capabilities, `no-new-privileges`, and limits of 3 GB of memory and 4 CPUs.
The image holds only the package and its locked dependencies (CPU builds of torch): no data, no
weights, no tests.

## Public deployment

Put the container behind a reverse proxy, or a platform that provides one, for:

- **TLS.** Photos of signatures must not cross the internet unencrypted.
- **Limits.** Request bodies up to 33 MiB (the app refuses more than 32 MiB with its own message),
  a timeout for reading request headers (the app cuts stalled uploads after 60 seconds but not
  connections that never finish their headers), and a rate limit per client address.
- **One instance, or sticky sessions.** Sessions live in the memory of one process. Several
  instances need the proxy to keep each visitor on the instance that holds their session.

A minimal Caddy configuration, with automatic HTTPS for the domain:

```
{
	servers {
		timeouts {
			read_header 10s
			read_body 60s
			idle 2m
		}
	}
}

signatures.example.org {
	request_body {
		max_size 33MiB
	}
	reverse_proxy 127.0.0.1:8000
}
```

Before opening it to others: the model's training data allows research and non-commercial use
only, and signatures are personal data (see `docs/security.md`, Privacy).

## Operations

| Task | How |
|---|---|
| Health | `GET /healthz` answers `{"ok": true}` once the model is loaded; the image's `HEALTHCHECK` uses it. |
| Logs | One line per request on standard error: method, path, status, milliseconds. No addresses, photos or verdicts. |
| Stopping | SIGTERM or Ctrl+C waits at most 10 seconds for uploads in progress. Sessions end with the process. |
| Updating the model | Calibrate a new bundle into a new directory, point the mount at it, restart. Keep the previous directory to roll back the same way. |
| Backups | The only state is the bundle and the training runs (`weights/`, `weights-cpu/`, `runs/`); include them in the machine's backups. There is no user data to back up. |

## Checklist

- [ ] Bundle calibrated on the serving device; its `results/calibration/calibration_*.json` kept.
- [ ] `docker compose ps` shows healthy; `GET /healthz` answers.
- [ ] TLS at the proxy, HTTP redirected to HTTPS.
- [ ] Proxy body limit, header and body timeouts, and a rate limit in place.
- [ ] One instance, or sticky sessions.
- [ ] Logs collected; an alert on failed health checks; `restart: unless-stopped` kept.
- [ ] Use is non-commercial, and visitors are told what happens to their photos.
