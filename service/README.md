# GPU job queue

Lets several people share one MONAI Label GPU server. Each person submits scans over HTTP, a worker
runs them one at a time, and finished results wait to be downloaded. If a scan fails for a passing
reason it is tried again, and if a worker dies another one picks up its job.

It is separate from the desktop client and optional.

```mermaid
flowchart LR
    A["ana: gpu-queue submit"] --> API["API<br/>api.py"]
    B["ben: gpu-queue submit"] --> API
    API --> DB[("Postgres<br/>users, jobs")]
    W1["worker 1"] -- "claim, renew, finish" --> DB
    W2["worker 2 (spare)"] --> DB
    W1 -- "one scan at a time" --> GPU["MONAI Label server"]
    W1 --> R[("Results folder")]
    API --> R
```

## Try it

Needs Docker. This starts Postgres, the API, a worker and a fake GPU server that takes 10 seconds
per scan, so no GPU or scan data is involved.

    cd service
    cp .env.example .env          # then put any password in it
    docker compose up -d --build --wait db api worker mock-gpu
    docker compose exec api gpu-queue issue-token ana

Then from any machine that can reach the API, with this package installed (`pip install ./service`):

    export GPU_QUEUE_TOKEN=...    # PowerShell: $env:GPU_QUEUE_TOKEN = "..."
    gpu-queue submit CASE_001 CASE_002
    gpu-queue list
    gpu-queue fetch 1             # saves it where the desktop client looks for results

To watch crash recovery, start a second worker and kill the busy one:

    docker compose up -d --scale worker=2 worker
    gpu-queue submit CASE_003
    docker compose logs worker    # shows which worker started the job
    docker kill gpu-queue-worker-1

The job is queued again once its lease runs out, at most a minute later, and the other worker
finishes it as attempt 2.

To use a real server, set `GPU_SERVER_URL` in `.env`.

## How it works

**One scan at a time.** A partial unique index allows a single `running` row per GPU, so two workers
cannot both start one, whatever the timing. The worker also waits for the server's `/info/` to answer
before it claims a job. MONAI Label runs a scan on its event loop and answers nothing until it ends,
which reveals a scan that is still running for a worker that has died.

**Crash recovery.** A running job has a 60 second lease that its worker renews every 10 seconds. When
a worker dies the lease runs out, and the next worker to look puts the job back in the queue. The
attempt number says who owns the job: a worker that was only paused finds that its number is old, and
its result is dropped.

**Retries.** Connection failures and HTTP 5xx go back in the queue after 10, then 20 seconds, up to 3
attempts. A wrong case or model, a damaged file and a scan past the 30 minute limit fail at once. An
outage of the GPU server uses up no attempts, because the worker checks the server first.

**Taking turns.** The user who was served longest ago goes next, so 50 scans from one person don't
hold up one scan from another.

**Cancelling.** A queued job is cancelled at once. The server cannot stop a scan, so a running job is
cancelled when its scan ends.

## API

| Request | Does |
| --- | --- |
| `POST /jobs` with `case_id` and `model` | Queues a scan |
| `GET /jobs?status=&limit=&before=` | Lists your jobs, newest first |
| `GET /jobs/{id}` | Shows one job |
| `POST /jobs/{id}/cancel` | Cancels it |
| `GET /jobs/{id}/result` | Downloads the prediction |
| `GET /health` | Checks the database, no token needed |

Send the token as `Authorization: Bearer ...`. The API describes itself at `/docs`.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU_QUEUE_DB` | none | Postgres connection string |
| `GPU_SERVER_URL` | `http://127.0.0.1:8000` | MONAI Label server |
| `GPU_QUEUE_RESULTS` | `results` | Folder shared by the workers and the API |
| `GPU_QUEUE_LEASE_SECONDS` | 60 | How long a silent worker keeps its job |
| `GPU_QUEUE_SCAN_SECONDS` | 1800 | Time limit for one scan |
| `GPU_QUEUE_URL`, `GPU_QUEUE_TOKEN` | `http://127.0.0.1:8090`, none | For `submit`, `list`, `cancel` and `fetch` |

## Limits

- Tested against the fake server only. It has not run on a real GPU yet.
- One GPU server per queue.
- The desktop client still talks to the GPU server directly, so its scans skip the queue.
- A scan can run twice after a crash. Only one result is kept.
- A worker that is paused between claiming a job and sending the scan, for longer than its lease, could
  still send it late. Closing that gap would need a check on the GPU server itself.
- Tokens travel in plain HTTP. Compose opens the API to this machine only; put HTTPS in front before
  opening it to a network.
- Case IDs are stored in the database, and the GPU server sees them in its request URLs. If yours
  identify patients, protect both the same way as the scans.

## Tests

    pip install -e ".[dev]"
    docker run -d -p 127.0.0.1:55433:5432 -e POSTGRES_PASSWORD=test postgres:18
    pytest

They use a real Postgres and real worker processes, and fail rather than skip when Postgres is missing.
