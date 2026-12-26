CREATE TABLE IF NOT EXISTS users (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name       text NOT NULL UNIQUE,
    token_hash text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS jobs (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id          bigint NOT NULL REFERENCES users (id),
    case_id          text NOT NULL,
    model            text NOT NULL,
    status           text NOT NULL DEFAULT 'queued'
                     CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    cancel_requested boolean NOT NULL DEFAULT false,

    -- Goes up by one on every claim and never goes down, so it also says who owns the job:
    -- the worker on attempt 1 cannot write once attempt 2 has started.
    attempts         integer NOT NULL DEFAULT 0,
    max_attempts     integer NOT NULL DEFAULT 3 CHECK (max_attempts >= 1),
    run_after        timestamptz NOT NULL DEFAULT now(),

    -- These describe the latest attempt and stay after it ends.
    gpu              text,
    worker_id        text,
    lease_expires_at timestamptz,
    started_at       timestamptz,

    error            text,
    result_file      text,
    created_at       timestamptz NOT NULL DEFAULT now(),
    finished_at      timestamptz,

    CONSTRAINT attempts_in_range CHECK (attempts BETWEEN 0 AND max_attempts),
    CONSTRAINT queued_has_attempts_left CHECK (status <> 'queued' OR attempts < max_attempts),
    -- A unique index ignores NULLs, so a running job without a gpu would escape the one-per-GPU rule.
    CONSTRAINT running_has_owner CHECK (
        status <> 'running'
        OR (gpu IS NOT NULL AND worker_id IS NOT NULL AND lease_expires_at IS NOT NULL AND started_at IS NOT NULL)
    ),
    CONSTRAINT finished_has_time CHECK (
        (status IN ('succeeded', 'failed', 'cancelled')) = (finished_at IS NOT NULL)
    ),
    CONSTRAINT succeeded_has_result CHECK ((status = 'succeeded') = (result_file IS NOT NULL)),
    CONSTRAINT failed_has_error CHECK (status <> 'failed' OR error IS NOT NULL)
);

-- The rule that lets one GPU be shared: at most one running job per GPU.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_one_running_per_gpu ON jobs (gpu) WHERE status = 'running';

-- Finds when a user was last served, and lists a user's jobs.
CREATE INDEX IF NOT EXISTS jobs_user_started ON jobs (user_id, started_at);
