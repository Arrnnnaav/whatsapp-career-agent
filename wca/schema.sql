CREATE EXTENSION IF NOT EXISTS vector;

-- Full message log: the source of truth every memory row points back to.
CREATE TABLE IF NOT EXISTS messages (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_user_idx ON messages (user_id, id);

-- Structured profile facts. A fact is never updated in place: a contradiction
-- supersedes the old row, so history ("used to want Bangalore") is kept.
CREATE TABLE IF NOT EXISTS profile_facts (
    id             BIGSERIAL PRIMARY KEY,
    user_id        TEXT NOT NULL,
    key            TEXT NOT NULL,
    value          TEXT NOT NULL,
    source_msg_id  BIGINT REFERENCES messages (id),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    superseded_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS facts_current_idx
    ON profile_facts (user_id, key) WHERE superseded_at IS NULL;

-- Episodic memories: free-text things worth recalling, searched by embedding.
CREATE TABLE IF NOT EXISTS memories (
    id             BIGSERIAL PRIMARY KEY,
    user_id        TEXT NOT NULL,
    text           TEXT NOT NULL,
    embedding      vector(768) NOT NULL,
    source_msg_id  BIGINT REFERENCES messages (id),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS memories_user_idx ON memories (user_id);

CREATE TABLE IF NOT EXISTS jobs (
    id              INT PRIMARY KEY,
    title           TEXT NOT NULL,
    company         TEXT NOT NULL,
    city            TEXT NOT NULL,
    work_mode       TEXT NOT NULL CHECK (work_mode IN ('onsite', 'hybrid', 'remote')),
    min_salary_lpa  REAL NOT NULL,
    max_salary_lpa  REAL NOT NULL,
    exp_min         INT NOT NULL,
    exp_max         INT NOT NULL,
    skills          TEXT[] NOT NULL,
    tags            TEXT[] NOT NULL DEFAULT '{}',
    description     TEXT NOT NULL,
    family          TEXT NOT NULL,  -- ground-truth role family, used only by evals
    embedding       vector(768)
);
CREATE INDEX IF NOT EXISTS jobs_city_idx ON jobs (city);
CREATE INDEX IF NOT EXISTS jobs_embedding_idx ON jobs USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS feedback (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT NOT NULL,
    job_id      INT NOT NULL REFERENCES jobs (id),
    signal      SMALLINT NOT NULL CHECK (signal IN (-1, 1)),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, job_id)
);

CREATE TABLE IF NOT EXISTS followups (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT NOT NULL,
    due_at      TIMESTAMPTZ NOT NULL,
    note        TEXT NOT NULL,
    done        BOOLEAN NOT NULL DEFAULT false
);
