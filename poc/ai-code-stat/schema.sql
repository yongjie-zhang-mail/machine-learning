CREATE TABLE IF NOT EXISTS ai_line_fp (
    user_email text        NOT NULL,
    line_hash  char(40)    NOT NULL,
    ts         timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ai_line_fp ON ai_line_fp (user_email, line_hash, ts);

CREATE TABLE IF NOT EXISTS mr_stats (
    project_id   bigint      NOT NULL,
    mr_iid       bigint      NOT NULL,
    project      text        NOT NULL,
    author_email text        NOT NULL,
    merged_at    timestamptz NOT NULL,
    total_lines  int         NOT NULL,
    ai_lines     int         NOT NULL,
    PRIMARY KEY (project_id, mr_iid)
);

CREATE TABLE IF NOT EXISTS user_dept (
    email text PRIMARY KEY,
    dept  text NOT NULL
);

-- Daily cron: DELETE FROM ai_line_fp WHERE ts < now() - interval '60 days';
