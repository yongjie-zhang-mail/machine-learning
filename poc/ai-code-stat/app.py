import gzip
import hashlib
import hmac
import json
import os
import re
from collections import Counter
from datetime import datetime, timedelta, timezone

import httpx
import psycopg
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request

DB_DSN = os.environ["DB_DSN"]
GITLAB_URL = os.environ["GITLAB_URL"].rstrip("/")
GITLAB_TOKEN = os.environ["GITLAB_TOKEN"]
HOOK_SECRET = os.environ["HOOK_SECRET"]
INGEST_TOKEN = os.getenv("INGEST_TOKEN", "")
MIN_LEN = int(os.getenv("MIN_LEN", "8"))
WINDOW_DAYS = int(os.getenv("WINDOW_DAYS", "30"))

WRITE_TOOLS = {"write_file", "edit", "replace"}
EXCLUDE = re.compile(
    r"(^|/)(vendor|node_modules|dist|build)/"
    r"|\.(lock|min\.js|map|svg|png|jpg|jpeg|gif|ico)$"
    r"|(^|/)(package-lock\.json|go\.sum)$"
)

app = FastAPI()


def fingerprints(text: str) -> list[str]:
    # Whitespace is stripped so pure reformatting still matches; short lines like "}" are ignored.
    out = []
    for line in text.splitlines():
        s = "".join(line.split())
        if len(s) >= MIN_LEN:
            out.append(hashlib.sha1(s.encode()).hexdigest())
    return out


def any_value(v: dict):
    if "kvlistValue" in v:
        return {kv["key"]: any_value(kv.get("value", {})) for kv in v["kvlistValue"].get("values", [])}
    if "arrayValue" in v:
        return [any_value(x) for x in v["arrayValue"].get("values", [])]
    return next(iter(v.values()), None)


def attrs(items) -> dict:
    return {kv["key"]: any_value(kv.get("value", {})) for kv in items or []}


def ai_hashes(args) -> list[str]:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return []
    if not isinstance(args, dict) or EXCLUDE.search(args.get("file_path", "")):
        return []
    if "content" in args:
        return fingerprints(args["content"])
    old = set(fingerprints(args.get("old_string", "")))
    return [h for h in fingerprints(args.get("new_string", "")) if h not in old]


@app.post("/v1/logs")
async def otlp_logs(request: Request, authorization: str = Header("")):
    if INGEST_TOKEN and not hmac.compare_digest(authorization, f"Bearer {INGEST_TOKEN}"):
        raise HTTPException(401)
    body = await request.body()
    if request.headers.get("content-encoding") == "gzip":
        body = gzip.decompress(body)

    rows = []
    for rl in json.loads(body).get("resourceLogs", []):
        email = str(attrs(rl.get("resource", {}).get("attributes")).get("user.email") or "").lower()
        if not email:
            continue
        for sl in rl.get("scopeLogs", []):
            for rec in sl.get("logRecords", []):
                a = attrs(rec.get("attributes"))
                ok = a.get("status") == "success" or a.get("success") in (True, "true")
                if (a.get("event.name") != "qwen-code.tool_call" or a.get("function_name") not in WRITE_TOOLS
                        or not ok or a.get("decision") == "reject"):
                    continue
                ns = int(rec.get("timeUnixNano") or rec.get("observedTimeUnixNano") or 0)
                ts = datetime.fromtimestamp(ns / 1e9, timezone.utc) if ns else datetime.now(timezone.utc)
                rows += [(email, h, ts) for h in ai_hashes(a.get("function_args"))]

    if rows:
        with psycopg.connect(DB_DSN) as conn:
            conn.cursor().executemany(
                "INSERT INTO ai_line_fp (user_email, line_hash, ts) VALUES (%s, %s, %s)", rows)
    return {}


@app.post("/v1/traces")
@app.post("/v1/metrics")
async def otlp_ignore():
    return {}


def gitlab_get_all(path: str) -> list:
    items, page = [], 1
    with httpx.Client(base_url=f"{GITLAB_URL}/api/v4", headers={"PRIVATE-TOKEN": GITLAB_TOKEN}, timeout=30) as c:
        while page:
            r = c.get(path, params={"per_page": 100, "page": page})
            r.raise_for_status()
            items += r.json()
            page = int(r.headers.get("x-next-page") or 0)
    return items


def process_mr(project_id: int, project: str, iid: int):
    commits = gitlab_get_all(f"/projects/{project_id}/merge_requests/{iid}/commits")
    emails = Counter(c["author_email"].lower() for c in commits)
    if not emails:
        return

    added = []
    # /diffs requires GitLab >= 15.7; use /changes on older versions.
    for d in gitlab_get_all(f"/projects/{project_id}/merge_requests/{iid}/diffs"):
        if d.get("deleted_file") or d.get("generated_file") or EXCLUDE.search(d["new_path"]):
            continue
        added += fingerprints("\n".join(l[1:] for l in d.get("diff", "").splitlines() if l.startswith("+")))

    merged_at = datetime.now(timezone.utc)
    with psycopg.connect(DB_DSN) as conn:
        hit = {r[0] for r in conn.execute(
            "SELECT DISTINCT line_hash FROM ai_line_fp "
            "WHERE user_email = ANY(%s) AND line_hash = ANY(%s) AND ts BETWEEN %s AND %s",
            (list(emails), list(set(added)), merged_at - timedelta(days=WINDOW_DAYS), merged_at))}
        conn.execute(
            "INSERT INTO mr_stats (project_id, mr_iid, project, author_email, merged_at, total_lines, ai_lines) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (project_id, mr_iid) DO UPDATE SET total_lines = EXCLUDED.total_lines, "
            "ai_lines = EXCLUDED.ai_lines, merged_at = EXCLUDED.merged_at",
            (project_id, iid, project, emails.most_common(1)[0][0], merged_at,
             len(added), sum(h in hit for h in added)))


@app.post("/gitlab/hook")
async def gitlab_hook(request: Request, bg: BackgroundTasks, x_gitlab_token: str = Header("")):
    if not hmac.compare_digest(x_gitlab_token, HOOK_SECRET):
        raise HTTPException(401)
    ev = await request.json()
    mr = ev.get("object_attributes", {})
    if ev.get("object_kind") == "merge_request" and mr.get("action") == "merge":
        bg.add_task(process_mr, ev["project"]["id"], ev["project"]["path_with_namespace"], mr["iid"])
    return {"ok": True}
