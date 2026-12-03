"""E2E regression index: the results of Comfy-Org/regression-test-suite (real
end-to-end Playwright regression tests by product area), mirrored under e2e/
on this repo's public results branch for ci.comfy.org.

Files (compact JSON, the suite's schema 1, the same names as on the suite's
own results branch):
  e2e/index.json            {schema, updated_at, runs}: the newest 500 runs,
                            each a run summary without its tests, newest first
  e2e/coverage.json         the latest coverage.json from the suite's main
  e2e/runs/<run_id>.json    one run's full summary.json

Source: <prefix>/{index.json, coverage.json, runs/<run_id>.json} on the
suite's `results` branch (prefix `results`), read through the contents API
at the branch head that the tick saw first, so one tick reads one snapshot.

The suite repo is internal and this branch is public, so every document is
validated again against the allowlist before it is written: keys outside the
schema are dropped at every level, a value of the wrong type or form rejects
its document (an index entry is rejected alone), anything shaped like an
email in a title is masked, and a run_url must be the run's own page in the
suite's Actions (null only for a local run). Identifiers, shas, tags and
paths must match their patterns,
so they cannot carry a URL or an email either. Log lines name keys and
paths, never a value from the suite: the logs of this repo are public.

Then unreleased features are hidden (hide_unreleased): a pending-ship case in
the coverage, and every test in a run file that covers one, loses its title
and its use case, and such a test's file becomes areas/<area>/unreleased.spec.ts.
The pending-ship ids come from the coverage mirrored in the same tick. A tick
without a valid coverage mirrors no new or changed run file: they wait.

A tick reads the branch head, the index and the coverage, then the run files
the mirror lacks or whose index entry changed (a re-run), newest first, at
most MAX_RUNS of them unless --backfill. The mirrored index lists only runs
whose file is mirrored. As in the frontend index the writer is a derived
writer that only writes a file whose content changed, so a tick with nothing
new pushes nothing.

No-ops that succeed: no E2E_SUITE_GH_TOKEN (a warning), no results branch on
the suite yet, a read that fails (a warning; what was read is published and
the rest waits for the next tick). A token that cannot read the suite repo
fails the run.

Usage:
  python e2e_index.py [--backfill] [--max-runs N] [--skip-publish] [--source-dir DIR]
Env: E2E_SUITE_GH_TOKEN (read-only Contents on the suite repo; never the
Actions token, which cannot read an internal repo). E2E_PUBLISH (`false` =
--skip-publish) and E2E_BACKFILL (`true` = --backfill) mirror the workflow's
dispatch inputs. --source-dir reads a local copy of the suite's results
branch instead of the API, with no token.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import requests

import storage

SUITE_REPO = "Comfy-Org/regression-test-suite"
SUITE_BRANCH = "results"
SUITE_PREFIX = "results"
TOKEN_ENV = "E2E_SUITE_GH_TOKEN"
GITHUB_API = "https://api.github.com"
SCHEMA = 1
INDEX_CAP = 500
MAX_RUNS = 50
TIMEOUT_S = 30
MAX_BYTES = 20 * 1024 * 1024

E2E_DIR = "e2e"
INDEX_PATH = f"{E2E_DIR}/index.json"
COVERAGE_PATH = f"{E2E_DIR}/coverage.json"

OK, MISSING, FAILED, REJECTED, NO_BRANCH = "ok", "missing", "failed", "rejected", "no-branch"


def run_path(run_id: str) -> str:
    return f"{E2E_DIR}/runs/{run_id}.json"


def suite_path(prefix: str, name: str) -> str:
    """<prefix>/<name> on the suite's branch; an empty prefix is the branch root."""
    return f"{prefix.strip('/')}/{name}" if prefix.strip("/") else name


# -- allowlist: forms ---------------------------------------------------------
# [0-9] rather than \d: \d also matches the digits of other scripts.
RUN_ID_RE = re.compile(r"[1-9][0-9]{0,19}")
RUN_URL_RE = re.compile(
    rf"https://github\.com/{re.escape(SUITE_REPO)}/actions/runs/([1-9][0-9]{{0,19}})"
    r"(?:/attempts/[1-9][0-9]{0,3})?")
SLUG_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")          # areas, user types, use cases, envs
CASE_ID_RE = re.compile(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-[0-9]{1,6}")
TAG_RE = re.compile(r"@[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
PREFIX_RE = re.compile(r"[A-Z][A-Z0-9]{0,15}")
OWNER_RE = re.compile(r"@[A-Za-z0-9][A-Za-z0-9-]{0,38}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,99})?")
SHA_RE = re.compile(r"[0-9a-f]{7,64}")
REF_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z._-]{0,63}")    # deployed_sha
VERSION_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z._+-]{0,63}")
SPEC_FILE_RE = re.compile(r"areas(?:/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,99}){2,5}\.spec\.ts")
ISO_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?"
                    r"(?:Z|[+-][0-9]{2}:[0-9]{2})")
# Free text (titles). Zero-width and bidi characters are removed first, so
# they cannot split an email past the mask; other control characters become
# spaces. An email is anything@domain.tld, also with %40 or a fullwidth @.
INVISIBLE_RE = re.compile("[​-‏‪-‮⁠-⁩﻿]")
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
EMAIL_RE = re.compile(r"[\w.+%-]+(?:@|%40|＠)[\w-]+(?:\.[\w-]+)+")
EMAIL_MASK = "[email]"
PLAIN_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,40}")


# -- allowlist: checks --------------------------------------------------------
class Rejected(ValueError):
    """A value outside the allowlist. The message says where it is in the
    document and why, never what it is."""


class Audit:
    """What validation changed in one document: the dropped keys (named only
    when the name is a plain identifier) and the emails masked."""

    def __init__(self):
        self.dropped: list[str] = []
        self.masked = 0


def _at(where: str, key) -> str:
    if isinstance(key, int):
        return f"{where}[{key}]"
    return f"{where}.{key}" if where else key


def _here(where: str) -> str:
    return where or "<document>"


def text(max_len: int = 300):
    """Free text, a title: masked and cut to max_len, never rejected for
    its content."""
    def check(v, where, audit):
        if not isinstance(v, str):
            raise Rejected(f"{_here(where)}: expected a string")
        v = CONTROL_RE.sub(" ", INVISIBLE_RE.sub("", v))
        v, n = EMAIL_RE.subn(EMAIL_MASK, v)
        audit.masked += n
        return v[:max_len]
    return check


def token(pattern: re.Pattern):
    """An identifier, sha, path or URL: a string that matches `pattern` whole."""
    def check(v, where, audit):
        if not isinstance(v, str):
            raise Rejected(f"{_here(where)}: expected a string")
        if not pattern.fullmatch(v):
            raise Rejected(f"{_here(where)}: not in the allowed form")
        return v
    return check


def integer(lo: int = 0, hi: int = 10 ** 12):
    def check(v, where, audit):
        if isinstance(v, bool) or not isinstance(v, int):
            raise Rejected(f"{_here(where)}: expected an integer")
        if not lo <= v <= hi:
            raise Rejected(f"{_here(where)}: out of range")
        return v
    return check


def number(lo: float = 0, hi: float = 1e15):
    def check(v, where, audit):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise Rejected(f"{_here(where)}: expected a number")
        if not lo <= v <= hi:
            raise Rejected(f"{_here(where)}: out of range")
        return v
    return check


def boolean():
    def check(v, where, audit):
        if not isinstance(v, bool):
            raise Rejected(f"{_here(where)}: expected true or false")
        return v
    return check


def one_of(*values: str):
    def check(v, where, audit):
        if not isinstance(v, str) or v not in values:
            raise Rejected(f"{_here(where)}: not one of {'|'.join(values)}")
        return v
    return check


def nullable(spec):
    """null, or a value `spec` accepts. A missing nullable key reads as null."""
    def check(v, where, audit):
        return None if v is None else spec(v, where, audit)
    check.nullable = True
    return check


def list_of(spec, max_items: int):
    def check(v, where, audit):
        if not isinstance(v, list):
            raise Rejected(f"{_here(where)}: expected a list")
        if len(v) > max_items:
            raise Rejected(f"{_here(where)}: more than {max_items} items")
        return [spec(x, _at(where, i), audit) for i, x in enumerate(v)]
    return check


def anything(v, where, audit):
    """Taken as it is: the caller validates it (the index's entries)."""
    return v


def record(**fields):
    """An object with these keys, in this order. Other keys are dropped; a
    missing nullable key is null, any other missing key rejects."""
    def check(v, where, audit):
        if not isinstance(v, dict):
            raise Rejected(f"{_here(where)}: expected an object")
        out = {}
        for key, spec in fields.items():
            if key in v:
                out[key] = spec(v[key], _at(where, key), audit)
            elif getattr(spec, "nullable", False):
                out[key] = None
            else:
                raise Rejected(f"{_at(where, key)}: missing")
        for key in v:
            if key not in fields:
                plain = isinstance(key, str) and PLAIN_KEY_RE.fullmatch(key)
                audit.dropped.append(_at(where, key if plain else "<key>"))
        return out
    return check


def keyed(key_pattern: re.Pattern, spec, max_items: int):
    """An object keyed by identifiers (the areas)."""
    def check(v, where, audit):
        if not isinstance(v, dict):
            raise Rejected(f"{_here(where)}: expected an object")
        if len(v) > max_items:
            raise Rejected(f"{_here(where)}: more than {max_items} keys")
        out = {}
        for key, item in v.items():
            if not key_pattern.fullmatch(key):
                raise Rejected(f"{_at(where, '<key>')}: key not in the allowed form")
            out[key] = spec(item, _at(where, key), audit)
        return out
    return check


def run_record(**fields):
    """A run summary or index entry: a run_url names the run's own id (null
    is a local run's, which has no Actions page)."""
    base = record(**fields)

    def check(v, where, audit):
        doc = base(v, where, audit)
        url = doc["run_url"]
        if url is not None and RUN_URL_RE.fullmatch(url).group(1) != doc["run_id"]:
            raise Rejected(f"{_at(where, 'run_url')}: not the URL of run_id")
        return doc
    return check


# -- allowlist: the suite's schema 1 -----------------------------------------
COUNTS = ("total", "passed", "failed", "flaky", "skipped", "blocked")
COVERAGE_COUNTS = ("required", "automated", "coverage_pct", "pending_ship", "optional",
                   "optional_automated")
PCT = nullable(number(0, 100))


def _coverage_counts() -> dict:
    return {k: PCT if k == "coverage_pct" else integer() for k in COVERAGE_COUNTS}


RUN_FIELDS = dict(
    schema=integer(SCHEMA, SCHEMA),
    run_id=token(RUN_ID_RE),
    run_attempt=integer(1, 1000),
    run_url=nullable(token(RUN_URL_RE)),    # null for a local run only
    trigger=one_of("schedule", "dispatch", "release", "pr", "local"),
    selection=one_of("full", "smoke", "custom"),
    release=nullable(record(product=token(SLUG_RE), version=token(VERSION_RE))),
    target_env=token(SLUG_RE),
    suite_sha=token(SHA_RE),
    deployed_sha=nullable(token(REF_RE)),
    started_at=token(ISO_RE),
    finished_at=token(ISO_RE),
    status=one_of("passed", "failed", "blocked"),
    totals=record(**{k: integer() for k in COUNTS}),
    areas=keyed(SLUG_RE, record(**{k: integer() for k in COUNTS}, duration_ms=number(),
                                required=integer(), automated=integer(), coverage_pct=PCT), 100),
)
# user_type and use_case are null for a spec outside a user-type folder.
TEST = record(
    area=token(SLUG_RE), user_type=nullable(token(SLUG_RE)), use_case=nullable(token(SLUG_RE)),
    file=token(SPEC_FILE_RE), title=text(),
    case_ids=list_of(token(CASE_ID_RE), 50), tags=list_of(token(TAG_RE), 50),
    status=one_of("passed", "failed", "flaky", "skipped", "blocked"),
    duration_ms=number(), retries=integer(0, 100),
    failure_category=nullable(one_of("assertion", "timeout", "infra", "env-missing",
                                     "deploy-changed")),
)
SUMMARY = run_record(**RUN_FIELDS, tests=list_of(TEST, 20000))
INDEX_ENTRY = run_record(**RUN_FIELDS)
INDEX = record(schema=integer(SCHEMA, SCHEMA), updated_at=token(ISO_RE),
               runs=list_of(anything, 10 * INDEX_CAP))
CASE = record(
    id=token(CASE_ID_RE), title=text(), user_type=token(SLUG_RE), use_case=token(SLUG_RE),
    priority=one_of("required", "optional"), status=one_of("active", "pending-ship", "retired"),
    automated=boolean(), test_count=integer(),
)
COVERAGE = record(
    schema=integer(SCHEMA, SCHEMA), generated_at=token(ISO_RE),
    suite_sha=nullable(token(SHA_RE)),
    totals=record(**_coverage_counts()),
    areas=keyed(SLUG_RE, record(title=text(80), prefix=token(PREFIX_RE),
                                owners=list_of(token(OWNER_RE), 20), **_coverage_counts(),
                                cases=list_of(CASE, 5000)), 100),
)


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def parse(body: bytes, name: str):
    """The decoded document, or None (with a warning) for a body that is too
    large or not JSON. NaN and Infinity are not JSON."""
    if len(body) > MAX_BYTES:
        print(f"::warning::e2e-index: {name} rejected: larger than {MAX_BYTES} bytes")
        return None
    try:
        return json.loads(body.decode("utf-8"), parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError):
        print(f"::warning::e2e-index: {name} rejected: not JSON")
        return None


def check(spec, doc):
    """(document as the allowlist keeps it or None, Audit, why it was rejected)."""
    audit = Audit()
    try:
        return spec(doc, "", audit), audit, None
    except Rejected as e:
        return None, audit, str(e)


def _first(items: list[str], n: int = 5, sep: str = ", ") -> str:
    return sep.join(items[:n]) + (sep + "..." if len(items) > n else "")


def _report(name: str, dropped: list[str], masked: int):
    if dropped:
        print(f"::warning::e2e-index: {name}: dropped {len(dropped)} keys outside the schema "
              f"({_first(dropped)})")
    if masked:
        print(f"::warning::e2e-index: {name}: masked {masked} email-shaped strings")


def validate(spec, doc, name: str) -> dict | None:
    """The document as the allowlist keeps it, or None (with a warning) when
    it is rejected. Dropped keys and masked emails are warnings too."""
    out, audit, why = check(spec, doc)
    if why:
        print(f"::warning::e2e-index: {name} rejected: {why}")
        return None
    _report(name, audit.dropped, audit.masked)
    return out


# -- sources ------------------------------------------------------------------
class SourceError(RuntimeError):
    """The token cannot read the suite repo: a setup problem, not a tick's."""


class ApiSource:
    """The suite's results branch through the GitHub contents API. open()
    reads the branch head; every read after it is pinned to that commit."""

    def __init__(self, token: str, repo: str = SUITE_REPO, branch: str = SUITE_BRANCH,
                 prefix: str = SUITE_PREFIX):
        self.token = token
        self.repo = repo
        self.branch = branch
        self.prefix = prefix
        self.sha: str | None = None
        self.calls = 0
        self.stopped: str | None = None
        self.label = f"{repo}@{branch}"

    def _get(self, url: str, params: dict | None = None, raw: bool = False):
        """(status, body): status None for a network error, body only for a
        200 (bytes when raw). A 5xx is tried once more."""
        headers = {"Accept": "application/vnd.github.raw+json" if raw else
                   "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28",
                   "Authorization": f"Bearer {self.token}"}
        for attempt in (1, 2):
            self.calls += 1
            try:
                r = requests.get(url, params=params, headers=headers, timeout=TIMEOUT_S)
            except requests.RequestException as e:
                print(f"::warning::e2e-index: request failed: {type(e).__name__}")
                return None, None
            if r.status_code >= 500 and attempt == 1:
                time.sleep(1)
                continue
            if r.status_code == 429 or (r.status_code == 403 and
                                        r.headers.get("X-RateLimit-Remaining") == "0"):
                self.stopped = f"GitHub API {r.status_code}, rate limited"
                return r.status_code, None
            if r.status_code != 200:
                return r.status_code, None
            if raw:
                return 200, r.content
            try:
                return 200, r.json()
            except ValueError:
                return None, None
        return None, None

    def open(self) -> str:
        """OK, NO_BRANCH, or FAILED for a read that may work next tick.
        Raises SourceError when the token cannot read the repo."""
        status, body = self._get(f"{GITHUB_API}/repos/{self.repo}/branches/{self.branch}")
        if status == 200:
            sha = ((body or {}).get("commit") or {}).get("sha") if isinstance(body, dict) else None
            if isinstance(sha, str) and SHA_RE.fullmatch(sha):
                self.sha = sha
                return OK
            print("::warning::e2e-index: the branch answer has no commit sha")
            return FAILED
        if status == 404:
            # A 404 is also what a token that cannot see the repo gets.
            status, _ = self._get(f"{GITHUB_API}/repos/{self.repo}")
            if status == 200:
                return NO_BRANCH
        if status in (401, 403, 404) and not self.stopped:
            raise SourceError(f"{TOKEN_ENV} cannot read {self.repo} (HTTP {status})")
        why = self.stopped or (f"HTTP {status}" if status else "network error")
        print(f"::warning::e2e-index: could not read {self.label} ({why})")
        return FAILED

    def read(self, name: str):
        """(OK, bytes), (MISSING, None) or (FAILED, None) for <prefix>/<name>."""
        if self.stopped:
            return FAILED, None
        path = suite_path(self.prefix, name)
        status, body = self._get(f"{GITHUB_API}/repos/{self.repo}/contents/{path}",
                                 params={"ref": self.sha}, raw=True)
        if status == 200:
            return OK, body
        if status == 404:
            return MISSING, None
        print(f"::warning::e2e-index: could not read {path} "
              f"({f'HTTP {status}' if status else 'network error'})")
        return FAILED, None


class DirSource:
    """A local copy of the suite's results branch (a checkout, or fixture
    files): for dry runs and tests, with no token."""

    def __init__(self, root, prefix: str = SUITE_PREFIX):
        self.root = Path(root)
        self.prefix = prefix
        self.sha = None
        self.calls = 0
        self.stopped = None
        self.label = str(self.root)

    def open(self) -> str:
        return OK if self.root.is_dir() else NO_BRANCH

    def read(self, name: str):
        p = self.root / suite_path(self.prefix, name)
        return (OK, p.read_bytes()) if p.is_file() else (MISSING, None)


def read_doc(source, name: str, spec):
    """(state, document): the document as the allowlist keeps it when the
    state is OK; REJECTED when it was read and refused."""
    state, body = source.read(name)
    if state != OK:
        return state, None
    raw = parse(body, name)
    doc = validate(spec, raw, name) if raw is not None else None
    return (OK, doc) if doc is not None else (REJECTED, None)


# -- fetch --------------------------------------------------------------------
class Snapshot:
    """What the fetch phase hands to the writer, and its counts for the log."""

    def __init__(self):
        self.index: dict | None = None       # None keeps the stored index
        self.coverage: dict | None = None    # None keeps the stored coverage
        self.runs: dict[str, dict] = {}      # run id -> summary to write
        self.listed = 0
        self.read = 0
        self.entries_rejected = 0
        self.runs_rejected = 0
        self.runs_failed = 0
        self.waiting = 0
        self.coverage_state = MISSING


def _read_stored(store, path: str) -> dict | None:
    """A mirrored file as committed, read without materialising its
    directory (e2e/runs/ only grows)."""
    try:
        doc = store.read_blob_json(path)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def stored_entries(store) -> dict[str, dict]:
    """The mirrored index's entries by run id. The mirrored index lists only
    runs whose file is mirrored, so these are the runs the mirror has."""
    runs = (_read_stored(store, INDEX_PATH) or {}).get("runs")
    return {e["run_id"]: e for e in runs or []
            if isinstance(e, dict) and isinstance(e.get("run_id"), str)}


def index_entries(index: dict, snap: Snapshot) -> list[dict]:
    """The index's valid entries in its order (newest first), one per run id,
    at most INDEX_CAP. A rejected entry is dropped alone. The index is
    checked every tick, so its warnings are one line each, not one per entry."""
    out, seen, rejected, dropped, masked = [], set(), [], [], 0
    for i, raw in enumerate(index["runs"]):
        entry, audit, why = check(INDEX_ENTRY, raw)
        if why:
            rejected.append(f"runs[{i}]: {why}")
            continue
        dropped += [f"runs[{i}].{d}" for d in audit.dropped]
        masked += audit.masked
        if entry["run_id"] in seen:
            continue
        seen.add(entry["run_id"])
        out.append(entry)
        if len(out) == INDEX_CAP:
            break
    snap.entries_rejected = len(rejected)
    if rejected:
        print(f"::warning::e2e-index: index.json: {len(rejected)} entries rejected "
              f"({_first(rejected, 3, '; ')})")
    _report("index.json", dropped, masked)
    return out


def collect(source, store, limit: int | None) -> Snapshot:
    """Read the coverage, the index and the run files the mirror needs: the
    runs it lacks or whose index entry changed, newest first, at most
    `limit` (None: all), and none when the coverage could not be read or was
    rejected. A run whose file cannot be read or is rejected
    keeps what the mirror had (a new run stays out of the index) and is
    tried again next tick."""
    snap = Snapshot()
    snap.coverage_state, snap.coverage = read_doc(source, "coverage.json", COVERAGE)
    state, index = read_doc(source, "index.json", INDEX)
    if index is None:
        if state == MISSING:
            print(f"e2e-index: {suite_path(source.prefix, 'index.json')} is not on "
                  f"{source.label} yet; no runs to mirror")
        return snap
    entries = index_entries(index, snap)
    snap.listed = len(entries)
    known = stored_entries(store)
    todo = [e for e in entries if known.get(e["run_id"]) != e]
    if snap.coverage is None:
        # Fail closed: without this tick's coverage there are no pending-ship
        # ids, and a run file must not go out unhidden. The runs wait.
        limit = 0
        if todo:
            print(f"::warning::e2e-index: no valid coverage.json this tick, so no run file is "
                  f"mirrored; {len(todo)} wait for later ticks")
    picked = todo if limit is None else todo[:max(limit, 0)]
    snap.read = len(picked)
    snap.waiting = len(todo) - len(picked)
    for entry in picked:
        rid = entry["run_id"]
        name = f"runs/{rid}.json"
        state, doc = read_doc(source, name, SUMMARY)
        if doc is not None and doc["run_id"] != rid:
            print(f"::warning::e2e-index: {name} rejected: run_id is not the file's")
            state, doc = REJECTED, None
        if doc is None:
            if state == MISSING:
                print(f"::warning::e2e-index: {name} is listed in the index but missing")
            if state == REJECTED:
                snap.runs_rejected += 1
            else:
                snap.runs_failed += 1
            continue
        snap.runs[rid] = doc
    runs = []
    for entry in entries:
        rid = entry["run_id"]
        if rid in snap.runs:
            runs.append(entry)
        elif rid in known:
            runs.append(known[rid])    # matches the file the mirror has
    snap.index = {"schema": SCHEMA, "updated_at": index["updated_at"], "runs": runs}
    return snap


# -- unreleased cases ----------------------------------------------------------
# Unreleased features stay off the public page. This step runs after the
# allowlist, on documents that already passed it: a pending-ship case keeps
# its id, user_type, priority, status, automated and test_count, but not its
# title or use case, and neither does a test that covers one.
UNRELEASED_TITLE = "Unreleased case"
UNRELEASED_USE_CASE = "unreleased"


def pending_ship_ids(coverage: dict | None) -> set[str]:
    """The ids of the pending-ship cases in the coverage mirrored this tick.
    A tick without a coverage mirrors no run file (see collect), so a run
    file is never written without this set."""
    if not coverage:
        return set()
    return {case["id"] for area in coverage["areas"].values() for case in area["cases"]
            if case["status"] == "pending-ship"}


def hide_unreleased_cases(coverage: dict) -> int:
    """Blank the title and use case of every pending-ship case, in place.
    Returns how many cases were hidden."""
    n = 0
    for area in coverage["areas"].values():
        for case in area["cases"]:
            if case["status"] == "pending-ship":
                case["title"], case["use_case"] = UNRELEASED_TITLE, UNRELEASED_USE_CASE
                n += 1
    return n


def hide_unreleased_tests(summary: dict, pending: set[str]) -> int:
    """Blank the title and use case of every test that covers a pending-ship
    case, in place, and point its file at areas/<area>/unreleased.spec.ts,
    since the real path names the use case. Returns how many were hidden."""
    n = 0
    for test in summary["tests"]:
        if pending.intersection(test["case_ids"]):
            test["title"], test["use_case"] = UNRELEASED_TITLE, None
            test["file"] = f"areas/{test['area']}/{UNRELEASED_USE_CASE}.spec.ts"
            n += 1
    return n


def hide_unreleased(snap: Snapshot):
    """Hide the unreleased cases in everything the tick is about to write.
    The index needs nothing: its entries have no tests. Applying it twice
    changes nothing more."""
    pending = pending_ship_ids(snap.coverage)
    cases = hide_unreleased_cases(snap.coverage) if snap.coverage else 0
    tests = files = 0
    for summary in snap.runs.values():
        n = hide_unreleased_tests(summary, pending)
        tests += n
        files += 1 if n else 0
    if cases or tests:
        print(f"e2e-index: hid unreleased cases: {cases} in coverage.json, {tests} tests "
              f"in {files} run files")


# -- write --------------------------------------------------------------------
def _put(store, path: str, obj: dict, changes: list):
    """Write `obj` unless the committed file already holds it."""
    old = _read_stored(store, path)
    if old == obj:
        return
    store.upload_json(path, obj, compact=True)
    changes.append((path, "new" if old is None else "changed"))


def write(store, snap: Snapshot) -> list[tuple[str, str]]:
    """Write the run files, then the coverage, then the index that names the
    runs. Returns (path, "new" | "changed") for every file written."""
    changes: list[tuple[str, str]] = []
    for rid, doc in snap.runs.items():
        _put(store, run_path(rid), doc, changes)
    if snap.coverage is not None:
        _put(store, COVERAGE_PATH, snap.coverage, changes)
    if snap.index is not None:
        _put(store, INDEX_PATH, snap.index, changes)
    return changes


# -- main ---------------------------------------------------------------------
def _env_is(name: str, value: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() == value


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Mirror Comfy-Org/regression-test-suite's results under e2e/ on the "
                    "results branch.")
    ap.add_argument("--backfill", action="store_true", default=_env_is("E2E_BACKFILL", "true"),
                    help="mirror every run the suite's index lists (no per-tick cap)")
    ap.add_argument("--max-runs", type=int, default=MAX_RUNS,
                    help="run files to mirror per tick, newest first")
    ap.add_argument("--skip-publish", "--dry-run", action="store_true",
                    default=_env_is("E2E_PUBLISH", "false"),
                    help="write against the local checkout and print what would change, no push")
    ap.add_argument("--source-dir",
                    help="read a local copy of the suite's results branch instead of the API")
    ap.add_argument("--suite-prefix", default=SUITE_PREFIX,
                    help="directory of the suite's files on its results branch "
                         "(empty: the branch root)")
    storage.add_storage_args(ap)
    ap.set_defaults(prefix=E2E_DIR)
    return ap.parse_args(argv)


def make_source(args):
    """The source to read, or None when the API is wanted and there is no
    token. The Actions token is never a fallback: it cannot read the suite."""
    if args.source_dir:
        return DirSource(args.source_dir, args.suite_prefix)
    token = (os.environ.get(TOKEN_ENV) or "").strip()
    return ApiSource(token, prefix=args.suite_prefix) if token else None


def run(args: argparse.Namespace, store=None, source=None) -> int:
    source = source or make_source(args)
    if source is None:
        print(f"::warning::e2e-index: {TOKEN_ENV} is not set, so nothing is mirrored "
              "(README: E2E regression index)")
        return 0
    try:
        opened = source.open()
    except SourceError as e:
        print(f"::error::e2e-index: {e}. It needs read-only Contents on {SUITE_REPO}.")
        return 1
    if opened == NO_BRANCH:
        print(f"e2e-index: {source.label} does not exist yet; nothing to mirror")
        return 0
    if opened != OK:
        print("::warning::e2e-index: the suite's results branch could not be read; "
              "the next tick tries again")
        return 0

    store = store or storage.from_args(args)
    snap = collect(source, store, None if args.backfill else args.max_runs)
    hide_unreleased(snap)
    at = f"@{source.sha[:8]}" if source.sha else ""
    print(f"e2e-index: {source.label}{at}: index lists {snap.listed} runs"
          f" ({snap.entries_rejected} entries rejected), coverage {snap.coverage_state};"
          f" {snap.read} run files read ({snap.runs_rejected} rejected,"
          f" {snap.runs_failed} failed), {snap.waiting} wait for later ticks;"
          f" {source.calls} API calls")
    if snap.index is None and snap.coverage is None:
        print("e2e-index: nothing to mirror")
        return 0

    verb = "would write" if args.skip_publish else "writes"

    def write_e2e_index(st):
        changes = write(st, snap)
        for path, how in changes:
            print(f"e2e-index: {verb} {path} ({how})")
        if not changes:
            print("e2e-index: the mirror is up to date")

    if args.skip_publish:
        write_e2e_index(store)
        print("e2e-index: dry run, nothing published")
    else:
        store.register_derived(write_e2e_index)
        store.finalize(f"e2e index: {source.label}{at}, {len(snap.runs)} run files")
    if snap.runs_failed or source.stopped:
        print(f"::warning::e2e-index: incomplete tick ({source.stopped or 'reads failed'}); "
              "the next tick tries again")
    return 0


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
