"""e2e_index: the allowlist the suite's documents pass before they reach the
public results branch, and the mirror end to end against a local results
remote, with the suite read from fixture files or a URL-routed contents API
fake."""
import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import requests

import e2e_index as ei
import storage
from conftest import ROOT, make_remote, workflow_steps

FIX = Path(__file__).resolve().parent / "fixtures" / "e2e"
REPO = ei.SUITE_REPO
API = f"{ei.GITHUB_API}/repos/{REPO}"
SHA1 = "1" * 40
SHA2 = "2" * 40
NEWEST, MIDDLE, OLDEST = "19900000003", "19900000002", "19900000001"
RUN_KEYS = ["schema", "run_id", "run_attempt", "run_url", "trigger", "selection", "release",
            "target_env", "suite_sha", "deployed_sha", "started_at", "finished_at", "status",
            "totals", "areas"]
TEST_KEYS = ["area", "user_type", "use_case", "file", "title", "case_ids", "tags", "status",
             "duration_ms", "retries", "failure_category"]
WORKFLOW = ".github/workflows/e2e-index.yml"


def load(name):
    return json.loads((FIX / "results" / name).read_text(encoding="utf-8"))


def run_url(run_id, attempt=None):
    return f"https://github.com/{REPO}/actions/runs/{run_id}" + (
        f"/attempts/{attempt}" if attempt else "")


# -- sources and storage -----------------------------------------------------------
class CountingSource(ei.DirSource):
    """A fixture tree as the suite's branch, recording what was read."""

    def __init__(self, root):
        super().__init__(root)
        self.read_names = []

    def read(self, name):
        self.read_names.append(name)
        return super().read(name)


def source_copy(tmp_path, name="src"):
    """A copy of the fixture branch the test may change."""
    dest = tmp_path / name
    shutil.copytree(FIX / "results", dest / "results")
    return dest


def edit(root, name, fn):
    p = root / "results" / name
    doc = json.loads(p.read_text(encoding="utf-8"))
    fn(doc)
    p.write_text(json.dumps(doc), encoding="utf-8")


def _store(tmp_path, remote, name):
    return storage.GitHubStorage("local/test", "results", tmp_path / name, prefix="e2e",
                                 remote_url=str(remote))


def remote_text(bare, path):
    r = subprocess.run(["git", "-C", str(bare), "cat-file", "-p", f"results:{path}"],
                       capture_output=True, check=False)
    return r.stdout.decode("utf-8") if r.returncode == 0 else None


def remote_json(bare, path):
    text = remote_text(bare, path)
    return json.loads(text) if text is not None else None


def remote_head(bare):
    return subprocess.run(["git", "-C", str(bare), "rev-parse", "results"], capture_output=True,
                          text=True, check=True).stdout.strip()


def remote_runs(bare):
    out = subprocess.run(["git", "-C", str(bare), "ls-tree", "--name-only", "results",
                          "e2e/runs/"], capture_output=True, text=True, check=True).stdout
    return sorted(Path(p).stem for p in out.split())


def args(**kw):
    a = ei.parse_args([])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def no_storage(*a, **kw):
    raise AssertionError("the results checkout must not be touched")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (ei.TOKEN_ENV, "E2E_PUBLISH", "E2E_BACKFILL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(ei.time, "sleep", lambda s: None)


@pytest.fixture
def remote(tmp_path):
    return make_remote(tmp_path, {"regression/latest/master.json": {"commit": "aaa"}})


# -- GitHub contents API fake ---------------------------------------------------------
class Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def json(self):
        if isinstance(self._body, bytes):
            raise ValueError("not json")
        return self._body

    @property
    def content(self):
        return self._body if isinstance(self._body, bytes) else json.dumps(self._body).encode()


class FakeApi:
    """requests.get routed by URL; a route's answers are served in order and
    the last one repeats. Unmatched URLs answer 404."""

    def __init__(self, monkeypatch):
        self.routes = {}
        self.calls = []
        monkeypatch.setattr(requests, "get", self.get)

    def on(self, path, *answers):
        self.routes[f"{API}{path}"] = list(answers)
        return self

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params or {}), dict(headers or {})))
        answers = self.routes.get(url)
        if not answers:
            return Resp(404, {"message": "Not Found"})
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def count(self, fragment):
        return sum(1 for url, _, _ in self.calls if fragment in url)


def suite_api(fake, root=FIX, sha=SHA1, answers=None):
    """The suite's branch at `sha` holding the files under root/results;
    `answers` replaces the answers for some of them (name -> statuses)."""
    fake.on("", Resp(200, {"full_name": REPO}))
    fake.on("/branches/results", Resp(200, {"name": "results", "commit": {"sha": sha}}))
    for p in sorted((Path(root) / "results").rglob("*.json")):
        name = p.relative_to(Path(root) / "results").as_posix()
        statuses = (answers or {}).get(name)
        if statuses:
            fake.on(f"/contents/results/{name}",
                    *[Resp(s, p.read_bytes() if s == 200 else {"message": "x"}) for s in statuses])
        else:
            fake.on(f"/contents/results/{name}", Resp(200, p.read_bytes()))
    return fake


# -- the allowlist ----------------------------------------------------------------------
def test_a_summary_keeps_its_schema_and_drops_every_other_key(capsys):
    raw = load(f"runs/{NEWEST}.json")
    doc = ei.validate(ei.SUMMARY, raw, "runs/x.json")
    assert list(doc) == RUN_KEYS + ["tests"]
    assert list(doc["totals"]) == ["total", "passed", "failed", "flaky", "skipped", "blocked"]
    assert list(doc["areas"]["billing"]) == ["total", "passed", "failed", "flaky", "skipped",
                                             "blocked", "duration_ms", "required", "automated",
                                             "coverage_pct"]
    assert all(list(t) == TEST_KEYS for t in doc["tests"])
    # Apart from the dropped keys and the masked email, nothing changed.
    expected = copy.deepcopy(raw)
    del expected["error_log"], expected["totals"]["workspace_id"]
    del expected["areas"]["billing"]["stdout"]
    del expected["tests"][1]["error"], expected["tests"][1]["attachments"]
    expected["tests"][3]["title"] = "login as [email] shows the dashboard"
    assert doc == expected
    out = capsys.readouterr().out
    assert "runs/x.json: dropped 5 keys outside the schema" in out
    assert "tests[1].error" in out and "error_log" in out and "masked 1 email" in out


def test_an_index_entry_has_no_tests_and_nested_keys_are_dropped_too():
    raw = load(f"runs/{MIDDLE}.json")
    raw["release"]["build_url"] = "https://internal.example/build/7"
    raw["areas"]["auth"]["accounts"] = ["E2E_AUTH_VERIFIED_EMAIL"]
    entry = ei.validate(ei.INDEX_ENTRY, raw, "index.json runs[0]")
    assert list(entry) == RUN_KEYS                                  # tests is not an index key
    assert entry["release"] == {"product": "cloud", "version": "1.52.0"}
    assert "accounts" not in entry["areas"]["auth"]


def test_the_coverage_keeps_its_schema_and_masks_titles(capsys):
    doc = ei.validate(ei.COVERAGE, load("coverage.json"), "coverage.json")
    billing, auth = doc["areas"]["billing"], doc["areas"]["auth"]
    assert list(billing) == ["title", "prefix", "owners", "required", "automated",
                             "coverage_pct", "pending_ship", "optional", "optional_automated",
                             "cases"]
    assert "description" not in auth
    assert "source" not in billing["cases"][0] and "notes" not in billing["cases"][3]
    assert auth["cases"][2]["title"] == "Password reset mail reaches [email]"
    assert doc["totals"]["coverage_pct"] == 44.4 and billing["owners"] == ["@marawan206"]
    assert "dropped 3 keys" in capsys.readouterr().out


def _set(doc, path, value):
    for key in path[:-1]:
        doc = doc[key]
    doc[path[-1]] = value


@pytest.mark.parametrize("path, value", [
    (("run_attempt",), "1"),
    (("run_attempt",), True),
    (("run_attempt",), 0),
    (("schema",), 2),
    (("totals", "passed"), -1),
    (("totals", "passed"), 1.5),
    (("status",), "ok"),
    (("trigger",), "cron"),
    (("started_at",), "yesterday"),
    (("suite_sha",), "not-a-sha"),
    (("target_env",), None),
    (("release",), "cloud 1.52.0"),
    (("areas",), []),
    (("areas", "billing", "coverage_pct"), 101),
    (("areas", "billing", "duration_ms"), float("inf")),
    (("tests",), {}),
    (("tests", 0, "duration_ms"), "98000"),
    (("tests", 0, "case_ids"), "BILL-TOPUP-001"),
    (("tests", 0, "case_ids", 0), "bill topup 1"),
    (("tests", 0, "tags", 0), "smoke"),
    (("tests", 0, "title"), 42),
    (("tests", 0, "failure_category"), "flaky"),
    (("tests", 0, "file"), "areas/billing/../../etc/passwd.spec.ts"),
    (("tests", 0, "user_type"), "qa.bot@example.com"),           # an identifier holds no email
    (("deployed_sha",), "https://cloud.comfy.org/version"),     # ... and no URL
])
def test_a_wrong_type_or_form_rejects_the_run(path, value, capsys):
    raw = load(f"runs/{NEWEST}.json")
    _set(raw, path, value)
    assert ei.validate(ei.SUMMARY, raw, "runs/x.json") is None
    where = ".".join(str(k) for k in path).replace(".0", "[0]")
    assert f"runs/x.json rejected: {where}" in capsys.readouterr().out


def test_an_area_key_out_of_form_or_a_missing_key_rejects_and_a_missing_null_is_null(capsys):
    raw = load(f"runs/{OLDEST}.json")
    raw["areas"]["Billing Team"] = raw["areas"].pop("billing")
    assert ei.validate(ei.SUMMARY, raw, "a") is None
    assert "areas.<key>: key not in the allowed form" in capsys.readouterr().out
    raw = load(f"runs/{OLDEST}.json")
    del raw["run_id"]
    assert ei.validate(ei.SUMMARY, raw, "b") is None
    assert "b rejected: run_id: missing" in capsys.readouterr().out
    raw = load(f"runs/{OLDEST}.json")
    del raw["release"], raw["deployed_sha"], raw["tests"][0]["failure_category"]
    doc = ei.validate(ei.SUMMARY, raw, "c")
    assert doc["release"] is None and doc["deployed_sha"] is None
    assert doc["tests"][0]["failure_category"] is None and list(doc) == RUN_KEYS + ["tests"]


@pytest.mark.parametrize("title, expected", [
    ("login as qa.bot+billing@example.com works", "login as [email] works"),
    ("mail a.b@sub.example.co.uk and c@d.io", "mail [email] and [email]"),
    ("url-encoded user%40example.com", "url-encoded [email]"),
    ("split us​er@exa‍mple.com", "split [email]"),
    ("fullwidth user＠example.com", "fullwidth [email]"),
    ("tab\tand\nnewline", "tab and newline"),
    ("tagged @smoke for BILL-TOPUP-001 at 10:00", "tagged @smoke for BILL-TOPUP-001 at 10:00"),
])
def test_anything_shaped_like_an_email_in_a_title_is_masked(title, expected):
    raw = load(f"runs/{MIDDLE}.json")
    raw["tests"][0]["title"] = title
    assert ei.validate(ei.SUMMARY, raw, "t")["tests"][0]["title"] == expected


def test_a_long_title_is_cut_and_an_area_title_is_masked():
    raw = load(f"runs/{MIDDLE}.json")
    raw["tests"][0]["title"] = "x" * 1000
    assert len(ei.validate(ei.SUMMARY, raw, "t")["tests"][0]["title"]) == 300
    cov = load("coverage.json")
    cov["areas"]["auth"]["title"] = "Auth (ask owner@example.com)"
    assert ei.validate(ei.COVERAGE, cov, "c")["areas"]["auth"]["title"] == "Auth (ask [email])"


@pytest.mark.parametrize("url", [
    f"https://github.com/Comfy-Org/other-repo/actions/runs/{MIDDLE}",
    f"http://github.com/{REPO}/actions/runs/{MIDDLE}",
    f"https://github.com/{REPO}/actions/runs/{MIDDLE}?check_suite_focus=true",
    f"https://github.com/{REPO}/actions/runs/{MIDDLE}/../../../settings",
    f"https://github.com.evil.example/{REPO}/actions/runs/{MIDDLE}",
    f"https://github.com/{REPO}/actions/runs/{OLDEST}",                 # another run's page
    "javascript:alert(1)",
    "",
    42,
])
def test_run_url_must_be_the_runs_own_page_in_the_suite(url, capsys):
    raw = load(f"runs/{MIDDLE}.json")
    raw["run_url"] = url
    assert ei.validate(ei.SUMMARY, raw, "r") is None
    assert ei.validate(ei.INDEX_ENTRY, raw, "i") is None
    assert "r rejected: run_url" in capsys.readouterr().out


def test_run_url_may_name_an_attempt():
    raw = load(f"runs/{MIDDLE}.json")
    raw["run_url"] = run_url(MIDDLE, 3)
    assert ei.validate(ei.SUMMARY, raw, "r")["run_url"] == run_url(MIDDLE, 3)


def test_run_url_may_be_null_for_a_local_run_and_a_string_still_needs_the_suite_page(capsys):
    raw = load(f"runs/{MIDDLE}.json")
    raw["run_url"], raw["trigger"] = None, "local"
    doc = ei.validate(ei.SUMMARY, raw, "r")
    assert doc["run_url"] is None and doc["trigger"] == "local"
    entry = ei.validate(ei.INDEX_ENTRY, raw, "i")
    assert entry["run_url"] is None and list(entry) == RUN_KEYS
    del raw["run_url"]                                           # a missing null reads as null
    assert ei.validate(ei.SUMMARY, raw, "m")["run_url"] is None
    raw["run_url"] = f"https://github.com/Comfy-Org/other/actions/runs/{MIDDLE}"
    assert ei.validate(ei.SUMMARY, raw, "s") is None
    assert "s rejected: run_url: not in the allowed form" in capsys.readouterr().out


def test_a_test_outside_a_user_type_folder_has_a_null_user_type():
    raw = load(f"runs/{MIDDLE}.json")
    raw["tests"][0].update(user_type=None, file="areas/billing/topup-saved-card.spec.ts")
    test = ei.validate(ei.SUMMARY, raw, "t")["tests"][0]
    assert test["user_type"] is None and test["use_case"] == "topup-saved-card"
    assert list(test) == TEST_KEYS


def test_a_test_outside_a_user_type_folder_may_have_a_null_use_case():
    raw = load(f"runs/{MIDDLE}.json")
    raw["tests"][0].update(user_type=None, use_case=None, file="areas/billing/misc.spec.ts")
    test = ei.validate(ei.SUMMARY, raw, "t")["tests"][0]
    assert test["user_type"] is None and test["use_case"] is None
    raw["tests"][1]["use_case"] = "Not A Slug"                   # a string still needs its form
    assert ei.validate(ei.SUMMARY, raw, "u") is None


def test_a_coverage_case_still_needs_its_user_type_and_use_case():
    cov = load("coverage.json")
    cov["areas"]["auth"]["cases"][0]["user_type"] = None
    assert ei.validate(ei.COVERAGE, cov, "c") is None


def test_a_local_run_with_null_fields_is_mirrored(tmp_path, remote):
    src = source_copy(tmp_path)

    def local(doc):
        doc.update(run_url=None, trigger="local")
    edit(src, f"runs/{OLDEST}.json", local)
    edit(src, f"runs/{OLDEST}.json", lambda d: d["tests"][0].update(user_type=None, use_case=None))
    edit(src, "index.json", lambda d: local(d["runs"][2]))
    assert ei.run(args(), store=_store(tmp_path, remote, "a"), source=ei.DirSource(src)) == 0
    assert remote_runs(remote) == [OLDEST, MIDDLE, NEWEST]
    assert remote_json(remote, "e2e/index.json")["runs"][2]["run_url"] is None
    test = remote_json(remote, f"e2e/runs/{OLDEST}.json")["tests"][0]
    assert test["user_type"] is None and test["use_case"] is None


def test_a_body_that_is_not_json_or_holds_nan_is_rejected(capsys):
    assert ei.parse(b"{not json", "a") is None
    assert ei.parse(b'{"x": NaN}', "b") is None
    assert ei.parse(b"\xff\xfe", "c") is None
    assert ei.parse(b'{"x": 1}', "d") == {"x": 1}
    assert capsys.readouterr().out.count("rejected: not JSON") == 3


def test_the_index_keeps_one_valid_entry_per_run_newest_first_and_at_most_500(capsys):
    template = ei.validate(ei.INDEX_ENTRY, load(f"runs/{MIDDLE}.json"), "t")
    runs = []
    for i in range(510):
        rid = str(20000000000 - i)
        runs.append({**template, "run_id": rid, "run_url": run_url(rid)})
    runs.insert(3, {**runs[2]})                                     # a duplicate
    runs[5]["run_url"] = run_url("1")                               # a rejected entry
    capsys.readouterr()
    snap = ei.Snapshot()
    entries = ei.index_entries({"runs": runs}, snap)
    assert len(entries) == 500 and snap.entries_rejected == 1
    assert [e["run_id"] for e in entries[:3]] == ["20000000000", "19999999999", "19999999998"]
    assert len({e["run_id"] for e in entries}) == 500
    out = capsys.readouterr().out
    assert out.count("::warning::") == 1
    assert "index.json: 1 entries rejected (runs[5]: run_url: not the URL of run_id)" in out
    # Keys outside the schema in every entry make one line, not one per entry.
    snap = ei.Snapshot()
    ei.index_entries({"runs": [{**r, "error": "x"} for r in runs[:50]]}, snap)
    out = capsys.readouterr().out
    assert out.count("::warning::") == 2 and "index.json: dropped 49 keys outside" in out
    assert "(runs[0].error, runs[1].error, runs[2].error, runs[3].error, runs[4].error, ...)" in out


# -- end to end ---------------------------------------------------------------------------
def test_first_tick_mirrors_every_file_and_a_second_tick_pushes_nothing(tmp_path, remote, capsys):
    source = CountingSource(FIX)
    assert ei.run(args(), store=_store(tmp_path, remote, "a"), source=source) == 0
    assert source.read_names == ["coverage.json", "index.json", f"runs/{NEWEST}.json",
                                 f"runs/{MIDDLE}.json", f"runs/{OLDEST}.json"]
    out = capsys.readouterr().out
    assert ("index lists 3 runs (0 entries rejected), coverage ok; 3 run files read "
            "(0 rejected, 0 failed), 0 wait for later ticks") in out
    assert "e2e-index: writes e2e/index.json (new)" in out and "pushed results" in out
    assert ("index.json: dropped 3 keys outside the schema (runs[0].totals.workspace_id, "
            "runs[0].areas.billing.stdout, runs[0].error_log)") in out

    assert remote_runs(remote) == [OLDEST, MIDDLE, NEWEST]
    text = remote_text(remote, "e2e/index.json")
    index = json.loads(text)
    assert text == json.dumps(index, separators=(",", ":"))           # compact
    assert index["schema"] == 1 and index["updated_at"] == "2026-12-03T12:08:02Z"
    assert [r["run_id"] for r in index["runs"]] == [NEWEST, MIDDLE, OLDEST]
    assert all(list(r) == RUN_KEYS for r in index["runs"])            # error_log and co. dropped
    newest = remote_json(remote, f"e2e/runs/{NEWEST}.json")
    assert newest == ei.validate(ei.SUMMARY, load(f"runs/{NEWEST}.json"), "x")
    assert "@example.com" not in remote_text(remote, f"e2e/runs/{NEWEST}.json")
    assert remote_json(remote, f"e2e/runs/{OLDEST}.json") == load(f"runs/{OLDEST}.json")
    coverage = remote_json(remote, "e2e/coverage.json")
    assert "@example.com" not in json.dumps(coverage) and coverage["totals"]["required"] == 9
    assert remote_json(remote, "regression/latest/master.json") == {"commit": "aaa"}
    head = remote_head(remote)

    # Re-mirroring the same branch reads no run file and pushes nothing.
    source = CountingSource(FIX)
    assert ei.run(args(), store=_store(tmp_path, remote, "b"), source=source) == 0
    assert source.read_names == ["coverage.json", "index.json"]
    out = capsys.readouterr().out
    assert "the mirror is up to date" in out and "nothing new to publish" in out
    assert remote_head(remote) == head


def test_the_cap_mirrors_the_newest_runs_first_and_backfill_lifts_it(tmp_path, remote, capsys):
    assert ei.run(args(max_runs=1), store=_store(tmp_path, remote, "a"), source=ei.DirSource(FIX)) == 0
    assert "1 run files read (0 rejected, 0 failed), 2 wait for later ticks" in \
        capsys.readouterr().out
    assert remote_runs(remote) == [NEWEST]
    # The mirrored index never names a run whose file is not mirrored.
    assert [r["run_id"] for r in remote_json(remote, "e2e/index.json")["runs"]] == [NEWEST]

    source = CountingSource(FIX)
    ei.run(args(max_runs=1), store=_store(tmp_path, remote, "b"), source=source)
    assert source.read_names[2:] == [f"runs/{MIDDLE}.json"]
    assert [r["run_id"] for r in remote_json(remote, "e2e/index.json")["runs"]] == [NEWEST, MIDDLE]

    ei.run(args(max_runs=1, backfill=True), store=_store(tmp_path, remote, "c"),
           source=ei.DirSource(FIX))
    assert remote_runs(remote) == [OLDEST, MIDDLE, NEWEST]
    assert len(remote_json(remote, "e2e/index.json")["runs"]) == 3


def test_a_rerun_refreshes_its_run_file_and_its_index_entry(tmp_path, remote):
    src = source_copy(tmp_path)
    ei.run(args(), store=_store(tmp_path, remote, "a"), source=ei.DirSource(src))

    def rerun(doc):
        doc["run_attempt"], doc["run_url"], doc["status"] = 2, run_url(MIDDLE, 2), "failed"
    edit(src, f"runs/{MIDDLE}.json", rerun)
    edit(src, "index.json", lambda d: rerun(d["runs"][1]))
    source = CountingSource(src)
    ei.run(args(), store=_store(tmp_path, remote, "b"), source=source)
    assert source.read_names[2:] == [f"runs/{MIDDLE}.json"]
    assert remote_json(remote, f"e2e/runs/{MIDDLE}.json")["run_attempt"] == 2
    entry = remote_json(remote, "e2e/index.json")["runs"][1]
    assert entry["run_url"] == run_url(MIDDLE, 2) and entry["status"] == "failed"


def test_a_rejected_entry_or_run_file_is_left_out_and_the_rest_is_mirrored(tmp_path, remote,
                                                                           capsys):
    src = source_copy(tmp_path)
    edit(src, "index.json",
         lambda d: d["runs"][1].update(run_url=f"https://github.com/Comfy-Org/x/actions/runs/{MIDDLE}"))
    edit(src, f"runs/{OLDEST}.json", lambda d: d["tests"][0].update(status="exploded"))
    source = CountingSource(src)
    assert ei.run(args(), store=_store(tmp_path, remote, "a"), source=source) == 0
    out = capsys.readouterr().out
    assert "index.json: 1 entries rejected (runs[1]: run_url: not in the allowed form)" in out
    assert f"runs/{OLDEST}.json rejected: tests[0].status: not one of" in out
    assert "(1 entries rejected)" in out and "2 run files read (1 rejected, 0 failed)" in out
    assert f"runs/{MIDDLE}.json" not in source.read_names          # its entry was refused
    assert remote_runs(remote) == [NEWEST]
    assert [r["run_id"] for r in remote_json(remote, "e2e/index.json")["runs"]] == [NEWEST]

    # A run whose file the suite fixes is mirrored by the next tick.
    edit(src, f"runs/{OLDEST}.json", lambda d: d["tests"][0].update(status="blocked"))
    ei.run(args(), store=_store(tmp_path, remote, "b"), source=ei.DirSource(src))
    assert remote_runs(remote) == [OLDEST, NEWEST]


def test_a_branch_without_an_index_yet_mirrors_only_the_coverage(tmp_path, remote, capsys):
    src = source_copy(tmp_path)
    (src / "results" / "index.json").unlink()
    assert ei.run(args(), store=_store(tmp_path, remote, "a"), source=ei.DirSource(src)) == 0
    assert "results/index.json is not on" in capsys.readouterr().out
    assert remote_json(remote, "e2e/coverage.json")["schema"] == 1
    assert remote_text(remote, "e2e/index.json") is None and remote_runs(remote) == []


def test_the_log_never_quotes_a_value_from_the_suite(tmp_path, remote, capsys):
    src = source_copy(tmp_path)

    def leak(doc):
        doc["debug"] = "SECRET-VALUE-1"
        doc["totals"]["leak@corp.example"] = 1
        doc["tests"][0]["title"] = "as SECRET-USER@corp.example"
        doc["tests"][1]["error"] = {"message": "SECRET-VALUE-2"}
    edit(src, f"runs/{NEWEST}.json", leak)
    edit(src, f"runs/{MIDDLE}.json", lambda d: d.update(run_attempt="SECRET-VALUE-3"))
    edit(src, "index.json", lambda d: d["runs"][2].update(target_env="SECRET VALUE 4"))
    ei.run(args(skip_publish=True), store=_store(tmp_path, remote, "a"), source=ei.DirSource(src))
    out = capsys.readouterr().out
    assert "SECRET" not in out and "corp.example" not in out
    assert "totals.<key>" in out and "run_attempt: expected an integer" in out


def test_a_dry_run_writes_the_local_checkout_and_prints_what_would_change(tmp_path, remote,
                                                                          capsys):
    head = remote_head(remote)
    store = _store(tmp_path, remote, "a")
    assert ei.run(args(skip_publish=True), store=store, source=ei.DirSource(FIX)) == 0
    out = capsys.readouterr().out
    for path in (f"e2e/runs/{NEWEST}.json", "e2e/coverage.json", "e2e/index.json"):
        assert f"e2e-index: would write {path} (new)" in out
    assert "dry run, nothing published" in out and "pushed" not in out
    assert remote_head(remote) == head
    local = json.loads((store.workdir / "e2e" / "index.json").read_text(encoding="utf-8"))
    assert len(local["runs"]) == 3


# -- the suite through the contents API -----------------------------------------------------
def test_no_token_skips_with_a_warning_and_touches_nothing(monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_TOKEN", "actions-token")       # never a fallback
    monkeypatch.setenv(ei.TOKEN_ENV, "  ")
    fake = FakeApi(monkeypatch)
    monkeypatch.setattr(storage, "from_args", no_storage)
    assert ei.run(args()) == 0
    assert fake.calls == []
    assert f"::warning::e2e-index: {ei.TOKEN_ENV} is not set" in capsys.readouterr().out


def test_a_suite_without_a_results_branch_is_a_no_op(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv(ei.TOKEN_ENV, "suite-token")
    fake = FakeApi(monkeypatch).on("", Resp(200, {"full_name": REPO}))
    monkeypatch.setattr(storage, "from_args", no_storage)
    assert ei.run(args()) == 0
    assert len(fake.calls) == 2
    assert f"e2e-index: {REPO}@results does not exist yet; nothing to mirror" in \
        capsys.readouterr().out
    assert ei.run(args(source_dir=str(tmp_path / "nothing"))) == 0      # the same for a local copy
    assert "does not exist yet" in capsys.readouterr().out


@pytest.mark.parametrize("branch, repo", [(404, 404), (401, None), (403, None)])
def test_a_token_that_cannot_read_the_suite_fails_the_run(monkeypatch, capsys, branch, repo):
    monkeypatch.setenv(ei.TOKEN_ENV, "suite-token")
    fake = FakeApi(monkeypatch).on("/branches/results", Resp(branch, {"message": "x"},
                                                             {"X-RateLimit-Remaining": "4000"}))
    if repo:
        fake.on("", Resp(repo, {"message": "Not Found"}))
    monkeypatch.setattr(storage, "from_args", no_storage)
    assert ei.run(args()) == 1
    out = capsys.readouterr().out
    assert f"::error::e2e-index: {ei.TOKEN_ENV} cannot read {REPO} (HTTP {branch})" in out
    assert "read-only Contents" in out


@pytest.mark.parametrize("answer", [
    Resp(429, {}), Resp(403, {}, {"X-RateLimit-Remaining": "0"}), Resp(503, {}),
    requests.ConnectionError("down")])
def test_a_branch_read_that_may_work_next_tick_is_a_warning(monkeypatch, capsys, answer):
    monkeypatch.setenv(ei.TOKEN_ENV, "suite-token")
    FakeApi(monkeypatch).on("/branches/results", answer)
    monkeypatch.setattr(storage, "from_args", no_storage)
    assert ei.run(args()) == 0
    assert "the next tick tries again" in capsys.readouterr().out


def test_reads_are_pinned_to_the_branch_head_and_a_failed_read_waits(tmp_path, remote,
                                                                     monkeypatch, capsys):
    monkeypatch.setenv(ei.TOKEN_ENV, "suite-token")
    monkeypatch.setenv("GITHUB_TOKEN", "actions-token")
    fake = suite_api(FakeApi(monkeypatch), answers={f"runs/{MIDDLE}.json": [502]})
    assert ei.run(args(), store=_store(tmp_path, remote, "a")) == 0
    contents = [(u, p, h) for u, p, h in fake.calls if "/contents/" in u]
    assert contents and all(p == {"ref": SHA1} for _, p, _ in contents)
    assert all(h["Authorization"] == "Bearer suite-token" for _, _, h in fake.calls)
    assert fake.count(f"/contents/results/runs/{MIDDLE}.json") == 2       # a 5xx is tried twice
    out = capsys.readouterr().out
    assert f"could not read results/runs/{MIDDLE}.json (HTTP 502)" in out
    assert f"{REPO}@results@11111111" in out and "incomplete tick" in out
    assert remote_runs(remote) == [OLDEST, NEWEST]
    assert [r["run_id"] for r in remote_json(remote, "e2e/index.json")["runs"]] == [NEWEST, OLDEST]

    # The next tick, at a newer head, reads only the run that is missing.
    fake = suite_api(FakeApi(monkeypatch), sha=SHA2)
    assert ei.run(args(), store=_store(tmp_path, remote, "b")) == 0
    assert [u.rsplit("/", 1)[1] for u, _, _ in fake.calls] == [
        "results", "coverage.json", "index.json", f"{MIDDLE}.json"]
    assert all(p == {"ref": SHA2} for u, p, _ in fake.calls if "/contents/" in u)
    assert remote_runs(remote) == [OLDEST, MIDDLE, NEWEST]
    assert [r["run_id"] for r in remote_json(remote, "e2e/index.json")["runs"]] == [
        NEWEST, MIDDLE, OLDEST]


def test_a_rate_limit_stops_the_reads_and_publishes_what_was_read(tmp_path, remote, monkeypatch,
                                                                  capsys):
    monkeypatch.setenv(ei.TOKEN_ENV, "suite-token")
    fake = suite_api(FakeApi(monkeypatch))
    fake.on(f"/contents/results/runs/{MIDDLE}.json", Resp(429, {}))
    assert ei.run(args(), store=_store(tmp_path, remote, "a")) == 0
    assert fake.count(f"/runs/{OLDEST}.json") == 0                    # no request once stopped
    assert "incomplete tick (GitHub API 429, rate limited)" in capsys.readouterr().out
    assert remote_runs(remote) == [NEWEST]


# -- unreleased cases ---------------------------------------------------------------------
PENDING = "BILL-PM-001"     # the fixture coverage's pending-ship case


def covers_pending(doc):
    """The oldest run's first test also covers the pending-ship case."""
    doc["tests"][0]["case_ids"].append(PENDING)


def test_a_pending_ship_case_is_hidden_and_an_active_one_is_not():
    coverage = ei.validate(ei.COVERAGE, load("coverage.json"), "c")
    before = copy.deepcopy(coverage)
    assert ei.pending_ship_ids(coverage) == {PENDING}
    assert ei.hide_unreleased_cases(coverage) == 1
    cases = {c["id"]: c for a in coverage["areas"].values() for c in a["cases"]}
    old = {c["id"]: c for a in before["areas"].values() for c in a["cases"]}
    assert cases[PENDING] == {**old[PENDING], "title": "Unreleased case", "use_case": "unreleased"}
    assert all(cases[i] == old[i] for i in cases if i != PENDING)     # active and retired alike
    assert {k: v for k, v in coverage.items() if k != "areas"} == \
        {k: v for k, v in before.items() if k != "areas"}


def test_a_test_that_covers_a_pending_ship_case_is_hidden():
    summary = ei.validate(ei.SUMMARY, load(f"runs/{OLDEST}.json"), "r")
    covers_pending(summary)
    before = copy.deepcopy(summary)
    assert ei.hide_unreleased_tests(summary, {PENDING}) == 1
    assert summary["tests"][0] == {**before["tests"][0], "title": "Unreleased case",
                                   "use_case": None, "file": "areas/billing/unreleased.spec.ts"}
    assert summary["tests"][1] == before["tests"][1]
    assert {k: v for k, v in summary.items() if k != "tests"} == \
        {k: v for k, v in before.items() if k != "tests"}
    assert ei.validate(ei.SUMMARY, summary, "hidden") == summary     # still inside the allowlist


def test_a_mirrored_run_hides_its_unreleased_tests_and_the_log_names_none(tmp_path, remote,
                                                                          capsys):
    src = source_copy(tmp_path)
    edit(src, f"runs/{OLDEST}.json", covers_pending)
    assert ei.run(args(), store=_store(tmp_path, remote, "a"), source=ei.DirSource(src)) == 0
    out = capsys.readouterr().out
    assert "e2e-index: hid unreleased cases: 1 in coverage.json, 1 tests in 1 run files" in out
    assert "upgrading the tier" not in out and "Removing the last card" not in out
    test = remote_json(remote, f"e2e/runs/{OLDEST}.json")["tests"][0]
    assert test["title"] == "Unreleased case" and test["use_case"] is None
    assert test["file"] == "areas/billing/unreleased.spec.ts"
    assert test["case_ids"] == ["BILL-SUB-001", PENDING]
    assert "upgrade-tier" not in remote_text(remote, f"e2e/runs/{OLDEST}.json")
    case = remote_json(remote, "e2e/coverage.json")["areas"]["billing"]["cases"][5]
    assert (case["id"], case["title"], case["use_case"]) == (PENDING, "Unreleased case",
                                                             "unreleased")
    assert "Removing the last card" not in remote_text(remote, "e2e/coverage.json")
    # The other runs keep their titles.
    assert remote_json(remote, f"e2e/runs/{NEWEST}.json")["tests"][0]["title"] == \
        "top-up with a saved card adds the credits"


def _break_coverage(src, how):
    if how == "missing":
        (src / "results" / "coverage.json").unlink()
    else:
        edit(src, "coverage.json", lambda d: d.update(schema=2))


@pytest.mark.parametrize("how", ["missing", "rejected"])
def test_no_run_file_is_mirrored_on_a_tick_without_coverage(tmp_path, remote, capsys, how):
    src = source_copy(tmp_path)
    edit(src, f"runs/{OLDEST}.json", covers_pending)
    _break_coverage(src, how)
    source = CountingSource(src)
    assert ei.run(args(), store=_store(tmp_path, remote, "a"), source=source) == 0
    assert not [n for n in source.read_names if n.startswith("runs/")]
    out = capsys.readouterr().out
    assert "no valid coverage.json this tick, so no run file is mirrored; 3 wait" in out
    assert "0 run files read (0 rejected, 0 failed), 3 wait for later ticks" in out
    assert remote_runs(remote) == [] and remote_text(remote, "e2e/coverage.json") is None
    assert remote_json(remote, "e2e/index.json")["runs"] == []    # lists only mirrored runs

    # With the coverage back, the runs go out, hidden.
    shutil.copy(FIX / "results" / "coverage.json", src / "results" / "coverage.json")
    ei.run(args(), store=_store(tmp_path, remote, "b"), source=ei.DirSource(src))
    assert remote_runs(remote) == [OLDEST, MIDDLE, NEWEST]
    assert remote_json(remote, f"e2e/runs/{OLDEST}.json")["tests"][0]["title"] == "Unreleased case"


def test_a_changed_run_waits_too_and_keeps_what_the_mirror_has(tmp_path, remote, capsys):
    src = source_copy(tmp_path)
    ei.run(args(), store=_store(tmp_path, remote, "a"), source=ei.DirSource(src))
    stored = remote_json(remote, "e2e/index.json")["runs"][1]

    def rerun(doc):
        doc["run_attempt"], doc["run_url"] = 2, run_url(MIDDLE, 2)
    edit(src, f"runs/{MIDDLE}.json", rerun)
    edit(src, "index.json", lambda d: rerun(d["runs"][1]))
    _break_coverage(src, "rejected")
    capsys.readouterr()
    source = CountingSource(src)
    ei.run(args(), store=_store(tmp_path, remote, "b"), source=source)
    assert source.read_names == ["coverage.json", "index.json"]
    assert "1 wait for later ticks" in capsys.readouterr().out
    assert remote_json(remote, "e2e/index.json")["runs"][1] == stored
    assert remote_json(remote, f"e2e/runs/{MIDDLE}.json")["run_attempt"] == 1


def test_hiding_unreleased_cases_is_idempotent(tmp_path, remote, capsys):
    summary = ei.validate(ei.SUMMARY, load(f"runs/{OLDEST}.json"), "r")
    covers_pending(summary)
    coverage = ei.validate(ei.COVERAGE, load("coverage.json"), "c")
    snap = ei.Snapshot()
    snap.coverage, snap.runs = coverage, {OLDEST: summary}
    ei.hide_unreleased(snap)
    once = copy.deepcopy((snap.coverage, snap.runs))
    ei.hide_unreleased(snap)
    assert (snap.coverage, snap.runs) == once

    # A second tick over the same branch writes nothing.
    src = source_copy(tmp_path)
    edit(src, f"runs/{OLDEST}.json", covers_pending)
    ei.run(args(), store=_store(tmp_path, remote, "a"), source=ei.DirSource(src))
    head = remote_head(remote)
    capsys.readouterr()
    ei.run(args(), store=_store(tmp_path, remote, "b"), source=ei.DirSource(src))
    assert "nothing new to publish" in capsys.readouterr().out
    assert remote_head(remote) == head


def test_an_empty_suite_prefix_reads_the_branch_root(tmp_path, remote, monkeypatch):
    assert ei.suite_path("results", "index.json") == "results/index.json"
    assert ei.suite_path("", "runs/1.json") == ei.suite_path("/", "runs/1.json") == "runs/1.json"
    monkeypatch.setenv(ei.TOKEN_ENV, "suite-token")
    fake = FakeApi(monkeypatch)
    fake.on("/branches/results", Resp(200, {"commit": {"sha": SHA1}}))
    for p in sorted((FIX / "results").rglob("*.json")):
        fake.on(f"/contents/{p.relative_to(FIX / 'results').as_posix()}", Resp(200, p.read_bytes()))
    assert ei.run(args(suite_prefix=""), store=_store(tmp_path, remote, "a")) == 0
    assert remote_runs(remote) == [OLDEST, MIDDLE, NEWEST]
    assert f"{API}/contents/index.json" in [u for u, _, _ in fake.calls]
    # A local copy laid out the same way.
    assert ei.run(args(suite_prefix="", source_dir=str(FIX / "results"), skip_publish=True),
                  store=_store(tmp_path, remote, "b")) == 0


# -- wiring -------------------------------------------------------------------------------------
def test_parse_args_reads_the_dispatch_inputs_from_env(monkeypatch):
    a = ei.parse_args([])
    assert not a.skip_publish and not a.backfill and a.max_runs == ei.MAX_RUNS == 50
    assert a.prefix == "e2e" and a.results_branch == "results" and a.storage == "github"
    assert a.results_repo == "Comfy-Org/comfyci-runpod-worker" and a.suite_prefix == "results"
    monkeypatch.setenv("E2E_PUBLISH", "false")
    monkeypatch.setenv("E2E_BACKFILL", "true")
    a = ei.parse_args([])
    assert a.skip_publish and a.backfill
    monkeypatch.setenv("E2E_PUBLISH", "")                  # a scheduled run has no inputs
    monkeypatch.setenv("E2E_BACKFILL", "")
    a = ei.parse_args([])
    assert not a.skip_publish and not a.backfill
    monkeypatch.setenv("E2E_PUBLISH", "true")
    assert not ei.parse_args([]).skip_publish
    assert ei.parse_args(["--dry-run", "--max-runs", "5"]).skip_publish


def test_the_workflow_wires_the_token_the_inputs_and_least_privilege():
    text = (ROOT / WORKFLOW).read_text(encoding="utf-8")
    step = dict(workflow_steps(WORKFLOW))["Mirror the e2e results"]
    assert f"{ei.TOKEN_ENV}: ${{{{ secrets.{ei.TOKEN_ENV} }}}}" in step
    assert "GITHUB_TOKEN: ${{ github.token }}" in step
    assert "E2E_PUBLISH: ${{ inputs.publish }}" in step
    assert "E2E_BACKFILL: ${{ inputs.backfill }}" in step
    assert "python scripts/e2e_index.py" in step
    assert "cron: '22,52 * * * *'" in text and "workflow_dispatch:" in text
    assert "group: e2e-index" in text and "cancel-in-progress: false" in text
    assert "\npermissions:\n  contents: read\n" in text and text.count("contents: write") == 1
    # The token is an environment secret: the one job that reads it names the
    # environment whose deployment branches are limited to main.
    assert text.count("environment: e2e-index") == 1 and text.count("\n  mirror:\n") == 1
    job = text.split("\n  mirror:\n", 1)[1]
    assert job.index("environment: e2e-index") < job.index(f"{ei.TOKEN_ENV}: ${{{{ secrets.")
    tests = (ROOT / ".github" / "workflows" / "scripts-tests.yml").read_text(encoding="utf-8")
    assert tests.count(f"'{WORKFLOW}'") == 2
