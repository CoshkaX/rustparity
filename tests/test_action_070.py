"""0.7.0: the GitHub Action (action.yml, action/run.py), run against a small fake of GitHub's API."""

import importlib.util
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "action" / "run.py"
pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="not running from the repository")


def load():
    spec = importlib.util.spec_from_file_location("rustparity_action_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeGitHub(BaseHTTPRequestHandler):
    def _answer(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self):
        server = self.server
        size = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(size)) if size else None
        server.calls.append((self.command, self.path, self.headers["Authorization"]))
        if server.status:
            self._answer(server.status, {"message": "no"})
        elif self.command == "GET":
            page = int(self.path.rsplit("page=", 1)[1])
            self._answer(200, server.comments[100 * (page - 1):100 * page])
        elif self.command == "POST":
            server.comments.append({"id": len(server.comments) + 1, "body": data["body"],
                                    "user": {"login": "github-actions[bot]"}})
            self._answer(201, server.comments[-1])
        else:
            wanted = int(self.path.rsplit("/", 1)[1])
            next(c for c in server.comments if c["id"] == wanted)["body"] = data["body"]
            self._answer(200, {})

    do_GET = do_POST = do_PATCH = _handle

    def log_message(self, *args):
        pass


@pytest.fixture
def github():
    server = HTTPServer(("127.0.0.1", 0), FakeGitHub)
    server.calls, server.comments, server.status = [], [], 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def job(tmp_path, github):
    """Runs the action's script in a folder with two modules; returns a function."""
    work = tmp_path / "work dir"
    work.mkdir()
    (work / "act_ref.py").write_text("import os\ndef f(x: int) -> int: return x\n"
                                     "def g(x: int) -> int: return x\n"
                                     "def token(x: int) -> bool: return any('SECRET' in v for v in os.environ.values())\n"
                                     "def print_command(x: int) -> int:\n    print('::error::from the code'); return 0\n", encoding="utf-8")
    (work / "act_impl.py").write_text("def f(x): return x\ndef g(x): return x if x != 5 else 'ç\\u20ac😀'\n"
                                      "def token(x): return False\ndef print_command(x): return 0\n", encoding="utf-8")
    (work / "json.py").write_text("raise RuntimeError('the folder must not shadow the standard library')\n", encoding="utf-8")
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"number": 7}}))

    def run(args, code=0, **more):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GITHUB_", "RUSTPARITY_", "RUNNER_"))}
        env |= {"RUSTPARITY_ARGS": args, "RUSTPARITY_COMMENT": "true", "RUSTPARITY_NAME": "", "RUSTPARITY_TOKEN": "SECRET",
                "GITHUB_API_URL": f"http://127.0.0.1:{github.server_port}", "GITHUB_REPOSITORY": "a/b",
                "GITHUB_EVENT_PATH": str(event), "GITHUB_WORKFLOW": "CI", "GITHUB_JOB": "test", "GITHUB_RUN_ID": "99",
                "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), "GITHUB_OUTPUT": str(tmp_path / "out"),
                "RUNNER_TEMP": str(tmp_path), "NO_PROXY": "*",
                "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])), **more}
        done = subprocess.run([sys.executable, str(SCRIPT)], cwd=work, env=env, capture_output=True, encoding="utf-8")
        assert done.returncode == code, done.stdout + done.stderr
        assert "Traceback" not in done.stderr, done.stderr
        return done.stdout
    run.folder = tmp_path
    return run


def test_comment_is_added_and_then_updated(job, github):
    github.comments += [{"id": 1, "body": "<!-- rustparity-report: CI/test -->\nnot ours", "user": {"login": "someone"}},
                        {"id": 2, "body": None, "user": None}]
    out = job("act_ref.py:f act_impl.py:f --no-bench")
    assert "[PASS]" in out and len(github.comments) == 3
    body = github.comments[2]["body"]
    assert "### ✅ `act_impl.f` vs `act_ref.f`" in body and "https://github.com/a/b/actions/runs/99" in body
    assert github.calls[-1][0] == "POST" and github.calls[-1][2] == "Bearer SECRET"
    job("rustparity act_ref.py:g act_impl.py:g --no-bench --time 60 --max-reported 1\n# a comment\n\nscan act_ref.py act_impl.py --only f", code=1)
    assert len(github.comments) == 3 and "not ours" in github.comments[0]["body"]
    body = github.comments[2]["body"]
    assert "### ❌ `act_impl.g`" in body and "ç€😀" in body and "### ✅ Scan" in body
    summary = (job.folder / "summary.md").read_text(encoding="utf-8")
    assert summary.count("### ") == 3  # both runs
    report = Path((job.folder / "out").read_text(encoding="utf-8").splitlines()[-1].split("=", 1)[1])
    assert "### ❌" in report.read_text(encoding="utf-8")


def test_comment_beyond_the_first_page(job, github):
    github.comments += [{"id": k, "body": "x", "user": {"login": "u"}} for k in range(1, 151)]
    github.comments.append({"id": 151, "body": "<!-- rustparity-report: mine -->\nold", "user": {"login": "github-actions[bot]"}})
    job("act_ref.py:f act_impl.py:f --no-bench", RUSTPARITY_NAME=" mine ")
    assert len(github.comments) == 151 and "## mine" in github.comments[-1]["body"]


@pytest.mark.parametrize("status, says", [(403, "pull-requests: write"), (500, "GitHub answered 500")])
def test_without_permission_the_job_goes_on(job, github, status, says):
    github.status = status
    out = job("act_ref.py:f act_impl.py:f --no-bench")
    assert "::notice" in out and says in out and "### ✅" in (job.folder / "summary.md").read_text(encoding="utf-8")


def test_no_network(job):
    assert "::notice" in job("act_ref.py:f act_impl.py:f --no-bench", GITHUB_API_URL="http://127.0.0.1:1")


def test_no_comment_when_not_wanted(job, github, tmp_path):
    job("act_ref.py:f act_impl.py:f --no-bench", RUSTPARITY_COMMENT="false")
    (tmp_path / "push.json").write_text("{}")
    job("act_ref.py:f act_impl.py:f --no-bench", GITHUB_EVENT_PATH=str(tmp_path / "push.json"))
    job("act_ref.py:f act_impl.py:f --no-bench", GITHUB_EVENT_PATH="")
    assert not github.calls


def test_errors(job, github):
    out = job("scan act_ref.py no_such_module", code=2)
    assert "no_such_module" in out and "did not finish (exit code 2)" in github.comments[0]["body"]
    assert "args input is empty" in job("\n # nothing\n", code=2)
    assert job("f 'unclosed", code=1) == ""


def test_tested_code_sees_no_token_and_gives_no_orders(job):
    job("act_ref.py:token act_impl.py:token --no-bench -n 1")
    out = job("act_ref.py:print_command act_impl.py:print_command --no-bench -n 1")
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("::stop-commands::"))
    end = lines.index(f"::{lines[start].rsplit('::', 1)[1]}::")
    assert start < lines.index("::error::from the code") < end


def test_long_reports_are_shortened():
    run = load()
    details = "### ❌ a\n\n| t |\n\n<details>" + "x" * 50_000 + "</details>\n"
    body = run.comment_body("<!-- m -->", "", [details, "### ✅ b\n"], "link")
    assert details in body and "### ✅ b" in body  # both fit
    body = run.comment_body("<!-- m -->", "", [details, details.replace(" a", " longer"), "### ✅ b\n"], "link")
    assert details in body and "too long" in body and "### ❌ longer" in body and "### ✅ b" in body
    body = run.comment_body("<!-- m -->", "", ["### ❌ " + "y" * 70_000] * 900, "link")
    assert len(body) <= run.LIMIT


def test_commands():
    run = load()
    assert run.commands("scan a b \\\n  --time 3\nrustparity 'x y.py:f' m:f # note\n\n") == [
        ["scan", "a", "b", "--time", "3"], ["x y.py:f", "m:f"]]


def test_metadata():
    yaml = pytest.importorskip("yaml")
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    assert action["runs"]["using"] == "composite" and len(action["description"]) <= 125
    for step in action["runs"]["steps"]:
        assert "${{" not in step["run"]  # inputs reach the script as environment variables only
        for value in step.get("env", {}).values():
            if "inputs." in value:
                assert value.split("inputs.")[1].split("}")[0].strip() in action["inputs"]
