"""What the GitHub Action (../action.yml) runs: the rustparity commands of its ``args`` input, then
one comment on the pull request with all their reports. Uses only the standard library."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

LIMIT = 60_000  # GitHub refuses comments of more than 65,536 characters
# not `-m rustparity`: that would import modules of the working folder in place of the standard library's
START = "import sys; del sys.path[0]; from rustparity.cli import main; sys.exit(main(sys.argv[1:]))"


def commands(text: str) -> list[list[str]]:
    """One command per line; empty lines and # comments are skipped, a trailing \\ joins lines."""
    out = []
    for line in text.replace("\\\r\n", " ").replace("\\\n", " ").splitlines():
        try:
            words = shlex.split(line, comments=True)
        except ValueError as exc:
            raise SystemExit(f"::error title=rustparity::cannot read the args input ({exc}): {line}") from None
        if words[:1] == ["rustparity"]:
            words = words[1:]
        if words:
            out.append(words)
    return out


def run(words: list[str], folder: str) -> tuple[int, str]:
    """Run one command. Its text output goes to the job log; returns the exit code and the Markdown report."""
    summary = Path(folder, f"{uuid.uuid4().hex}.md")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUSTPARITY_")}  # the token is not its business
    env["GITHUB_STEP_SUMMARY"] = str(summary)  # rustparity writes its Markdown report there
    env.setdefault("PYTHONIOENCODING", "utf-8")  # the log shows UTF-8, also on Windows
    title = shlex.join(["rustparity", *words])
    print(f"::group::{title}")
    pause = uuid.uuid4().hex  # the output of tested code must not be read as commands to the runner
    print(f"::stop-commands::{pause}", flush=True)
    done = subprocess.run([sys.executable, "-c", START, *words], env=env, stderr=subprocess.PIPE)
    errors = done.stderr.decode("utf-8", "replace")
    print(errors, end="" if errors.endswith("\n") or not errors else "\n")
    print(f"::{pause}::")
    print("::endgroup::", flush=True)
    report = summary.read_text(encoding="utf-8") if summary.is_file() else ""
    if not report and done.returncode:
        last = "\n".join(errors.strip().splitlines()[-15:]) or "(no message)"
        # a negative code: killed by a signal (-11: the compiled code crashed)
        fence = "`" * max(3, _longest_run(last, "`") + 1)
        report = f"### ❌ `{title.replace('`', chr(39))}` did not finish (exit code {done.returncode})\n\n{fence}\n{last}\n{fence}\n"
    return done.returncode, report


def _longest_run(text: str, char: str) -> int:
    longest = current = 0
    for c in text:
        current = current + 1 if c == char else 0
        longest = max(longest, current)
    return longest


def comment_body(marker: str, name: str, reports: list[str], link: str) -> str:
    """The comment: every report as long as it fits, or its table, or a line that points to the run."""
    head = f"{marker}\n## {name or 'rustparity'}\n\n"
    tail = f"\n<sub>[Full report]({link})</sub>\n"
    room = LIMIT - len(head) - len(tail)
    # each report with its shorter forms; the longest is shortened until all fit
    forms = [[report, report.split("<details>")[0] + "(The failing inputs are too long for a comment.)\n",
              report.split("\n")[0][:300] + "\n\n(This report is too long for a comment.)\n"] for report in reports]
    while sum(len(f[0]) + 1 for f in forms) > room:
        longest = max((f for f in forms if len(f) > 1), key=lambda f: len(f[0]), default=None)
        if longest is None:
            del forms[-1]
        else:
            del longest[0]
    return head + "".join(f[0] + "\n" for f in forms) + tail


class GitHub:
    def __init__(self, token: str):
        self.token = token
        self.url = f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{os.environ['GITHUB_REPOSITORY']}"

    def __call__(self, method: str, path: str, data: Any = None) -> Any:
        request = urllib.request.Request(
            self.url + path, method=method, data=None if data is None else json.dumps(data).encode(),
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json", "User-Agent": "rustparity-action"})
        with urllib.request.urlopen(request, timeout=30) as answer:
            return json.load(answer)

    def write_comment(self, number: int, marker: str, body: str) -> None:
        """Update the comment of an earlier run, or add one."""
        for page in range(1, 31):
            comments = self("GET", f"/issues/{number}/comments?per_page=100&page={page}")
            for c in comments:
                # only the workflow's own: anyone can write the marker into a comment
                if (c.get("body") or "").startswith(marker) and (c.get("user") or {}).get("login") == "github-actions[bot]":
                    self("PATCH", f"/issues/comments/{c['id']}", {"body": body})
                    return
            if len(comments) < 100:
                break
        self("POST", f"/issues/{number}/comments", {"body": body})


def pull_request() -> int | None:
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        return int(event["pull_request"]["number"])
    except (KeyError, OSError, TypeError, ValueError):
        return None  # a push, a schedule, ...


def main() -> int:
    for stream in (sys.stdout, sys.stderr):  # on Windows the log would be cp1252
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")  # type: ignore[union-attr]
    env = os.environ
    todo = commands(env.get("RUSTPARITY_ARGS", ""))
    if not todo:
        print("::error title=rustparity::the args input is empty; try: scan REF_MODULE IMPL_MODULE")
        return 2
    folder = tempfile.mkdtemp(prefix="rustparity-", dir=env.get("RUNNER_TEMP") or None)
    results = [run(words, folder) for words in todo]
    reports = [report for _, report in results if report]
    text = "\n".join(reports)

    full = Path(folder, "report.md")
    full.write_text(text, encoding="utf-8")
    for variable, line in (("GITHUB_STEP_SUMMARY", text + "\n"), ("GITHUB_OUTPUT", f"report={full}\n")):
        if env.get(variable):
            with open(env[variable], "a", encoding="utf-8") as fh:
                fh.write(line)

    number = pull_request()
    if number is not None and reports and env.get("RUSTPARITY_COMMENT", "true").strip().lower() == "true":
        name = " ".join(env.get("RUSTPARITY_NAME", "").split())
        key = name or f"{env.get('GITHUB_WORKFLOW', '')}/{env.get('GITHUB_JOB', '')}"
        marker = f"<!-- rustparity-report: {key.replace('--', '- -')} -->"
        link = "/".join([env.get("GITHUB_SERVER_URL", "https://github.com"), env.get("GITHUB_REPOSITORY", ""),
                         "actions/runs", env.get("GITHUB_RUN_ID", "")])
        try:
            GitHub(env.get("RUSTPARITY_TOKEN", "")).write_comment(number, marker, comment_body(marker, name, reports, link))
        except urllib.error.HTTPError as exc:
            why = ("the token may not write comments: add `permissions: pull-requests: write` to the job "
                   "(pull requests from forks never may)" if exc.code in (401, 403, 404) else f"GitHub answered {exc.code}")
            print(f"::notice title=rustparity::no comment on the pull request, {why}. The report is on the summary page.")
        except (OSError, ValueError, KeyError) as exc:  # no network, an odd answer: not a parity failure
            print(f"::notice title=rustparity::no comment on the pull request ({type(exc).__name__}: {exc})")

    codes = [code for code, _ in results]
    failed = sum(code != 0 for code in codes)
    if failed:
        print(f"::error title=rustparity::{failed} of {len(codes)} commands failed" if len(codes) > 1
              else "::error title=rustparity::" + ("the comparison could not run" if codes[0] != 1 else "a difference was found"))
    return next((code for code in codes if code not in (0, 1)), max(codes))


if __name__ == "__main__":
    sys.exit(main())
