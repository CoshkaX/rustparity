"""The HTML page made from reports."""

import json
import re
from html.parser import HTMLParser

import pytest

from rustparity import api_diff, check, check_class, save_html, scale, scan
from rustparity._html import render
from rustparity.cli import main

REF = ("def same(x: int) -> int: return x\ndef wrong(x: str) -> str: return x\ndef bare(x): return x\n"
       "def gone(x: int) -> int: return x\n")
IMPL = "def same(x: int) -> int: return x\ndef wrong(x: str) -> str: return x + '<b>'\ndef bare(x): return x\n"


@pytest.fixture
def files(tmp_path, monkeypatch):
    (tmp_path / "ref_html.py").write_text(REF)
    (tmp_path / "impl_html.py").write_text(IMPL)
    monkeypatch.chdir(tmp_path)
    return "ref_html.py", "impl_html.py"


class _Balanced(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.open = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        if tag not in ("meta", "input", "html", "br"):
            self.open.append(tag)

    def handle_endtag(self, tag):
        if tag not in ("html", "circle", "line", "path", "rect", "polyline"):
            assert self.open.pop() == tag

    def handle_startendtag(self, tag, attrs):
        pass


def test_scan_page(files):
    text = render(scan(*files, n=30))
    assert "1 of 2 differs" in text and "1 match · 1 differ · 2 not compared" in text
    menu = re.findall(r"data-status=(\w+) data-name='(\w+)'>", text.split("</nav>")[0])
    assert menu == [("fail", "wrong"), ("pass", "same"), ("skipped", "bare"), ("skipped", "gone")]
    assert "<b>" not in text and "&lt;b&gt;" in text  # what the tested code returns is never markup
    assert "{{" not in text and not _Balanced(text).open


def test_all_kinds_of_reports_on_one_page(files, tmp_path):
    class Counter:
        def __init__(self, v: int):
            self.v = v

        def add(self, k: int) -> int:
            return self.v + k

    def total(xs: list[int]) -> int:
        return sum(xs)
    path = tmp_path / "new" / "report.html"
    save_html(path, scan(*files, n=5), check(len, len, inputs=[[1]]), check_class(Counter, Counter, n=5),
              scale(total, total, [1, 2], min_time=0.0001), api_diff(*files))
    text = path.read_text(encoding="utf-8")
    assert all(f"<h2>{g}</h2>" in text for g in ("Comparisons", "Speed by input size", "API")) and "<svg" in text
    assert "http" not in re.sub(r'https://github.com/CoshkaX/rustparity|http://www.w3.org/\d+/svg', "", text)


def test_verdicts():
    assert "Everything compared matches" in render(check(len, len, inputs=[[1]]))
    assert "Nothing was compared" in render()
    assert "Nothing was compared" in render(check(len, len, inputs=[]))  # a PASS of no cases
    assert len(render(check(len, lambda xs: 0, inputs=[[list(range(100_000))]], shrink=False))) < 60_000
    with pytest.raises(TypeError, match="save_html takes"):
        render("text")


def test_command_line(files, tmp_path, capsys):
    assert main(["scan", *files, "-n", "20", "--html", "out/r.html"]) == 1
    assert "[FAIL]" in capsys.readouterr().out and (tmp_path / "out" / "r.html").is_file()
    assert main(["api", "ref_html.py", "ref_html.py", "--html", "ref_html.py/r.html"]) == 2
    assert "cannot write the HTML report" in capsys.readouterr().err


def test_json_of_a_scan_has_the_failures(files):
    found = {f["name"]: f["report"] for f in json.loads(scan(*files, n=20).to_json())["functions"]}
    assert found["wrong"]["failures"]  # the report was null before


def test_pytest_option(pytester):
    pytester.makepyfile(test_it="""
        from rustparity import parity_test
        def a(x: int) -> int: return x
        def b(x: int) -> int: return x + 1
        def c(x: str) -> str: return x
        test_a = parity_test(a, b, n=5)
        def test_c(parity): parity.check(c, c, n=5)
        def test_class(parity): parity.check_class(dict, dict, init=[{}], methods=["copy"], n=2)
    """)
    result = pytester.runpytest("--rustparity-html", "out/r.html")
    result.stdout.fnmatch_lines(["*wrote out/r.html*"])
    assert "1 of 3 differs" in (pytester.path / "out" / "r.html").read_text(encoding="utf-8")
    result = pytester.runpytest("--rustparity-html", "none.html", "-k", "nothing")
    result.stdout.fnmatch_lines(["*no HTML report*"])
    assert not (pytester.path / "none.html").exists()
