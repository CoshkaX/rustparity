"""Regression tests for problems found by running rustparity on real ports (jellyfish, orjson, rtoml)."""

import types

from rustparity import cases_from_signature, check, scan


def strict_parse(s: str) -> int:
    return int(s)  # random strings are almost never integers: nearly every case raises in both


def test_warning_when_almost_every_case_raised_in_both():
    report = check(strict_parse, strict_parse, n=200, bench=False)
    assert report.ok
    assert any("cases returned a value" in w for w in report.warnings)


def test_no_warning_when_enough_cases_return_values():
    def length(s: str) -> int:
        return len(s)

    assert check(length, length, n=200, bench=False).warnings == []


def test_scan_shows_warnings_of_passing_functions():
    ref = types.ModuleType("ref_w054")
    impl = types.ModuleType("impl_w054")
    exec("def parse(s: str) -> int:\n    return int(s)\n", ref.__dict__)
    exec("def parse(s):\n    return int(s)\n", impl.__dict__)
    report = scan(ref, impl, n=200, bench=False)
    assert report.ok
    assert "WARNING (parse): only" in str(report)
    assert "⚠️ `parse`" in report.to_markdown()


def test_identical_exception_mismatches_are_listed_once():
    class TomlParsingError(Exception):
        pass

    # like rtoml vs tomllib: "" is valid, so failing inputs shrink to different one-character strings
    def ref(s: str) -> int:
        if s:
            raise ValueError("bad")
        return 0

    def impl(s: str) -> int:
        if s:
            raise TomlParsingError("bad")
        return 0

    report = check(ref, impl, n=100, bench=False)
    assert report.n_mismatches > 50
    assert len(report.mismatches) == 1


def test_value_mismatches_are_still_listed_separately():
    def ref(x: int) -> int:
        return x

    def impl(x: int) -> int:
        return x + 1

    r = check(ref, impl, n=100, bench=False, shrink=False, group_mismatches=False)
    assert len(r.mismatches) == 5
    # grouped (the default): one entry, the other failing inputs counted under it
    r = check(ref, impl, n=100, bench=False, shrink=False)
    assert len(r.mismatches) == 1 and r.n_mismatches == 100
    distinct = {repr(c) for c in cases_from_signature(ref, 100, 0)}
    assert r.mismatches[0].similar == len(distinct) - 1
    assert "more failing inputs with the same kind of difference" in str(r)


def test_scan_table_fits_long_function_names():
    ref = types.ModuleType("ref_l054")
    impl = types.ModuleType("impl_l054")
    src = "def damerau_levenshtein_distance(s1: str, s2: str) -> int:\n    return len(s1) + len(s2)\n"
    exec(src, ref.__dict__)
    exec(src, impl.__dict__)
    lines = str(scan(ref, impl, n=10, bench=False)).splitlines()
    header, row = lines[1], lines[2]
    assert header.index("status") == row.index("pass")
