import textwrap


def test_parity_test_and_fixture(pytester):
    pytester.makepyfile(mods=textwrap.dedent('''
        from typing import List
        def ref(xs: List[int]) -> int: return sum(xs)
        def good(xs: List[int]) -> int: return sum(sorted(xs))
        def bad(xs: List[int]) -> int: return sum(abs(x) for x in xs)
    '''))
    pytester.makepyfile(test_it=textwrap.dedent('''
        import mods
        from rustparity import parity_test

        test_good = parity_test(mods.ref, mods.good)
        test_bad = parity_test(mods.ref, mods.bad)

        def test_fixture(parity):
            r = parity.check(mods.ref, mods.good)
            assert r.n_cases == 7   # from --rustparity-n

        def test_fixture_fails(parity):
            parity.check(mods.ref, mods.bad)
    '''))
    result = pytester.runpytest("--rustparity-n", "7", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=2, failed=2)
    assert "[FAIL]" in result.stdout.str()


def test_parity_tests_parametrized(pytester):
    pytester.makepyfile(refm=textwrap.dedent('''
        from typing import List
        def total(xs: List[int]) -> int: return sum(xs)
        def double(x: int) -> int: return 2 * x
        def nohints(x): return x
    '''))
    pytester.makepyfile(implm=textwrap.dedent('''
        def total(xs): return sum(abs(x) for x in xs)
        def double(x): return x + x
        def nohints(x): return x
    '''))
    pytester.makepyfile(test_mod=textwrap.dedent('''
        import refm, implm
        from rustparity import parity_tests
        test_ext = parity_tests(refm, implm)
    '''))
    result = pytester.runpytest("-v", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=1, failed=1, skipped=1)
    out = result.stdout.str()
    assert "test_ext[double] PASSED" in out and "test_ext[total] FAILED" in out and "test_ext[nohints] SKIPPED" in out


def test_options_listed_in_help(pytester):
    result = pytester.runpytest("--help")
    result.stdout.fnmatch_lines(["*--rustparity-n*", "*--rustparity-seed*"])
