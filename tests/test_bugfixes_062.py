"""Fixes in 0.6.2."""

import xml.dom.minidom

import pytest

from rustparity import check, scale


def test_failing_text_results_are_shrunk():
    # the text that differs used to be part of what shrinking had to keep, so a result that is
    # wrong all over (here: not upper-cased) was never shrunk
    def ref(s: str) -> str:
        return s.upper()

    def impl(s: str) -> str:
        return s if "!" in s else s.upper()

    r = check(ref, impl, ["hello world! this is long"])
    assert not r.ok
    small = r.mismatches[0].case.args[0]
    assert "!" in small and len(small) <= 2, small


def test_shrinking_still_keeps_the_kind_of_text_change():
    # a missing final newline must not shrink into another kind of text difference
    def ref(xs: list[int]) -> str:
        return "<p>" + ",".join(map(str, xs)) + "</p>"

    def impl(xs: list[int]) -> str:
        out = ref(xs)
        if len(xs) > 3:
            return out + "\n"
        if len(xs) == 2:
            return out.replace("<p>", "<P>")
        return out

    r = check(ref, impl, [[1, 2, 3, 4, 5, 6]])
    assert r.mismatches[0].case.args[0] != [0, 0] and len(r.mismatches[0].case.args[0]) == 4


def test_svg_is_valid_with_quotes_and_brackets_in_names():
    def ref(xs: list[int]) -> int:
        return sum(xs)

    ref.__qualname__ = 'f.<locals>.a"b&c'
    svg = scale(ref, sum, sizes=[5, 50], make_input=lambda n: list(range(n))).to_svg()
    xml.dom.minidom.parseString(svg)


def test_scale_sizes_must_be_integers():
    with pytest.raises(TypeError, match="sizes must be integers"):
        scale(sum, sum, sizes=[1.5, 3], make_input=lambda n: list(range(int(n))))


def test_quoted_type_aliases_in_stubs(tmp_path):
    from rustparity._stubs import stub_params

    stub = tmp_path / "m.pyi"
    stub.write_text('from typing import TypeAlias\n__version__ = "1.0-beta"\n'
                    'Number: TypeAlias = "int | float"\nNested: TypeAlias = "list[Number]"\n'
                    "def f(x: Number, y: Nested) -> int: ...\n")

    def f(x, y):
        return 0

    hints = [p.hint for p in stub_params(f, stub)[1]]
    assert hints == [int | float, list[int | float]]
    assert check(f, f, stub=stub, n=10).n_cases == 10


def test_the_same_text_change_after_different_words_is_one_group():
    # markdown-it-pyrs: a newline added at the end of a code block was listed once per word in it
    def ref(words: list[str]) -> str:
        return "<pre><code>" + " ".join(words) + "</code></pre>"

    def impl(words: list[str]) -> str:
        return "<pre><code>" + " ".join(words) + "\n</code></pre>"

    r = check(ref, impl, [["alpha"], ["beta"], ["gamma", "delta"], ["x"]], shrink=False)
    assert len(r.mismatches) == 1 and r.mismatches[0].similar == 3


def test_byte_and_text_streams_compare_by_contents_and_position():
    # their only public field is `closed`, so two different streams used to compare equal
    import io

    from rustparity.compare import Tolerance, compare

    assert compare(io.BytesIO(b"ab"), io.BytesIO(b"ab"), Tolerance()) is None
    assert ".getvalue()" in compare(io.BytesIO(b"a"), io.BytesIO(b"b"), Tolerance()).path
    moved = io.BytesIO(b"ab")
    moved.read(1)
    assert compare(io.BytesIO(b"ab"), moved, Tolerance()).path == "$.tell()"
    assert compare(io.StringIO("é"), io.StringIO("é"), Tolerance()) is None


def test_objects_without_visible_state_are_reported_with_a_reason():
    import zlib

    from rustparity.compare import Tolerance, compare

    class Marker:
        pass

    for e, a in ((zlib.compressobj(), zlib.compressobj()), (Marker(), Marker())):
        assert "can't be compared" in compare(e, a, Tolerance()).reason
    assert "can't be compared" in compare(lambda: 1, lambda: 2, Tolerance()).reason
    assert compare(len, len, Tolerance()) is None
