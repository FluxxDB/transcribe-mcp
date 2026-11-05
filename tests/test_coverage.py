from transcribe_mcp.coverage import find_loops, find_uncovered, merge_fill
from transcribe_mcp.models import Segment


def test_uncovered_speech_found():
    speech = [(0.0, 100.0)]
    segs = [Segment(0, 40, "a b c"), Segment(60, 100, "d e f")]
    gaps = find_uncovered(speech, segs, min_gap_s=8.0, slack_s=1.0)
    assert len(gaps) == 1
    s, e = gaps[0]
    assert 40 <= s <= 42 and 58 <= e <= 60


def test_short_hole_ignored():
    speech = [(0.0, 100.0)]
    segs = [Segment(0, 50, "a"), Segment(55, 100, "b")]
    assert find_uncovered(speech, segs, min_gap_s=8.0) == []


def test_silence_without_text_is_fine():
    speech = [(0.0, 30.0), (70.0, 100.0)]
    segs = [Segment(0, 30, "a"), Segment(70, 100, "b")]
    assert find_uncovered(speech, segs) == []


def test_gap_segments_do_not_count_as_coverage():
    speech = [(0.0, 100.0)]
    segs = [Segment(0, 40, "a"), Segment(40, 60, "", "gap"), Segment(60, 100, "b")]
    assert len(find_uncovered(speech, segs)) == 1


def test_loop_detected():
    text = " ".join(["and then we"] * 10)
    segs = [Segment(0, 10, "Fine start."), Segment(10, 40, text), Segment(40, 50, "Fine end.")]
    loops = find_loops(segs)
    assert loops and loops[0][0] <= 10 and loops[0][1] >= 40


def test_normal_text_no_loop():
    segs = [Segment(i * 5, i * 5 + 5, f"Sentence number {i} talks about topic {i * 3}.") for i in range(50)]
    assert find_loops(segs) == []


def test_merge_fill_empty_inserts_gap():
    segs = [Segment(0, 10, "a"), Segment(10, 20, "loop loop"), Segment(20, 30, "c")]
    out = merge_fill(segs, (10, 20), [])
    assert [s.text for s in out] == ["a", "", "c"]
    assert out[1].kind == "gap" and (out[1].start, out[1].end) == (10, 20)


def test_merge_fill_replaces_and_orders():
    segs = [Segment(0, 10, "a"), Segment(30, 40, "d")]
    out = merge_fill(segs, (12, 28), [Segment(12, 20, "b"), Segment(20, 28, "c")])
    assert [s.text for s in out] == ["a", "b", "c", "d"]


def test_merge_fill_keeps_gap_segments_from_the_fill():
    from transcribe_mcp.coverage import merge_fill

    out = merge_fill([Segment(0, 10, "a b c")], (10, 40),
                     [Segment(10, 20, "plenty of words here"), Segment(20, 40, "", "gap")])
    assert [s.kind for s in out] == ["speech", "speech", "gap"]


def test_widen_covers_segments_the_window_cuts_through():
    from transcribe_mcp.coverage import widen

    segs = [Segment(5, 12, "alpha beta gamma delta"), Segment(11.5, 18, "loop loop loop"), Segment(30, 40, "x")]
    assert widen((11.5, 18), segs) == (5, 18)
    assert widen((20, 25), segs) == (20, 25)
