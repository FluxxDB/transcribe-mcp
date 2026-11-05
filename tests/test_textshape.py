import random

from transcribe_mcp.models import Segment
from transcribe_mcp.textshape import fmt_ts, gap_marker, split_parts, to_paragraphs


def test_fmt_ts():
    assert fmt_ts(75) == "1:15"
    assert fmt_ts(3725) == "1:02:05"
    assert fmt_ts(0) == "0:00"
    assert fmt_ts(59.9) == "0:59"


def test_gap_marker():
    assert gap_marker(751, 760) == "[unclear 12:31–12:40]"


def test_paragraph_break_on_pause():
    segs = [Segment(0, 2, "One two."), Segment(2.2, 4, "Three."), Segment(7, 9, "Four.")]
    assert to_paragraphs(segs) == ["One two. Three.", "Four."]


def test_paragraph_break_after_max_words():
    segs = [Segment(i, i + 1, "w " * 10) for i in range(40)]  # 400 words, no pauses
    paras = to_paragraphs(segs, max_words=150)
    assert len(paras) >= 3
    assert all(len(p.split()) <= 160 for p in paras)
    assert sum(len(p.split()) for p in paras) == 400


def test_gap_segment_becomes_marker_in_flow():
    segs = [Segment(0, 5, "Before."), Segment(5, 20, "", "gap"), Segment(20, 22, "After.")]
    text = " ".join(to_paragraphs(segs))
    assert "Before." in text and "After." in text
    assert "[unclear 0:05–0:20]" in text
    assert text.index("Before.") < text.index("[unclear") < text.index("After.")


def _words(text):
    return text.split()


def test_split_parts_three_hours_no_loss_no_dup():
    rnd = random.Random(1)
    segs, t = [], 0.0
    for i in range(2000):
        n = rnd.randint(3, 25)
        text = " ".join(f"w{i}_{j}" for j in range(n)) + "."
        gap = rnd.choice([0.1, 0.3, 2.5])
        segs.append(Segment(t, t + 5, text))
        t += 5 + gap
    paras = to_paragraphs(segs)
    parts = split_parts(paras, 25000)
    assert len(parts) > 1
    assert all(len(p) <= 25000 for p in parts)
    all_words = [w for s in segs for w in s.text.split()]
    assert [w for p in parts for w in _words(p)] == all_words


def test_split_oversized_paragraph():
    para = " ".join(f"word{i}." if i % 7 == 0 else f"word{i}" for i in range(3000))
    parts = split_parts([para], 1000)
    assert all(len(p) <= 1000 for p in parts)
    assert [w for p in parts for w in p.split()] == para.split()
