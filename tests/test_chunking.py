from transcribe_mcp.chunking import (
    choose,
    looks_looped,
    offsets_to_segments,
    plan_chunks,
    speech_seconds,
    too_few_words,
)


def _contiguous(chunks, duration):
    assert chunks[0][0] == 0.0
    assert chunks[-1][1] == duration
    for (a, b), (c, d) in zip(chunks, chunks[1:]):
        assert b == c
    for s, e in chunks:
        assert e > s


def test_plan_chunks_covers_everything_and_cuts_in_silence():
    # talk 0-10, silence 10-11, talk 11-25, silence 25-26, talk 26-50
    speech = [(0.0, 10.0), (11.0, 25.0), (26.0, 50.0)]
    chunks = plan_chunks(speech, 50.0, max_len=28.0)
    _contiguous(chunks, 50.0)
    assert all(e - s <= 28.0 for s, e in chunks)
    assert chunks[0] == (0.0, 25.5)  # the latest silence within 28 s, at its midpoint


def test_plan_chunks_hard_cut_when_no_silence():
    chunks = plan_chunks([(0.0, 70.0)], 70.0, max_len=28.0)
    _contiguous(chunks, 70.0)
    assert all(e - s <= 28.0 for s, e in chunks)


def test_plan_chunks_short_and_empty_audio():
    assert plan_chunks([(1.0, 5.0)], 12.0) == [(0.0, 12.0)]
    assert plan_chunks([], 0.0) == []
    _contiguous(plan_chunks([], 100.0), 100.0)  # all silence is still covered


def test_speech_seconds_clips_to_window():
    assert speech_seconds([(0.0, 10.0), (20.0, 30.0)], 5.0, 25.0) == 10.0


def test_looks_looped():
    assert looks_looped("hopefully " * 30)
    assert looks_looped("we need it, we need it, we need it, we need it, we need it")
    assert not looks_looped("So the the eigenvector of A is, um, there's two of them, right?")
    assert not looks_looped("")


def test_too_few_words():
    assert too_few_words("That'd be awesome.", speech_s=15.0)
    assert not too_few_words("That'd be awesome.", speech_s=2.0)  # short speech: no judgement
    assert not too_few_words("word " * 20, speech_s=15.0)


def test_offsets_to_segments_shift_and_clip():
    offs = [
        {"text": " Hello there.", "timestamp": (0.0, 2.5)},
        {"text": " Last bit", "timestamp": (2.5, None)},  # Whisper leaves the last end open
        {"text": " ", "timestamp": (3.0, 4.0)},  # blank: dropped
        {"text": " Too far", "timestamp": (40.0, 45.0)},  # beyond the chunk: clipped
    ]
    segs = offsets_to_segments(offs, "ignored", 100.0, 125.0)
    assert [(s.start, s.end, s.text) for s in segs] == [
        (100.0, 102.5, "Hello there."),
        (102.5, 125.0, "Last bit"),
        (125.0, 125.0, "Too far"),
    ]


def test_offsets_to_segments_falls_back_to_whole_text():
    segs = offsets_to_segments([], " Some words.", 10.0, 20.0)
    assert [(s.start, s.end, s.text) for s in segs] == [(10.0, 20.0, "Some words.")]
    assert offsets_to_segments([], "  ", 10.0, 20.0) == []


def test_choose_prefers_clean_then_most_words():
    looped = "hopefully " * 30
    assert choose([looped, "a b c", "a b c d e"]) == "a b c d e"
    assert choose([looped]) == looped  # nothing clean: keep the best we have
    assert choose(["", "x"]) == "x"


def test_pick_keeps_first_unless_another_has_clearly_more_words():
    from transcribe_mcp.chunking import pick

    first = "the eigen vector is two"
    assert pick([first, "the eigenvector is is two"]) == first  # 1 more word: keep the hinted first
    longer = "the eigen vector is two did you go get money out of the ATM"
    assert pick([first, longer]) == longer  # the first dropped a phrase
    assert pick(["hopefully " * 30, "a b c"]) == "a b c"  # first loops
    assert pick(["hopefully " * 30]) == "hopefully " * 30  # nothing clean: keep what we have


def test_merge_insertions_adds_phrases_only_the_other_decode_heard():
    from transcribe_mcp.chunking import merge_insertions
    from transcribe_mcp.models import Segment

    segs = [Segment(0, 3, "It felt pretty real."), Segment(3, 6, "I don't know. I mean, it felt that way.")]
    other = "It felt pretty real. I don't know. Did you go get money out of the ATM? I mean, it felt that way."
    out, n = merge_insertions(segs, other)
    assert n == 1
    assert [s.text for s in out] == [
        "It felt pretty real.",
        "I don't know. Did you go get money out of the ATM? I mean, it felt that way.",
    ]
    assert [(s.start, s.end) for s in out] == [(0, 3), (3, 6)]


def test_merge_insertions_ignores_short_and_different_wording():
    from transcribe_mcp.chunking import merge_insertions
    from transcribe_mcp.models import Segment

    segs = [Segment(0, 5, "Or you can have it off-grid like people that generate this.")]
    # different wording (a replacement, not an insertion) and a 2-word extra: both left alone
    other = "Or you can have it off-grid. People have generators, you know."
    out, n = merge_insertions(segs, other)
    assert n == 0 and out[0].text == segs[0].text


def test_merge_insertions_at_start_and_no_duplicate_repeats():
    from transcribe_mcp.chunking import merge_insertions
    from transcribe_mcp.models import Segment

    out, n = merge_insertions([Segment(0, 2, "and that is the end.")], "So here we go, and that is the end.")
    assert n == 1 and out[0].text == "So here we go, and that is the end."
    # the other decode repeated a phrase the first already has right there: not added again
    out, n = merge_insertions([Segment(0, 2, "it felt pretty real. like")],
                              "it felt pretty real. it felt pretty real. like")
    assert n == 0
    assert merge_insertions([], "anything at all here") == ([], 0)


def test_offsets_to_segments_keeps_words_after_the_last_timestamp():
    offs = [{"text": " Hello there.", "timestamp": (0.0, 2.5)}]
    segs = offsets_to_segments(offs, " Hello there. And one more thing", 100.0, 110.0)
    assert [(s.start, s.end, s.text) for s in segs] == [
        (100.0, 102.5, "Hello there."),
        (102.5, 110.0, "And one more thing"),
    ]
