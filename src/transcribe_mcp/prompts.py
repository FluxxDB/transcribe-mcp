"""Everything Claude reads: server instructions, tool descriptions, reminders.

Also builds the Whisper prompt (hint terms from the slides).
"""

from __future__ import annotations

# Fillers in the prompt nudge Whisper to keep "um"/"uh" and repeats.
_LEAD_IN = "Um, so, uh, the the lecture today, um, covers"
_MAX_PROMPT_CHARS = 800


def build_prompt(hint_terms: list[str] | None) -> str:
    terms: list[str] = []
    seen: set[str] = set()
    length = len(_LEAD_IN)
    for t in hint_terms or []:
        t = " ".join(str(t).split())
        if not t or t.lower() in seen:
            continue
        if length + len(t) + 2 > _MAX_PROMPT_CHARS:
            break
        terms.append(t)
        seen.add(t.lower())
        length += len(t) + 2
    return f"{_LEAD_IN} {', '.join(terms)}." if terms else f"{_LEAD_IN}, uh, this."
