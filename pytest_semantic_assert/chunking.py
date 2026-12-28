"""Token-aware text chunking utilities for long LLM and agent outputs."""

import re

# Sentence boundary regex that keeps punctuation attached to its sentence.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")

# Typical English wordpiece ratio (~1.3 tokens per whitespace-delimited word).
_TOKENS_PER_WORD_ESTIMATE = 1.3


def estimate_tokens(text: str) -> int:
    """Estimate token count for a piece of text without requiring a tokenizer.

    Args:
        text: Input text.

    Returns:
        Estimated wordpiece/BPE token count.
    """
    words = text.split()
    if not words:
        return 0
    return max(len(words), int(round(len(words) * _TOKENS_PER_WORD_ESTIMATE)))


def exceeds_token_window(text: str, max_tokens: int = 256) -> bool:
    """Check whether text is likely to exceed an embedding model's token window.

    Args:
        text: Input text.
        max_tokens: Maximum sequence length of the model (256 for all-MiniLM-L6-v2).

    Returns:
        True if the estimated token count exceeds `max_tokens`.
    """
    return estimate_tokens(text) > max_tokens


def chunk_text(
    text: str,
    max_words: int = 180,
    overlap_words: int = 35,
) -> list[str]:
    """Split long text into overlapping sentence-aware chunks.

    Preserves sentence boundaries where possible so semantic meaning is not
    severed mid-thought, and falls back to sliding word windows for very long
    unpunctuated passages.

    Args:
        text: Input text to split.
        max_words: Maximum whitespace-delimited words per chunk (default 180 ≈ 235 tokens).
        overlap_words: Overlap in words between consecutive chunks.

    Returns:
        Non-empty list of stripped text chunks.

    Raises:
        ValueError: If `max_words <= 0` or `overlap_words < 0` or `overlap_words >= max_words`.
    """
    if max_words <= 0:
        raise ValueError(f"max_words must be positive, got: {max_words}")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError(
            f"overlap_words must satisfy 0 <= overlap_words < max_words "
            f"(got overlap={overlap_words}, max_words={max_words})"
        )

    cleaned = text.strip()
    if not cleaned:
        return []

    words = cleaned.split()
    if len(words) <= max_words:
        return [cleaned]

    # Split into sentence-like segments first.
    raw_segments = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(cleaned) if seg.strip()]

    # Break any individual segment that itself exceeds max_words into sliding word windows.
    units: list[str] = []
    step = max_words - overlap_words
    for seg in raw_segments:
        seg_words = seg.split()
        if len(seg_words) <= max_words:
            units.append(seg)
        else:
            for start in range(0, len(seg_words), step):
                window = " ".join(seg_words[start : start + max_words])
                if window:
                    units.append(window)
                if start + max_words >= len(seg_words):
                    break

    # Pack sentence units into chunks up to max_words with overlap tail.
    chunks: list[str] = []
    current_units: list[str] = []
    current_word_count = 0

    for unit in units:
        unit_words = len(unit.split())
        if current_units and current_word_count + unit_words > max_words:
            chunks.append(" ".join(current_units))

            # Build overlap tail from the end of current_units
            overlap_tail: list[str] = []
            tail_words = 0
            if overlap_words > 0:
                for prev in reversed(current_units):
                    prev_words = len(prev.split())
                    if tail_words + prev_words <= overlap_words:
                        overlap_tail.insert(0, prev)
                        tail_words += prev_words
                    else:
                        break
            current_units = overlap_tail
            current_word_count = tail_words

        current_units.append(unit)
        current_word_count += unit_words

    if current_units:
        final_chunk = " ".join(current_units)
        if not chunks or chunks[-1] != final_chunk:
            chunks.append(final_chunk)

    return chunks
