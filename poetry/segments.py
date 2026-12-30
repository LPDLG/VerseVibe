"""Split a poem into five segments for the text encoder."""

import re

import numpy as np


def split_poem_lines(text):
    pieces = re.split(r"[。！？!?；;]\s*|\n+", str(text).strip())
    lines = [p.strip() for p in pieces if p.strip()]
    return lines or [str(text).strip()]


def make_five_segments(lines):
    """Map any number of poem lines to exactly five text segments."""
    n = len(lines)
    segments = []
    for idx in range(5):
        start = int(np.floor(idx * n / 5.0))
        end = int(np.floor((idx + 1) * n / 5.0))
        if end > start:
            group = lines[start:end]
        else:
            # If the poem has fewer than five lines, duplicate the nearest line.
            nearest = min(int(np.floor((idx + 0.5) * n / 5.0)), n - 1)
            group = [lines[nearest]]
        segments.append("。".join(group))
    return segments
