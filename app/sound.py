"""The sound played on this PC when the runs are done (Settings: Play a sound when a run is done).

Standard library only: two short bell notes made here and played by Windows (winsound), so it is
heard also when the page is closed or behind other windows. "done" rises, "failed" falls lower.
"""
from __future__ import annotations

import functools
import io
import math
import struct
import threading
import wave

RATE = 22050
NOTES = {"done": (659.26, 987.77), "failed": (392.00, 293.66)}  # E5 B5, G4 D4


@functools.lru_cache
def _wav(kind: str, gap: float = 0.17, ring: float = 0.9) -> bytes:
    """The notes of kind, each starting gap seconds after the one before and fading out over ring seconds."""
    freqs = NOTES[kind]
    n = int(RATE * (gap * (len(freqs) - 1) + ring))
    out = [0.0] * n
    for k, f in enumerate(freqs):
        start = int(RATE * gap * k)
        for i in range(start, n):
            t = (i - start) / RATE
            env = min(1.0, t / 0.008) * math.exp(-5.5 * t)  # a short rise (no click), then the fade
            out[i] += env * (math.sin(2 * math.pi * f * t) + 0.25 * math.sin(4 * math.pi * f * t))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(struct.pack(f"<{n}h", *(int(9000 * x) for x in out)))
    return buf.getvalue()


def play(kind: str = "done", wait: bool = False) -> None:
    """Play the sound. wait: until it has played, and an error (no sound device) is raised; without
    it the sound plays in the background and an error is dropped."""
    import winsound  # Windows only, as the rest of the app

    data = _wav(kind)

    def go() -> None:
        try:
            winsound.PlaySound(data, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
        except RuntimeError:
            if wait:
                raise ValueError("Windows could not play the sound: is there a sound device?") from None

    if wait:
        go()
    else:
        threading.Thread(target=go, daemon=True).start()
