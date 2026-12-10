"""Width-aware console display for the monitored-chain runner."""
import os
import sys
import time
import unicodedata

from benchmark import Progress as BaseProgress, duration


# The experiment and its saved fits are identical across this console-only change.
LEGACY_RESULT_KEYS = {"21ce55c4dc": "fc28335802"}


def clip(text, limit):
    """Return printable text and the occupied terminal columns."""
    columns = 0
    for i, char in enumerate(text):
        width = 0 if unicodedata.combining(char) else 1 + (unicodedata.east_asian_width(char) in ("W", "F"))
        if columns + width > limit:
            return text[:i], columns
        columns += width
    return text, columns


class Progress(BaseProgress):
    def __init__(self, done, total):
        super().__init__(done, total)
        self.last_width = 0

    def show(self, label, fraction=0, final=False):
        if not self.tty:
            return super().show(label, fraction, final)
        now = time.perf_counter()
        if not final and now - self.last < .45:
            return
        self.last = now
        try:
            columns = os.get_terminal_size(sys.stderr.fileno()).columns
        except (ValueError, OSError):
            columns = 40
        # The very last column can trigger an automatic line wrap in PowerShell.
        available = max(0, columns - 1)
        elapsed = now - self.start
        advanced = self.done - self.start_done + fraction
        remaining = max(0, self.total - self.done - fraction)
        eta = "--:--:--"
        if remaining == 0:
            eta = duration(0)
        elif advanced > 0:
            eta = duration(elapsed * remaining / advanced)

        counter = f"{self.done}/{self.total}"
        label = " ".join("".join(c if c.isprintable() else " " for c in label).split())
        suffix = f" | elapsed {duration(elapsed)} | ETA {eta}"
        if available < 64:
            suffix = f" | {duration(elapsed)} ~{eta}"
        if available < len(counter) + len(suffix) + 10:
            suffix = ""
        prefix = counter + " "
        if available >= 64:
            filled = min(10, int(10 * (self.done + fraction) / max(1, self.total)))
            prefix = f"[{'#' * filled}{'-' * (10-filled)}] {prefix}"
        stage, _ = clip(label, max(0, available - len(prefix) - len(suffix)))
        line, used = clip(prefix + stage + suffix, available)
        erase = " " * max(0, min(self.last_width, available) - used)
        sys.stderr.write("\r" + line + erase + ("\n" if final else "\r"))
        sys.stderr.flush()
        self.last_width = used
