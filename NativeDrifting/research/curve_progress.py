"""A single bounded progress line per stage, sparse text off terminal."""
import shutil
import sys
import time


def clock(sec):
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return (f"{h:d}:" if h else "")+f"{m:02d}:{s:02d}"


class Progress:
    def __init__(self, label, total, cached=0, work=0):
        self.label, self.total = label, total
        self.done = self.cached = cached
        self.work, self.paid = work, 0
        self.tty = sys.stdout.isatty() and sys.stderr.isatty()
        self.start = time.monotonic()
        self.last = -1e8
        self.closed = False
        self.show()

    def advance(self, amount=1, weight=1):
        self.done += amount
        self.paid += weight
        self.show()

    def show(self, end=""):
        now = time.monotonic()
        if self.closed or (not end and now-self.last < (.35 if self.tty else 45)):
            return
        self.last = now
        elapsed = now-self.start
        ratio = self.done/self.total
        width = max(1, shutil.get_terminal_size((100, 25)).columns-2)
        length = max(0, min(20, width-68)) if self.tty else 0
        filled = int(ratio*length)
        bar = "["+"#"*filled+"-"*(length-filled)+"] " if length and not end else ""
        detail = ""
        if not end and self.done < self.total:
            part = self.paid/self.work if self.work else (self.done-self.cached)/max(1, self.total-self.cached)
            if 0 < part < 1 and self.done-self.cached >= 4 and elapsed >= 2:
                detail = f" ETA {clock(max(1, elapsed*(1-part)/part))}"
                if width >= 88:
                    detail += f" {(self.done-self.cached)/elapsed:.1f} it/s"
            if self.cached and not detail:
                detail = f" saved={self.cached}"
            elif not detail and self.tty:
                detail = " |/-\\"[1+int(3*elapsed)%4].rjust(2)
        line = f"{self.label} {bar}{self.done}/{self.total} {ratio:4.0%} {clock(elapsed)}{detail}"
        if end:
            line = f"{self.label} {self.done}/{self.total} {clock(elapsed)} {end}"
        if self.tty:
            if end:
                print("\r"+" "*width+"\r"+line, file=sys.stderr, flush=True)
            else:
                print("\r"+line[:width].ljust(width), file=sys.stderr, end="", flush=True)
        else:
            print(line, file=sys.stderr, flush=True)
        self.closed = bool(end)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        self.show("OK" if kind is None else "stopped" if kind is KeyboardInterrupt else "failed")
