"""Execute a registered protocol cell by cell and preserve content-addressed receipts."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def project_file(name):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"Missing project input: {name}")
    return path


def publish(path, payload):
    """Publish without replacing another process's completed receipt."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write((json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2,
                                     allow_nan=False) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        try:
            if os.name == "nt":
                os.rename(tmp, path)
            else:
                os.link(tmp, path)
        except FileExistsError:
            if read(path) != payload:
                raise ValueError(f"Conflicting result at {path}; inspect both runs")
    finally:
        tmp.unlink(missing_ok=True)


def valid_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise ValueError(f"Invalid card or cell ID: {value}")
    return value


def passed(protocol, cell, observation):
    limits = dict(protocol["bounds"])
    if "relative_limit" in cell:
        limits["relative_error"] = [0, cell["relative_limit"]]
    scores = observation["metrics"]
    for key in limits:
        if not isinstance(scores[key], (int, float)) or not math.isfinite(scores[key]):
            raise ValueError(f"Invalid metric: {key}")
    return all(low <= scores[key] <= high for key, (low, high) in limits.items())


def evaluate(entry, protocol, cell):
    process = subprocess.run([sys.executable, "-B", "-X", "utf8", str(entry)], cwd=ROOT,
                             input=canonical({"settings": protocol["settings"], "cell": cell}),
                             capture_output=True, timeout=protocol["timeout_seconds"])
    if process.returncode:
        raise ValueError(process.stderr.decode("utf-8", errors="replace")[-3000:])
    result = json.loads(process.stdout)
    canonical(result)  # reject NaN in diagnostic fields as well
    return result


def run(args):
    card = valid_id(args.card)
    spec_path = project_file(f"research/protocols/{card}.json")
    protocol = read(spec_path)
    if protocol["card"] != card or protocol["split"] not in ("dev", "confirm"):
        raise ValueError("Card or split does not match the protocol")
    if protocol["split"] == "confirm" and not (args.confirm or args.verify):
        raise ValueError("Use --confirm only after freezing the confirmation card")
    cells = protocol["cells"]
    ids = [valid_id(cell["id"]) for cell in cells]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Protocol needs distinct, nonempty cell IDs")
    entry = project_file(protocol["entry"])
    inputs = [spec_path, project_file(f"research/cards/{card}.md"), Path(__file__).resolve(), entry]
    inputs.extend(project_file(name) for name in protocol["inputs"])
    manifest = {"card": card, "split": protocol["split"], "python": platform.python_version(),
                "packages": {name: version(name) for name in protocol.get("packages", [])},
                "files": {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in inputs}}
    signature = digest(canonical(manifest))
    folder = ROOT / "runs" / card / signature[:16]
    manifest_path = folder / "manifest.json"
    if args.verify:
        if read(manifest_path) != manifest:
            raise ValueError("Manifest differs from current inputs")
    else:
        folder.mkdir(exist_ok=True, parents=True)
        publish(manifest_path, manifest)

    def receipt_path(cell):
        return folder / ("cell-" + cell["id"] + ".json")

    def verify_cell(cell):
        receipt = read(receipt_path(cell))
        body = receipt["body"]
        if (digest(canonical(body)) != receipt["sha256"] or body["signature"] != signature
                or body["cell"] != cell or not isinstance(body["passed"], bool)
                or body["passed"] != passed(protocol, cell, body["observation"])):
            raise ValueError(f"Invalid receipt: {cell['id']}")
        return body

    cached = {cell["id"]: verify_cell(cell) for cell in cells if receipt_path(cell).exists()}
    done = 0 if args.replay else len(cached)
    initial = done
    start = time.monotonic()
    interactive = sys.stderr.isatty()
    previous = start - 60

    def progress(stage, final=False):
        nonlocal previous
        now = time.monotonic()
        if not final and now - previous < (0.25 if interactive else 30):
            return
        elapsed = now - start
        eta = ""
        if done > initial and done < len(cells):
            eta = f"  ETA {elapsed * (len(cells) - done) / (done - initial):.1f}s"
        line = f"{stage}  {done}/{len(cells)}  {elapsed:.1f}s{eta}"
        print(("\r" + line.ljust(84)) if interactive else line, file=sys.stderr,
              end="\n" if final or not interactive else "", flush=True)
        previous = now

    verdicts = {}
    try:
        progress("verify" if args.verify else "evaluate")
        for cell in cells:
            name = cell["id"]
            body = cached.get(name)
            if body is None and args.verify:
                raise ValueError(f"Missing receipt for {name}")
            if body is None or args.replay:
                if args.replay and body is None:
                    raise ValueError(f"Missing receipt for replay: {name}")
                data = evaluate(entry, protocol, cell)
                fresh = {"signature": signature, "cell": cell, "observation": data,
                         "passed": passed(protocol, cell, data)}
                if body is not None and fresh != body:
                    raise ValueError(f"Replay mismatch: {name}")
                if body is None:
                    publish(receipt_path(cell), {"body": fresh, "sha256": digest(canonical(fresh))})
                body = fresh
                done += 1
                progress(name)
            verdicts[name] = body["passed"]
        summary = {"signature": signature, "split": protocol["split"], "passed": all(verdicts.values()),
                   "cells": verdicts}
        if args.verify or args.replay:
            if read(folder / "summary.json") != summary:
                raise ValueError("Summary differs from the verified cells")
        else:
            publish(folder / "summary.json", summary)
        progress("complete" if summary["passed"] else "criterion failed", True)
        print(folder.relative_to(ROOT).as_posix(), json.dumps(verdicts))
        return 0 if summary["passed"] else 1
    except BaseException:
        progress("stopped", True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Check existing receipts without executing cells")
    mode.add_argument("--replay", action="store_true", help="Recompute each completed cell and compare")
    parser.add_argument("--confirm", action="store_true", help="Run an explicitly registered confirm split")
    try:
        sys.exit(run(parser.parse_args()))
    except (ValueError, OSError, KeyError, subprocess.TimeoutExpired) as error:
        sys.exit(f"Run failed: {error}")
