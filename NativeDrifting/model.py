"""Default finite-copy direct-readout generator for replayable pure-state ensembles."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
# Registered experiment modules use this directory as their Python import root.
sys.path.insert(0, str(ROOT / "experiments"))
from benchmark_collisions import initial_bases, train as train_all
from suite_cell import train_subset
from suite_sources import draw


@dataclass
class Generator:
    """One unitary per equally probable latent label; column zero is its output."""

    unitaries: np.ndarray
    paid: dict
    executed: dict

    def prepare(self, label):
        return self.unitaries[label, :, 0].copy()

    def sample(self, count, rng):
        labels = rng.integers(len(self.unitaries), size=count)
        return self.prepare(labels)

    def save(self, path, seed):
        # Publish the complete archive without replacing another run's generator.
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with tmp.open("wb") as stream:
                np.savez(stream, unitaries=self.unitaries, method="direct", seed=seed,
                         paid=json.dumps(self.paid), executed=json.dumps(self.executed))
            if os.name == "nt":
                os.rename(tmp, path)
            else:
                os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def fit(target_states, *, seed=0):
    """Fit the registered 12-label simulator by direct readout at the 200k P-copy cap."""
    pool = np.asarray(target_states, dtype=complex)
    if pool.ndim != 2 or len(pool) == 0 or pool.shape[1] not in (2, 4, 8, 16):
        raise ValueError("Expected a nonempty matrix of 1- to 4-qubit state vectors.")
    if not np.allclose(np.linalg.norm(pool, axis=1), 1, atol=1e-8, rtol=0):
        raise ValueError("Every replayable event must be a normalized pure state.")
    settings = json.loads((ROOT / "research/protocols/NATIVE-005.json").read_text(encoding="utf-8"))["settings"]
    init_rng, read_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    dimension = pool.shape[1]
    start = initial_bases(init_rng, settings["tickets"], dimension)
    trainer = train_all if dimension <= 4 else train_subset
    checkpoints, executed = trainer("direct", start, pool, settings, read_rng)
    _, unitaries, paid, _ = checkpoints[-1]
    return Generator(unitaries, paid, executed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="NPY file, one normalized state vector per row")
    source.add_argument("--task", choices=("circle", "noise", "ntangled", "vqe"),
                        help="Draw 500 development training events from a benchmark source")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="Save the fitted unitaries and resource bill")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    start = time.perf_counter()
    def progress(stage, completed, final=False):
        if sys.stderr.isatty() or final or completed == 0:
            line = f"{stage}  {completed}/3  {time.perf_counter()-start:.1f}s"
            print(("\r"+line.ljust(60)) if sys.stderr.isatty() else line, file=sys.stderr,
                  end="\n" if final or not sys.stderr.isatty() else "", flush=True)
    completed = 0
    try:
        progress("load source", completed)
        if args.input is None:
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, 7719]))
            pool = draw(args.task, rng, 500, "pilot", False)
        else:
            pool = np.load(args.input, allow_pickle=False)
        completed = 1
        progress("train direct generator", completed)
        model = fit(pool, seed=args.seed)
        completed = 2
        progress("save generator", completed)
        model.save(args.output, args.seed)
    except BaseException:
        progress("stopped", completed, final=True)
        raise
    progress("complete", 3, final=True)
    print(f"direct | {model.paid['P']['copies']} target copies | "
          f"{model.paid['partial_swaps']} partial SWAP | {args.output}")


if __name__ == "__main__":
    main()
