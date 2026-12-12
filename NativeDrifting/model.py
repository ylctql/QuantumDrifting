"""Default finite-copy direct-readout generator for replayable pure-state ensembles."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
# Registered experiment modules use this directory as their Python import root.
sys.path.insert(0, str(ROOT / "experiments"))
from benchmark_collisions import initial_bases, train as train_all
from branch_mass import ScreenBill, read_bill, screened, update_mass
from scipy.linalg import null_space
from suite_cell import train_subset
from suite_sources import draw


@dataclass
class Generator:
    """One preparation unitary per label, with an explicit classical sampling law."""

    unitaries: np.ndarray
    paid: dict
    executed: dict
    probabilities: Optional[np.ndarray] = None
    mode: str = "move"

    def __post_init__(self):
        count = len(self.unitaries)
        if self.mode not in ("move", "fixed-support") or not count:
            raise ValueError("Invalid generator mode or empty support")
        if self.probabilities is None:
            if self.mode != "move":
                raise ValueError("Fixed-support generator requires saved probabilities")
            self.probabilities = np.full(count, 1 / count)
        else:
            self.probabilities = np.asarray(self.probabilities, dtype=float)
        q = self.probabilities
        if (q.shape != (count,) or not np.all(np.isfinite(q)) or np.any(q < 0)
                or not np.isclose(q.sum(), 1, atol=1e-10, rtol=0)):
            raise ValueError("Invalid branch probabilities")
        if self.mode == "move" and not np.allclose(q, 1/count, atol=1e-12, rtol=0):
            raise ValueError("Moving-state generator requires equal weights")

    def prepare(self, label):
        return self.unitaries[label, :, 0].copy()

    def sample(self, count, rng):
        if self.mode == "move":
            labels = rng.integers(len(self.unitaries), size=count)
        else:
            labels = rng.choice(len(self.unitaries), size=count, p=self.probabilities)
        return self.prepare(labels)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as record:
            mode = str(record["mode"]) if "mode" in record else "move"
            q = record["probabilities"] if "probabilities" in record else None
            return cls(record["unitaries"], json.loads(str(record["paid"])),
                       json.loads(str(record["executed"])), q, mode)

    def save(self, path, seed):
        # Publish the complete archive without replacing another run's generator.
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with tmp.open("wb") as stream:
                np.savez(stream, unitaries=self.unitaries, method="direct", seed=seed,
                         mode=self.mode, probabilities=self.probabilities,
                         paid=json.dumps(self.paid), executed=json.dumps(self.executed))
            if os.name == "nt":
                os.rename(tmp, path)
            else:
                os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _fit_fixed_support(pool, support, budget, seed):
    states = np.asarray(support, dtype=complex)
    if (states.ndim != 2 or not len(states) or states.shape[1] != pool.shape[1]
            or not np.allclose(np.linalg.norm(states, axis=1), 1, atol=1e-8, rtol=0)):
        raise ValueError("Support must contain normalized state vectors matching the target dimension")
    if not isinstance(budget, (int, np.integer)) or isinstance(budget, bool) or budget <= 0:
        raise ValueError("Fixed-support P+Q copy budget must be a positive integer")
    states = states / np.linalg.norm(states, axis=1, keepdims=True)
    # Complete each individual state to its own reversible preparation, including
    # nonorthogonal candidates. Column zero always prepares the supplied state.
    bases = np.stack([np.column_stack((x, null_space(x.conj()[None, :]))) for x in states])
    rng = np.random.default_rng(seed)
    q = np.full(len(states), 1 / len(states))
    bills = [ScreenBill(), ScreenBill()]
    # As in the phase-ring protocol, 12 independent first proposals per branch/side.
    # No tangent measurements, retained anchors or retries are needed for weights.
    queries = np.repeat(states, 12, axis=0)
    step = 0
    while True:
        paid = read_bill(bills)
        w = np.zeros(len(states))
        for source, probs, sign, bill in ((pool, None, 1, bills[0]), (states, q, -1, bills[1])):
            accepted, _ = screened(source, probs, queries, rng, 2, False, bill)
            w += sign * accepted.reshape(len(states), 12).mean(axis=1)
        executed = read_bill(bills)
        if executed["copies"] > budget:
            return Generator(bases, paid, executed, q, "fixed-support")
        q = update_mass(q, w, .35 / (1 + step / 12) ** .65)
        step += 1


def fit(target_states, *, seed=0, support=None, copy_budget=None):
    """Learn equal-weight states, or fit weights on candidate states supplied before training."""
    pool = np.asarray(target_states, dtype=complex)
    if support is not None:
        if (pool.ndim != 2 or not len(pool) or pool.shape[1] < 2
                or pool.shape[1] & (pool.shape[1]-1)
                or not np.allclose(np.linalg.norm(pool, axis=1), 1, atol=1e-8, rtol=0)):
            raise ValueError("Expected normalized target vectors of power-of-two dimension")
        return _fit_fixed_support(pool, support, 96_000 if copy_budget is None else copy_budget, seed)
    if copy_budget is not None:
        raise ValueError("copy_budget is a P+Q cap for fixed support; supply the candidate states")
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
    parser.add_argument("--support", type=Path, help="NPY rows of prescribed candidate states; learn weights only")
    parser.add_argument("--copy-budget", type=int, help="P+Q cap for --support (default 96000)")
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
        support = np.load(args.support, allow_pickle=False) if args.support is not None else None
        progress("fit fixed-support weights" if support is not None else "train direct generator", completed)
        model = fit(pool, seed=args.seed, support=support, copy_budget=args.copy_budget)
        completed = 2
        progress("save generator", completed)
        model.save(args.output, args.seed)
    except BaseException:
        progress("stopped", completed, final=True)
        raise
    progress("complete", 3, final=True)
    if model.mode == "move":
        print(f"direct | {model.paid['P']['copies']} target copies | "
              f"{model.paid['partial_swaps']} partial SWAP | {args.output}")
    else:
        print(f"fixed-support | {model.paid['P']['copies']} target copies | "
              f"{model.paid['Q']['copies']} model copies | {args.output}")


if __name__ == "__main__":
    main()
