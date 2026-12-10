"""Run a pilot, a locked replication, timing calibration, or full CPU comparison."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import psutil
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits
from data import TASKS, dataset, observables
from evaluation import evaluate, report
from models import Generator, Diffusion, attraction_loss, kernel_loss

ROOT = Path(__file__).resolve().parent
METHODS = ("drift", "mmd", "attraction", "diffusion")
RATES = (.001, .004)
TEST_SEEDS = tuple(range(701, 709))
PROCESS = psutil.Process()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def duration(seconds):
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes//60:02}:{minutes%60:02}:{secs:02}"


class Progress:
    def __init__(self, done, total):
        self.done, self.total, self.start_done = done, total, done
        self.start = time.perf_counter()
        self.last = -1e10
        self.tty = sys.stderr.isatty()

    def show(self, label, fraction=0, final=False):
        now = time.perf_counter()
        if not final and now-self.last < (0.45 if self.tty else 30):
            return
        self.last = now
        elapsed = now-self.start
        new = self.done-self.start_done+fraction
        eta = duration(elapsed*(self.total-self.done-fraction)/new) if new > 0 else "estimating"
        line = f"{self.done}/{self.total} runs | {label} | elapsed {duration(elapsed)} | ETA {eta}"
        print(("\r"+line.ljust(120)) if self.tty else line,
              end="\n" if final or not self.tty else "", file=sys.stderr, flush=True)


def settings(mode):
    if mode == "full":
        return dict(sizes=(4,6), tasks=TASKS, tune=(301,302), seeds=TEST_SEEDS,
                    checkpoints=(400,1200), train=96, val=48, test=256, batch=32)
    if mode == "calibrate":
        return dict(sizes=(4,6), tasks=("ising",), tune=(), seeds=(8801,),
                    checkpoints=(60,), train=96, val=0, test=256, batch=32)
    seeds = tuple(range(211,217)) if mode == "replicate" else (101,102)
    return dict(sizes=(4,), tasks=TASKS, tune=(), seeds=seeds,
                checkpoints=(160,), train=64, val=0, test=192, batch=32)


def measure_peak():
    memory = PROCESS.memory_info()
    return max(memory.rss, getattr(memory, "peak_wset", 0)) / 2**20


def fit(task, n, method, seed, stage, lr, stops, cfg, folder, progress):
    copies = 32 * 2**n
    cache = folder / f"data-{task}-{n}-{seed}.npz"
    start = time.perf_counter()
    progress.show(f"{task}/{n} preparing shared measurements")
    data = dataset(task,n,seed,cfg["train"],cfg["val"] if stage=="tune" else 0,
                   cfg["test"],copies,cache)
    prep = time.perf_counter()-start
    train = torch.as_tensor(data["train"], dtype=torch.complex64)
    ops, held = [torch.as_tensor(a, dtype=torch.complex64) for a in observables(n)]
    torch.manual_seed(seed + 50000)
    model = Diffusion(2**n) if method == "diffusion" else Generator(2**n)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batch_rng = np.random.default_rng(seed+60000)
    validation = {}
    label = f"{stage} {task}/{n} {method} seed {seed}"
    train_seconds = 0.
    tick = time.perf_counter()
    for step in range(1, max(stops)+1):
        y = train[batch_rng.integers(len(train), size=cfg["batch"])]
        if method == "diffusion":
            loss = model.loss(y)
        else:
            pred = model.sample(len(y))
            if method == "attraction":
                loss = attraction_loss(pred, y, ops)
            else:
                with torch.no_grad():
                    reference = model.sample(len(y))
                loss = kernel_loss(method, pred, reference, y, ops)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step in stops and stage == "tune":
            train_seconds += time.perf_counter()-tick
            # Validation only ever sees independently measured, reconstructed
            # targets. Preserve the training RNG across checkpoint evaluations.
            with torch.random.fork_rng(devices=[]):
                with torch.no_grad():
                    torch.manual_seed(seed+70000)
                    k = 32 if method == "diffusion" else 1
                    a = model.sample(len(data["val"]), k).numpy().astype(np.complex128)
                from evaluation import energy
                validation[str(step)] = energy(a, data["val"])
            tick = time.perf_counter()
        if step % 16 == 0:
            progress.show(f"{label}, update {step}/{max(stops)}", step/max(stops)*.96)
    train_seconds += time.perf_counter()-tick
    scores = evaluate(model, method, data["test"], data["decoy"], held, seed+80000,
                      timing=True) if stage == "test" else {}
    return dict(task=task,n=n,method=method,seed=seed,stage=stage,lr=lr,steps=max(stops),
                validation=validation,scores=scores,parameters=sum(p.numel() for p in model.parameters()),
                copies_per_state=copies,train_copies=copies*len(train),val_copies=copies*len(data["val"]),
                model_copies=0,recon_fidelity=float(data["recon_fidelity"]),prep_seconds=prep,
                train_seconds=train_seconds,wall_seconds=time.perf_counter()-start,peak_mib=measure_peak())


def run(mode):
    cfg = settings(mode)
    fingerprint = hashlib.sha256(b"".join((ROOT/f).read_bytes() for f in
        ("data.py","models.py","evaluation.py","benchmark.py"))).hexdigest()[:10]
    folder = ROOT/"results"/f"{mode}-{fingerprint}"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Output: {folder}", flush=True)
    with FileLock(str(folder/"active.lock"), timeout=0), threadpool_limits(1):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        protocol = dict(mode=mode,config=cfg,rates=RATES,kernel_gamma=4.,kernel_weight=.15,
                        exploration=.08,copies_per_state="32 * Hilbert dimension",
                        selection="mean validation chordal energy at 32 NFE for diffusion, 1 for others",
                        inference_steps=[1,4,12,32],quality_tolerance=.01,hash=fingerprint,
                        python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__)
        save(folder/"protocol.json", protocol)
        per_cell = len(cfg["tune"])*len(RATES) + len(cfg["seeds"])
        total = len(cfg["sizes"])*len(cfg["tasks"])*len(METHODS)*per_cell
        progress = Progress(len(list(folder.glob("run-*.json"))), total)
        progress.show("starting or resuming")

        def trial(task,n,method,seed,stage,lr,stops):
            dest = folder / f"run-{stage}-{task}-{n}-{method}-{seed}-{lr}.json"
            if dest.exists():
                return json.loads(dest.read_text())
            row = fit(task,n,method,seed,stage,lr,stops,cfg,folder,progress)
            save(dest,row)
            progress.done += 1
            progress.show(f"saved {stage} {task}/{n} {method}")
            return row

        try:
            for n in cfg["sizes"]:
                for task in cfg["tasks"]:
                    for method in METHODS:
                        if cfg["tune"]:
                            candidates = {}
                            for lr in RATES:
                                rows = [trial(task,n,method,s,"tune",lr,cfg["checkpoints"]) for s in cfg["tune"]]
                                for step in cfg["checkpoints"]:
                                    candidates[(lr,step)] = np.mean([r["validation"][str(step)] for r in rows])
                            lr, steps = min(candidates, key=candidates.get)
                        else:
                            lr, steps = .004, max(cfg["checkpoints"])
                        for seed in cfg["seeds"]:
                            trial(task,n,method,seed,"test",lr,(steps,))
            report(folder)
            progress.show("complete", final=True)
            print(f"Report: {folder/'report.md'}", flush=True)
        except BaseException as exc:
            progress.show(f"stopped ({type(exc).__name__}); completed runs saved", final=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot","replicate","calibrate","full"), default="full")
    run(parser.parse_args().mode)
