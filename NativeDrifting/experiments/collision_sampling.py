"""Finite-copy simulator. The optimizer receives one-bit readouts and resource counts."""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Bill:
    candidates: int = 0
    tests: int = 0
    anchors: int = 0

    def counts(self):
        return dict(asdict(self), rejected=self.candidates - self.anchors,
                    copies=self.tests + self.anchors, screen_inverses=self.tests)


class GroupedSource:
    """Uniform cyclic pure-state source. Only the simulated device sees its orientation."""

    def __init__(self, angle, order, copy_budget=None):
        self.states = angle + np.arange(order) * (2 * np.pi / order)
        self.copy_budget = copy_budget

    def spend(self, copies):
        if self.copy_budget is not None:
            if copies > self.copy_budget[0]:
                raise RuntimeError(f"Source copy budget exhausted; {self.copy_budget[0]} unspent")
            self.copy_budget[0] -= copies

    def events(self, rng, size):
        return self.states[rng.integers(len(self.states), size=size)]

    def accepted(self, query, rng, bandwidth, bill):
        # Each pending index needs one retained copy at its own frozen query.
        pending = np.arange(len(query))
        anchors = np.empty((len(query), 2))
        while pending.size:
            delta = self.events(rng, pending.size) - query[pending]
            cosine = np.cos(delta)
            n = rng.poisson(bandwidth, pending.size)
            self.spend(int(n.sum()))
            # Execute all n tests on independent copies of this same candidate.
            zeros = rng.binomial(n, np.clip((1 + cosine) / 2, 0, 1))
            passed = zeros == n
            accepted = pending[passed]
            self.spend(len(accepted))
            anchors[accepted, 0] = cosine[passed]
            anchors[accepted, 1] = np.sin(delta[passed])
            bill.candidates += len(pending)
            bill.tests += int(n.sum())
            bill.anchors += len(accepted)
            pending = pending[~passed]
        return anchors

    def third_readout(self, axes, triples, rng):
        means = []
        for axis in axes:
            events = self.events(rng, triples)
            p_minus = np.clip((1 - np.cos(events - axis)) / 2, 0, 1)
            minus = rng.binomial(3, p_minus)
            means.append(float(np.mean(1 - 2 * (minus % 2))))
        return means


def initial_system(size):
    bloch = np.zeros((size, 3))
    bloch[:, 0] = 1
    return bloch


def collide(system, anchor, phase, signed_angle):
    # In the query frame X points along +x. R_phase rotates y onto -phase*z.
    sigma = np.zeros_like(system)
    sigma[:, 0] = anchor[:, 0]
    sigma[:, 2] = -phase * anchor[:, 1]
    c = np.cos(signed_angle)
    s = np.sin(signed_angle)
    return c*c*system + s*s*sigma + s*c*np.cross(sigma, system)


def serial_teacher(query, target, model, rng, bandwidth, angle, p_bill, q_bill):
    system = initial_system(len(query))
    for source, side, bill in ((target, 1, p_bill), (model, -1, q_bill)):
        for phase in (-1, 1):
            anchor = source.accepted(query, rng, bandwidth, bill)
            system = collide(system, anchor, phase, -side * phase * angle)
    return system


def signs(expectation, rng):
    return 2 * (rng.random(np.shape(expectation)) < np.clip((1 + expectation) / 2, 0, 1)).astype(int) - 1


def gradient_readout(method, query, target, model, rng, settings, p_bill, q_bill):
    bandwidth = settings["bandwidth"]
    if method == "serial":
        state = serial_teacher(query, target, model, rng, bandwidth,
                               settings["serial_angle"], p_bill, q_bill)
        return float(signs(state[:, 1], rng).mean() / 2)

    side = rng.choice([-1, 1], size=len(query))
    anchor = np.empty((len(query), 2))
    for source, sign, bill in ((target, 1, p_bill), (model, -1, q_bill)):
        selected = side == sign
        anchor[selected] = source.accepted(query[selected], rng, bandwidth, bill)
    if method == "direct":
        # Random side times a +/- tangent-basis readout gives d Tr(X_theta D).
        return float((side * signs(anchor[:, 1], rng)).mean())
    if method != "single":
        raise ValueError(f"Unknown method {method}")
    phase = rng.choice([-1, 1], size=len(query))
    angle = (-side * phase * settings["single_angle"])[:, None]
    state = collide(initial_system(len(query)), anchor, phase, angle)
    return float(signs(state[:, 1], rng).mean() / 2)
