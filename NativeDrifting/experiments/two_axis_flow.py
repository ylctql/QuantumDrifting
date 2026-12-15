"""NATIVE-041: compare deterministic vector fields and exact finite-shot means."""
import json
import sys
from itertools import product

import numpy as np

X, Y, Z = np.eye(3)


def axes(alpha=0., beta=np.pi/4):
    return np.array([np.cos(alpha)*X + np.sin(alpha)*Z, np.cos(beta)*X + np.sin(beta)*Y])


def dot(a, b):
    return np.sum(a*b, axis=-1, keepdims=True)


def tangent(i, a):
    return a - dot(i, a)*i


def student(u):
    return u.swapaxes(-1, -2) @ u / 2


def collision(u):
    return np.sum(u[..., 0, :]*u[..., 1, :], axis=-1)**2


def loss(u, teacher):
    return np.sum((student(u)-teacher)**2, axis=(-1, -2)) / 2


def correction(u, left, right):
    ref = u[::-1]
    c = dot(u, ref) * tangent(u, ref)
    a, b = np.cross(u, left), np.cross(u, right)
    return -(dot(c, a)*b + dot(c, b)*a)/2


def fields(u, teacher):
    g = tangent(u, u @ (teacher - student(u)))
    return np.stack([g, g + correction(u, g, g)])


def curl(teacher, h):
    # Pull back the metric duals along the two unit-speed great circles.
    def components(a, b):
        return dot(fields(axes(a, b), teacher), axes(a+np.pi/2, b+np.pi/2))[..., 0]

    angle = np.pi/4
    diff_a = (components(h, angle) - components(-h, angle))/(2*h)
    diff_b = (components(0., angle+h) - components(0., angle-h))/(2*h)
    return diff_a[:, 1] - diff_b[:, 0]


def records(u, teacher):
    # Each frame is selected with probability 1/2. The six directions include
    # both trines. Only Born probabilities use the hidden teacher matrix.
    groups = []
    for axis in u:
        other = np.cross(axis, Z)
        side = []
        for j in range(6):
            angle = j*np.pi/3
            t = np.cos(angle)*Z + np.sin(angle)*other
            n = (axis + np.sqrt(2)*t)/np.sqrt(3)
            prob = (1 - n @ teacher @ n)/4
            if not -1e-12 <= prob <= 1+1e-12:
                raise ValueError("invalid probability")
            side.append((prob, -np.sqrt(2)*t - tangent(axis, student(u) @ axis)))
        groups.append(side)
    # Axis 1 and axis 2 get two independent records each.
    samples = list(product(groups[0], groups[1], repeat=2))
    p = np.array([np.prod([s[0] for s in row]) for row in samples])
    raw = np.array([[s[1] for s in row] for row in samples])
    l, r = raw[:, :2], raw[:, 2:]
    avg = (l+r)/2
    return p, dict(mmd=avg, cross=avg + correction(u, l, r),
                   reused=avg + (correction(u, l, l)+correction(u, r, r))/2)


def evaluate(settings):
    errors = []

    def check(x, y):
        errors.append(float(np.max(np.abs(np.asarray(x)-y))))

    u = axes()
    tilt, h = settings["tilt"], settings["delta"]
    teacher = np.eye(3)/3 + tilt*(np.outer(X, Z)+np.outer(Z, X))
    curl_values = (4*curl(teacher, h/2) - curl(teacher, h))/3
    check(curl_values, [0., -tilt/8])
    output = {"curl": curl_values.tolist()}
    for name, t in [("tilted", teacher), ("match", student(u))]:
        g, v = fields(u, t)
        c = dot(u, u[::-1])*tangent(u, u[::-1])
        check(v, g - dot(g, g)*c + dot(g, c)*g)
        check(dot(g, v), dot(g, g))
        check(2*np.sum(c*(v-g)), -2*np.sum(dot(c, np.cross(u, g))**2))
        flip = np.array([[-1], [1]])
        check(fields(u*flip, t), fields(u, t)*flip)
        p, estimates = records(u, t)
        check(np.sum(p), 1)
        stats = dict(probability_count=len(p), initial_loss=float(loss(u, t)),
                     initial_overlap=float(collision(u)),
                     loss_rates=[float(-np.sum(g*f)) for f in (g, v)],
                     overlap_rates=[float(2*np.sum(c*f)) for f in (g, v)])
        for method, est in estimates.items():
            target = g if method == "mmd" else v
            bias = np.tensordot(p, est, axes=(0, 0)) - target
            if method != "reused":
                check(bias, 0.)
            moved = u + settings["step"]*est
            moved /= np.linalg.norm(moved, axis=-1, keepdims=True)
            stats[method] = dict(bias=float(np.linalg.norm(bias)),
                                 mse=float(p @ np.sum((est-target)**2, axis=(1, 2))),
                                 loss=float(p @ loss(moved, t)), overlap=float(p @ collision(moved)))
        output[name] = stats
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite discrepancy")
    return dict(metrics=dict(max_identity_error=max(errors)), checks=len(errors), **output)


if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["cell"]["id"] != "coupled":
        raise ValueError("unexpected cell")
    print(json.dumps(evaluate(job["settings"]), allow_nan=False))
