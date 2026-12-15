"""NATIVE-072. Algebra and two trigonometric substitutions. No sources, draws or training."""
import cmath
from collections import defaultdict
from fractions import Fraction as F


def require(value, label):
    if not value:
        raise ArithmeticError(label)


def port():
    # Remove the common 1/sqrt(10). All complex operations use small Gaussian integers.
    a, b = 2, -1 + 1j
    norm = lambda z: int((z * z.conjugate()).real)
    require((norm(b + a), norm(b - a)) == (2, 10), "swap parity contractions")
    # Trace the second wire of (b I + a W) (R x Y) (b I + a W)*.
    # Basis words use tr(Y)=tr(R)=1, RYR = tr(RY)R, denoted by tR.
    trace_words = (("R", "RY"), ("YR", "Y"))
    collision = defaultdict(complex)
    for i, left in enumerate((b, a)):
        for j, right in enumerate((b, a)):
            collision[trace_words[i][j]] += left * right.conjugate()
    # Separate construction on Y: (aI+bR) Y (aI+bR)* and an incoherent reset.
    active = defaultdict(complex)
    for l, u in (("", a), ("R", b)):
        for r, v in (("", a), ("R", b)):
            word = l + "Y" + r
            active["tR" if word == "RYR" else word] += u * v.conjugate()
    active["R"] += norm(b)
    active["tR"] -= norm(b)
    require(active.pop("tR") == 0 and active == collision, "one-port reduction")
    require(collision == {"Y": 4, "R": 2, "RY": -2+2j, "YR": -2-2j}, "sign")
    require(norm(a) + norm(b) == 6 and norm(a + b) == 2, "success on R perp / R")


def four_inputs():
    # Coefficients of pi and delta for RX, evaluated on the four A4 feature rows.
    for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        row = [F(v, 2) for v in (1, s, t, s*t)]
        for weights, target in (((1, -1, 0, 0), F(1-s, 2)),
                                ((2, 0, -2, 0), 1-t)):
            require(sum(x*w for x, w in zip(row, weights)) == target, "A4 gate")
    # Formal Fourier coefficients (constant, cos(4 delta)). Average of cos^4
    # and sin^4 is (3 + cos(4 delta))/8. Offset pi/4 flips the harmonic.
    cross = F(3, 8), -F(1, 8)
    squared = (F(1, 2) - cross[0])/2, -cross[1]/2
    require(squared == (F(1, 16), F(1, 16)), "squared second-moment gap")
    # Separate stress test, a hard antisymmetric filter on four orthogonal bins.
    const = 9*(1-2) + 3
    linear = 9*6 - 3*2
    require((const, linear) == (-6, 48), "over-suppression polynomial")


def observation():
    # Common and two exclusive subspaces of the commuting second moments.
    null, split = (F(1, 2), F(1, 2), 0), (F(1, 2), F(1, 4), F(1, 4))
    miss = sum(p for p, q in zip(split, null) if q)
    require(miss == 1 - F(1, 2)*2*F(1, 2)**2 == F(3, 4), "disagreement")
    require(miss**11 < F(1, 20) <= miss**10, "fixed-block error")
    # d(alpha) = (sin^2(2 alpha) + sin^2(2(beta-alpha)))/4.
    # Use formal coordinates (constant, cos(4 beta), sin(4 beta)).
    d0 = (F(1, 8), -F(1, 8), 0)
    d1 = (F(1, 4), 0, -F(1, 8))
    require(tuple(c-8*x for c, x in zip((1, 0, 0), d0)) == (0, 1, 0), "cos")
    require(tuple(c-8*x for c, x in zip((2, 0, 0), d1)) == (0, 0, 1), "sin")


def pair_coefficients():
    """Evaluate two fixed trigonometric identities, without constructing a quantum source."""
    require(F(1, 4)*F(3, 4)*(-F(1, 2)) == -F(3, 32), "commutator")
    # Angles in pi/48 units. Values are 4 J/[r(1-r)]^2.
    phase = lambda k: cmath.exp(1j * cmath.pi * k/48)
    for r, expected in ((.5, (0.007365, 0.248327, -0.177049)),
                        (.25, (0.005524, 0.188152, -0.098041))):
        overlap = lambda k: (1-r+r*phase(2*k))**2
        initial, target = 1, 6
        h = phase(4*target) - phase(4*initial)
        mixed, full = [], []
        for t in (initial, target, 12):
            factor = overlap(initial-t)
            term = h.conjugate()*phase(4*t)
            mixed.append(abs(factor)**2*h.real + term.real)
            full.append(mixed[-1] - (factor*overlap(-initial)*(term+h)).real)
        require(max(abs(x-y) for x, y in zip(full, expected)) < 5.1e-7, "action signs")
        require(mixed[2] > mixed[1] > mixed[0] and full[1] > full[0] > full[2], "ranking")
        print(f"r={r} | mix {tuple(round(x, 6) for x in mixed)} | "
              f"joint {tuple(round(x, 6) for x in full)}")


if __name__ == "__main__":
    port()
    four_inputs()
    observation()
    pair_coefficients()
    print("NATIVE-072 OK | port coefficients, A4, harmonics, fixed-block bound | no data")
