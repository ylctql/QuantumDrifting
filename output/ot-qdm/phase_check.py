"""Two phase modes. Deterministic calculus checks only, without training or data.

Each MMD/QDM direction differentiates the query with frozen reference.
Transport is checked by differences of scalar objectives, including the plan.
The binomial mean enumerates 8+8 i.i.d. latent draws, using noiseless F.
"""
from math import comb, cos, exp, pi, radians, sin, tanh
import numpy as np

P = .72
THETA = radians(102)
EPS = .10
LAM = 2.
STEP = 1.e-5


def fidelity(theta):
    f = (1+cos(theta))/2
    return np.array([[f, 1-f], [1-f, f]])


def teacher_potential(theta, p=P, norm=True):
    a = np.array([p, 1-p])
    h = np.exp(LAM*(fidelity(theta)-1)) @ a
    return a @ (np.log(h) if norm else h)


def qdm(theta, p=P, lam=LAM):
    a, t = 2*p-1, tanh(lam*cos(theta)/2)
    return -lam*sin(theta)/2 * (a*a*(1-t*t) + t*(1-a*a))/(1-a*a*t*t)


def transport_values(theta, x=P, y=P, eps=EPS, steps=30):
    """Transport reward, log coverage, finite-iteration Sinkhorn reward.

    x,y are student and teacher masses. The two-by-two aggregation preserves
    each rescaling of a uniform matrix with duplicate latent samples.
    """
    a, b = np.array([x, 1-x]), np.array([y, 1-y])
    f, c = fidelity(theta), cos(theta)
    same = 1-abs(x-y) if c >= 0 else abs(x+y-1)
    ot = same*f[0, 0] + (1-same)*f[0, 1]
    cover = .5 * b @ np.log(np.maximum(.05, f[a > 0].max(axis=0)))
    a, b, f = a[a > 0], b[b > 0], f[a > 0][:, b > 0]
    plan = np.outer(a, b) * np.exp((f-1)/eps)
    for _ in range(steps):
        plan *= (a/plan.sum(axis=1))[:, None]
        plan *= (b/plan.sum(axis=0))[None, :]
    sink = np.sum(plan*f)
    return np.array([ot, ot+cover, sink, sink+cover])


def stationary_sinkhorn(theta, p=P, eps=EPS):
    """Converged entropy objective and cost-only gradients by the odds ratio."""
    a, b, c = 2*p-1, 1-p, cos(theta)
    k = exp(2*c/eps)
    y = 2*k*b*b/(a+2*k*b+(a*a+4*k*p*b)**.5)
    corr = 2*a+4*y-1
    slope = 8/eps/(1/y+1/(a+y)+2/(b-y))
    return -sin(theta)/2 * np.array([corr, corr+c*slope])


def diff(fn, theta=THETA):
    return (fn(theta+STEP)-fn(theta-STEP))/(2*STEP)


def batch_gradient(m=8, theta=THETA, p=P, eps=EPS):
    freqs = [(i/m, comb(m, i)*p**i*(1-p)**(m-i)) for i in range(m+1)]
    return sum(px*py*diff(lambda z: transport_values(z, x, y, eps), theta)
               for x, px in freqs for y, py in freqs)


def root(fn, low=90., high=160.):
    assert fn(radians(low))*fn(radians(high)) < 0
    for _ in range(45):
        mid = (high+low)/2
        if fn(radians(mid)) < 0:
            low = mid
        else:
            high = mid
    return (low+high)/2


def verify():
    # Evaluate distances independently using actual diagonal Rz matrices.
    def rz(phi):
        return np.diag(np.exp(np.array([-1j, 1j])*phi/2))
    for angle in (radians(20), THETA, pi, radians(130)):
        table = [[abs(np.trace(rz(angle+i*pi).conj().T @ rz(j*pi))/2)**2
                  for j in range(2)] for i in range(2)]
        np.testing.assert_allclose(fidelity(angle), table, atol=1e-14)
        np.testing.assert_allclose(diff(teacher_potential, angle), qdm(angle), atol=2e-9)
    mm = lambda z: teacher_potential(z, norm=False)
    ot = diff(transport_values)
    np.testing.assert_allclose(ot[0], -.5*sin(THETA)*(4*P-3), atol=1.e-9)
    np.testing.assert_allclose(ot[1]-ot[0], .5*sin(THETA)/(1-cos(THETA)), atol=1.e-9)
    avg8 = batch_gradient()
    standard, converged = stationary_sinkhorn(THETA)
    np.testing.assert_allclose(converged, diff(lambda z: transport_values(z, steps=200)[2]), atol=1.e-9)
    assert qdm(THETA) < 0 < diff(mm) and min(ot) > 0 and min(avg8) > 0
    assert standard > 0 and diff(lambda z: transport_values(z, eps=1)[2]) < 0
    assert qdm(radians(110)) > 0 and qdm(radians(60)) < 0
    print("Direction in radians, before optimizer or learning rate")
    print("QDM, MMD:", qdm(THETA), diff(mm))
    print("OT, OT+cov, Sink30, Sink30+cov; population:", ot)
    print("OT, OT+cov, Sink30, Sink30+cov; 8+8 exact F:", avg8)
    print("Entropy objective, converged cost:", standard, converged)
    print("QDM, MMD boundaries (deg):", root(qdm), root(lambda z: diff(mm, z)))
    for eps in (.05, .10, .20, .50, 1.):
        print("epsilon", eps, "Sink30", diff(lambda z: transport_values(z, eps=eps)[2]))
    print("All checks passed.")


if __name__ == "__main__":
    verify()
