"""A single FS log-density-ratio field built from a positive kernel mixture."""
import math
from functools import lru_cache

import torch
from scipy.special import hyp1f1

from models import EPS, augment_query, exp_map, horizontal, inner
from scale_study import moments

MULTIPLIERS = (.25, 1., 4.)
RMS_FLOOR = .05


@lru_cache(None)
def haar_masses(d, gammas, alpha):
    # Fidelity against a fixed ray under Haar measure is Beta(1,d-1).
    return tuple(math.exp(-g)*float(hyp1f1(1,d,g))+alpha for g in gammas)


def embedded_density(q, anchors, actions, operated, mq, gammas, alpha, masses):
    """Return the smoothed densities and FS gradients, one per scale and query."""
    coeff = q @ anchors.conj().T
    fidelity = coeff.abs().square()
    radial = (gammas*(fidelity[None]-1)).exp()
    local_mean = moments(anchors,actions).mean(0)
    local_value = 1 + (mq*local_mean).mean(1)
    local_gradient = 2*(operated*local_mean[None,:,None]).mean(1)
    density = radial.mean(2) + alpha*local_value[None]
    gradient = 2*gammas*((radial*coeff[None]) @ anchors)/len(anchors)
    gradient = horizontal(q,gradient + alpha*local_gradient[None])
    h = (1-EPS)*density / masses[:,:,0] + EPS
    return h, (1-EPS)*gradient/masses


@torch.no_grad()
def mixture_field(q, ref, target, actions, config, multipliers=MULTIPLIERS):
    center, alpha, _ = config
    scales = tuple(center*f for f in multipliers)
    numeric = dict(dtype=q.real.dtype,device=q.device)
    gammas = torch.tensor(scales,**numeric)[:,None,None]
    masses = torch.tensor(haar_masses(q.shape[1],scales,alpha),**numeric)[:,None,None]
    idx, sign = actions
    operated = q[:,idx]*sign
    mq = (q.conj()[:,None,:]*operated).sum(-1).real
    pos, dp = embedded_density(q,target,actions,operated,mq,gammas,alpha,masses)
    neg, dn = embedded_density(q,ref,actions,operated,mq,gammas,alpha,masses)
    components = dp/pos[:,:,None] - dn/neg[:,:,None]
    # A single set of positive weights, frozen across all query positions in
    # this update. Floor prevents tiny empirical fields from dominating.
    power = components.abs().square().sum(-1).mean(-1)
    weights = (power + RMS_FLOOR**2).rsqrt()
    weights = weights/weights.sum()
    wp = weights[:,None]
    vp = (wp[:,:,None]*dp).sum(0)/(wp*pos).sum(0)[:,None]
    vn = (wp[:,:,None]*dn).sum(0)/(wp*neg).sum(0)[:,None]
    return vp-vn, weights


def loss(x, ref, target, actions, config):
    query = augment_query(x)
    drift, _ = mixture_field(query.detach(),ref,target,actions,config)
    with torch.no_grad():
        destination = exp_map(query.detach(), config[2]*drift)
    return (1-inner(query,destination).abs().square()).mean()
