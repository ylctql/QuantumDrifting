"""Laplace log-ratio drift on the feature embedding used by Algorithm 2."""
import math

from models import EPS, augment_query, exp_map, horizontal, inner, unit
from scale_study import moments
import torch

FEATURE_WEIGHT = .15
ETA = .2


def distance2(x, y, mx, my):
    overlap = x @ y.conj().T
    local = (mx.square().sum(1)[:,None]+my.square().sum(1)[None,:]-2*mx@my.T)
    return (2*(1-overlap.abs().square())+FEATURE_WEIGHT*local/mx.shape[1]).clamp_min(0)


def batch_scale(x,y,mx,my):
    cross = distance2(x,y,mx,my).sqrt()
    own = distance2(x,x,mx,mx).sqrt()
    own.fill_diagonal_(0)
    return torch.cat((cross,own),1).mean().clamp_min(1e-6)


@torch.no_grad()
def ratio_field(q, target, reference, probes, actions, target_moments, scale, temp, shape):
    anchors = torch.cat((target,reference,probes))
    ma = torch.cat((target_moments,moments(reference,actions),moments(probes,actions)))
    idx, signs = actions
    operated = q[:,idx]*signs
    mq = (q.conj()[:,None,:]*operated).sum(-1).real
    d2 = distance2(q,anchors,mq,ma)
    if shape=="laplace":
        distance = d2.sqrt()
        logk = -distance/(temp*scale)
        # Choose zero subgradient at an exact distance tie.
        slope = torch.where(distance>0, 1/(temp*scale*distance.clamp_min(1e-12)), 0.)
    elif shape=="squared":
        # The slope of log(k) w.r.t. D agrees at D=scale with the Laplace arm.
        logk = -d2/(2*temp*scale.square())
        slope = 1/(temp*scale.square())
    else:
        raise ValueError(shape)
    p,qref,h = logk.split((len(target),len(reference),len(probes)),dim=1)
    # Finite Monte Carlo integration of the common Haar term; actual state
    # copies are used only for the target dataset. All shapes share the probes.
    h = h+math.log(EPS/len(probes))
    pos = torch.cat((p+math.log((1-EPS)/len(target)),h),1).softmax(1)
    neg = torch.cat((qref+math.log((1-EPS)/len(reference)),h),1).softmax(1)
    weights = torch.cat((pos[:,:len(target)],-neg[:,:len(reference)],
                         pos[:,len(target):]-neg[:,len(reference):]),1)*slope
    coeff = q@anchors.conj().T
    local = weights@ma - weights.sum(1,keepdim=True)*mq
    ambient = (weights*coeff)@anchors + FEATURE_WEIGHT*(local[:,:,None]*operated).mean(1)
    return 2*horizontal(q,ambient)


def distance_loss(x,reference,target,actions,temp,shape,probe_rng,step_size=ETA):
    query = augment_query(x)
    with torch.no_grad():
        mx,my = moments(x,actions),moments(target,actions)
        scale = batch_scale(x,target,mx,my)
        noise = torch.randn(len(x),x.shape[1],2,generator=probe_rng)
        probes = unit(torch.view_as_complex(noise))
        field = ratio_field(query.detach(),target,reference,probes,actions,my,scale,temp,shape)
        destination = exp_map(query.detach(),step_size*field)
        long_moves = int((step_size*field.norm(dim=1)>math.pi/2).sum())
    return (1-inner(query,destination).abs().square()).mean(),long_moves
