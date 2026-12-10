"""Separately billed development probe; never selects an optimizer or checkpoint."""
import gzip
import json

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from benchmark import save
from copy_cost_source import Audit
from projected_source import D, VALID, features, meter


REPS, SHOTS, MODEL_SHOTS, OVERLAP_SHOTS = 4, 128, 16, 512


def probe_bank(folder, seed, states):
    """Independent local-readout records shared by pre/post probes and paired policies."""
    prefix = folder/f"probe-{seed}"
    receipt = prefix.with_suffix(".json")
    if not receipt.is_file():
        rng = np.random.default_rng([seed, 513])
        _, rotations, weights = meter(VALID, True)
        estimates = np.empty((REPS,len(states),len(VALID)))
        path = prefix.with_suffix(".gz.part")
        with gzip.open(path,"wb",compresslevel=1) as stream:
            ledger = Audit(stream)
            for r in range(REPS):
                ledger.step = r
                for c, group in enumerate(states):
                    for j, word in enumerate(VALID):
                        prob = abs(group @ rotations[j])**2
                        labels = rng.integers(D,size=SHOTS)
                        val = (rng.random((SHOTS,1)) > prob.cumsum(1)[labels,:-1]).sum(1)
                        ledger.record(c,"probe-"+word,labels,np.zeros(SHOTS,int),val)
                        # Independent uniform labeled draws: for two different shots,
                        # 8·1[label match]·sign_i·sign_j is unbiased for the moment.
                        signs = weights[j,j,val]
                        totals = np.bincount(labels,weights=signs,minlength=D)
                        estimates[r,c,j]=D*(totals@totals-SHOTS)/(SHOTS*(SHOTS-1))
        path.replace(prefix.with_suffix(".gz"))
        save(receipt,dict(starts=ledger.starts,counts=dict(ledger.counts),values=estimates.tolist()))
    rec = json.loads(receipt.read_text())
    return np.asarray(rec["values"]), rec["starts"]


def moment_readout(states, rng):
    means = np.stack([features(group, VALID) for group in states])
    p = np.clip((1+means)/2,0,1)
    a, b = (2*rng.binomial(MODEL_SHOTS,p,size=(REPS,*p.shape))/MODEL_SHOTS-1 for _ in range(2))
    return (a*b).mean(axis=2)


@torch.no_grad()
def first_step_probe(model, base, train_condition, validation, target_bank, seed):
    """Match candidates to a common target distance using finite overlap shots only."""
    rng = np.random.default_rng([seed,514])
    endpoint = parameters_to_vector(model.parameters()).detach().clone()
    direction = endpoint-base
    try:
        vector_to_parameters(base.clone(),model.parameters())
        start = model(train_condition).numpy()
        val0 = [model(c).numpy() for c in validation]
        moves = []
        def check_scale(scale):
            vector_to_parameters(base+scale*direction,model.parameters())
            new = model(train_condition).numpy()
            f = np.clip(abs((start.conj()*new).sum(1))**2,0,1)
            hits = rng.binomial(OVERLAP_SHOTS,f,size=(REPS,D))
            angle = np.arccos(np.sqrt(hits.mean(0)/OVERLAP_SHOTS))
            moves.append((float(np.mean(angle**2)**.5),scale))
        for scale in (.125, .25, .5):
            check_scale(scale)
        estimated, scale = min(moves,key=lambda pair:abs(pair[0]-.02))
        check_scale(float(np.clip(scale*.02/max(estimated,.001),1/64,4)))
        distance, scale = min(moves,key=lambda pair:abs(pair[0]-.02))
        vector_to_parameters(base+scale*direction,model.parameters())
        val1 = [model(c).numpy() for c in validation]
        desired, source_count = target_bank
        old, new = moment_readout(val0,rng), moment_readout(val1,rng)
        gains = ((np.mean((old-desired)**2,axis=(1,2))**.5)
                 -(np.mean((new-desired)**2,axis=(1,2))**.5))
        overlap_calls=len(moves)*REPS*D*OVERLAP_SHOTS
        measurement_calls=2*2*REPS*len(validation)*D*len(VALID)*MODEL_SHOTS
        return dict(target=source_count,model=overlap_calls+measurement_calls,inverse=overlap_calls,
                    mean_gain=float(gains.mean()),se_gain=float(gains.std(ddof=1)/np.sqrt(REPS)),
                    paired_gains=gains.tolist(),distance=distance,scale=scale,
                    within_distance_tolerance=bool(abs(distance-.02)<=.005))
    finally:
        vector_to_parameters(endpoint,model.parameters())

