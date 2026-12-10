"""Independent data, splits and outcome measures for the four-task comparison."""
from functools import lru_cache
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

CASES=("rare4_02","rare4_05","rare8_02","rare8_05","round","thin","parity","bars","digits")
DISCRETE=("parity","bars")
WCOUNT=256


def datasets_rng(case,seed):
    return np.random.default_rng(np.random.SeedSequence([71003,CASES.index(case),seed]))


@lru_cache(maxsize=1)
def digits_data():
    d=load_digits()
    train,rest=train_test_split(np.arange(len(d.data)),test_size=.30,stratify=d.target,random_state=7221)
    valid,test=train_test_split(rest,test_size=.5,stratify=d.target[rest],random_state=7222)
    pca=PCA(n_components=4,svd_solver="full").fit(d.data[train])
    coords=pca.transform(d.data)
    factor=np.max(np.abs(coords[train]),axis=0)*1.05
    coords=coords/factor/2  # RMS coordinates for four model readouts. No clipping.
    clf=KNeighborsClassifier(n_neighbors=5).fit(coords[train],d.target[train])
    return coords,d.target,train,valid,test,clf


def bit_target(case,n):
    labels=np.arange(2**n)
    bits=(labels[:,None]>>np.arange(n))&1
    if case=="parity":
        valid=bits.sum(1)%2==0
    else:
        grid=bits.reshape(-1,2,n//2)
        rows=np.all(grid==grid[:,:,:1],axis=(1,2))
        cols=np.all(grid==grid[:,:1,:],axis=(1,2))
        valid=rows|cols
    return (1.-2*bits)/np.sqrt(n),valid/valid.sum()


@lru_cache(maxsize=8)
def problem(case,n,seed,tuning):
    rng=datasets_rng(case,seed)
    info={}
    if case in DISCRETE:
        points,p=bit_target(case,n)
        train=points[rng.choice(len(p),2048,p=p)]
        return train,None,dict(prob=p)
    if case=="digits":
        coords,y,tr,va,te,clf=digits_data()
        idx=va if tuning else te
        # Deterministic uniform subsampling for equal-size empirical OT.
        sample=np.random.default_rng(912+int(tuning)).choice(idx,WCOUNT,replace=False)
        return coords[tr],coords[sample],dict(class_freq=np.bincount(y[idx],minlength=10)/len(idx),
                clf=clf, classifier_ref_accuracy=float(clf.score(coords[idx],y[idx])))
    angle=rng.uniform(0,2*np.pi)
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    if case.startswith("rare"):
        k=int(case[4]); rare=int(case[-2:])/100
        angles=np.arange(k)*2*np.pi/k+angle
        centers=.65*np.c_[np.cos(angles),np.sin(angles)]
        weights=np.r_[rare,np.full(k-1,(1-rare)/(k-1))]
        def draw(size):
            ids=rng.choice(k,size,p=weights)
            return (centers[ids]+rng.normal(0,.035,(size,2)))/np.sqrt(2)
        info=dict(centers=centers/np.sqrt(2),mass=weights,radius=.105/np.sqrt(2))
    else:
        sigma=np.array([.22,.22 if case=="round" else .22/6])
        center=rng.uniform(-.20,.20,2)
        def draw(size):
            return (center+(rng.normal(size=(size,2))*sigma)@rot.T)/np.sqrt(2)
        info=dict(center=center/np.sqrt(2),cov=(rot@np.diag(sigma**2)@rot.T)/2)
    return draw(2048),draw(WCOUNT),info


def w2(x,y):
    c=cdist(x,y,"sqeuclidean")
    i,j=linear_sum_assignment(c)
    return float(np.sqrt(c[i,j].mean()))


def outcomes(case,x,info,distribution=None):
    if case in DISCRETE:
        p=info["prob"]; legal=p>0
        return dict(primary=.5*np.abs(p-distribution).sum(),invalid=distribution[~legal].sum(),
                    covered=np.mean(distribution[legal]>=.10*p[legal]))
    if case.startswith("rare"):
        d=cdist(x,info["centers"]); nearest=d.argmin(1)
        close=d.min(1)<=info["radius"]
        freq=np.bincount(nearest[close],minlength=len(info["mass"]))/len(x)
        return dict(covered=np.mean(freq>=.25*info["mass"]),rare_mass=freq[0],
                    rare_target=info["mass"][0],rare_abs_error=abs(freq[0]-info["mass"][0]),
                    off_mode=1.-close.mean())
    if case=="digits":
        predicted=info["clf"].predict(x)
        freq=np.bincount(predicted,minlength=10)/len(x)
        return dict(class_mass_tv=.5*np.abs(freq-info["class_freq"]).sum(),
                    classes_covered=np.mean(freq>=.25*info["class_freq"]),
                    classifier_ref_accuracy=info["classifier_ref_accuracy"])
    cov=info["cov"]; centered=x-info["center"]
    eig=np.linalg.eigvalsh(np.cov(x.T)); ref=np.linalg.eigvalsh(cov)
    tail=(np.einsum("ij,ij->i",centered@np.linalg.inv(cov),centered)>5.991464547).mean()
    return dict(mean_error=np.linalg.norm(centered.mean(0)),
                eig_small_error=abs(eig[0]-ref[0]),eig_large_error=abs(eig[1]-ref[1]),
                tail_mass=tail,tail_abs_error=abs(tail-.05))
