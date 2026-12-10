"""Six-qubit RX/RY/CZ denoiser. Optimize the branch-averaged fidelity-kernel MMD."""
import numpy as np
from numba import njit
from scipy.optimize import minimize
from common import states,rng,summary

D=16
CZ=np.array([(-1.)**sum(((s>>bit)&3)==3 for bit in range(5)) for s in range(64)])
def gates(params):
    angles=params.reshape(8,2,6)
    x,y=angles[:,0].ravel()/2,angles[:,1].ravel()/2
    c,s=np.cos(x),np.sin(x)
    h,k=np.cos(y),np.sin(y)
    rx=np.empty((48,2,2),complex)
    rx[:,0,0]=rx[:,1,1]=c
    rx[:,0,1]=rx[:,1,0]=-1j*s
    ry=np.empty_like(rx)
    ry[:,0,0]=ry[:,1,1]=h
    ry[:,0,1]=-k;ry[:,1,0]=k
    u=ry@rx
    dx=ry@np.array([[0,-.5j],[-.5j,0]])@rx
    dy=np.array([[0,-.5],[.5,0]])@u
    return u,dx,dy

@njit(cache=True)
def propagate(u,sign):
    hist=np.zeros((49,64,16),np.complex128)
    for j in range(16):hist[0,j,j]=1
    for g in range(48):
        mask=1<<(5-g%6)
        for i in range(64):
            if i&mask:continue
            j=i|mask
            ci=sign[i] if g%6==5 else 1.
            cj=sign[j] if g%6==5 else 1.
            for col in range(16):
                a,b=hist[g,i,col],hist[g,j,col]
                hist[g+1,i,col]=ci*(u[g,0,0]*a+u[g,0,1]*b)
                hist[g+1,j,col]=cj*(u[g,1,0]*a+u[g,1,1]*b)
    return hist

@njit(cache=True)
def adjoint(hist,grad,u,dx,dy,sign):
    out=np.zeros((8,2,6))
    for g in range(47,-1,-1):
        mask=1<<(5-g%6)
        m00=m01=m10=m11=0j
        for i in range(64):
            if i&mask:continue
            j=i|mask
            ci=sign[i] if g%6==5 else 1.
            cj=sign[j] if g%6==5 else 1.
            for col in range(16):
                a,b=hist[g,i,col],hist[g,j,col]
                c,d=ci*grad[i,col],cj*grad[j,col]
                m00+=c.conjugate()*a;m01+=c.conjugate()*b
                m10+=d.conjugate()*a;m11+=d.conjugate()*b
                grad[i,col]=u[g,0,0].conjugate()*c+u[g,1,0].conjugate()*d
                grad[j,col]=u[g,0,1].conjugate()*c+u[g,1,1].conjugate()*d
        for k in range(2):
            mat=dx[g] if k==0 else dy[g]
            out[g//6,k,g%6]=(m00*mat[0,0]+m01*mat[0,1]+m10*mat[1,0]+m11*mat[1,1]).real
    return out.ravel()

def mean_state(x):
    return x.T@x.conj()/len(x)
def apply(K,rho):
    return (K@rho@K.conj().transpose(0,2,1)).sum(0)
def loss_grad(params,rho,target):
    u,dx,dy=gates(params)
    hist=propagate(u,CZ)
    K=hist[-1].reshape(4,16,16)
    delta=apply(K,rho)-target
    cotangent=(4*(delta@K@rho)).reshape(64,16).copy()
    return float(np.vdot(delta,delta).real),adjoint(hist,cotangent,u,dx,dy,CZ)

def forward_series(data,seed,T):
    """Incremental independent local random rotations and homogeneous all-to-all RZZ."""
    n=len(data);x=data.copy()
    pairs=np.array([sum((1-2*((i>>a)&1))*(1-2*((i>>b)&1))
                          for a in range(4) for b in range(a)) for i in range(16)])
    result=[mean_state(x)]
    for s,width in enumerate(np.linspace(.5,4,T) if T>1 else [4.]):
        gen=rng(seed,200+s)
        angles=gen.uniform(-np.pi/8,np.pi/8,size=(n,13))*width
        for j in range(4):
            a,b,c=angles[:,j]/2,angles[:,4+j]/2,angles[:,8+j]/2
            v=np.empty((n,2,2),complex)
            v[:,0,0]=np.cos(b)*np.exp(-1j*(c+a))
            v[:,0,1]=-np.sin(b)*np.exp(-1j*(c-a))
            v[:,1,0]=np.sin(b)*np.exp(1j*(c-a))
            v[:,1,1]=np.cos(b)*np.exp(1j*(c+a))
            ij=np.arange(16);i0=ij[(ij&(1<<(3-j)))==0];i1=i0|(1<<(3-j))
            x0,x1=x[:,i0].copy(),x[:,i1].copy()
            x[:,i0]=v[:,0,0,None]*x0+v[:,0,1,None]*x1
            x[:,i1]=v[:,1,0,None]*x0+v[:,1,1,None]*x1
        # Independent g in [.4,.6]*width. The extra uniform column preserves nesting in N.
        g=(.5+.1*angles[:,12]/(width*np.pi/8))*width
        x*=np.exp(-1j*g[:,None]*pairs/8)
        result.append(mean_state(x))
    return result

def sample(K,x,gen):
    b=np.einsum("aij,bj->bai",K,x,optimize=True)
    p=(abs(b)**2).sum(2).cumsum(1);p[:,-1]=1.
    y=b[np.arange(len(x)),(p<gen.random((len(x),1))).sum(1)]
    return y/np.linalg.norm(y,axis=1,keepdims=True)

def run(seed,T,N,budget,save_weights=False):
    clean=states(seed,1,N)
    targets=forward_series(clean,seed,T)
    train=mean_state(states(seed,7,N,False))
    val=np.eye(16,dtype=complex)/16
    generated=states(seed,8,400,False)
    sampler=rng(seed,9)
    losses=[];angles=[]
    for t in range(T-1,-1,-1):
        init=rng(seed,500+t).normal(size=96)
        res=minimize(loss_grad,init,args=(train,targets[t]),jac=True,method="L-BFGS-B",
                     options={"maxiter":budget,"ftol":1e-13,"gtol":1e-8})
        K=propagate(gates(res.x)[0],CZ)[-1].reshape(4,16,16)
        ident=(K.conj().transpose(0,2,1)@K).sum(0)
        np.testing.assert_allclose(ident,np.eye(16),atol=2e-12)
        train,val=apply(K,train),apply(K,val)
        generated=sample(K,generated,sampler)
        losses.append([t,float(res.fun),int(res.nit),float(np.linalg.norm(res.jac))])
        if save_weights: angles.append(res.x.tolist())
    valid_target=mean_state(states(seed,4,16384))
    distance=lambda a,b:float(np.linalg.norm(a-b)**2)
    fit=distance(train,targets[0]);valid=distance(val,valid_target)
    record={"seed":seed,"T":T,"N":N,"budget":budget,"train":fit,"valid":valid,"gap":valid-fit,
            "scores":summary(generated,states(seed,2,400)),"stages":losses}
    if save_weights:record["weights_reverse_order"]=angles
    return record

def checks():
    from scipy.linalg import expm
    z=rng(999,0);p=z.normal(size=96)
    rho=mean_state(states(777,1,36,False));sig=mean_state(states(778,1,36))
    value,grad=loss_grad(p,rho,sig)
    for h in range(4):
        v=z.normal(size=96);v/=np.linalg.norm(v)
        fd=(loss_grad(p+1e-5*v,rho,sig)[0]-loss_grad(p-1e-5*v,rho,sig)[0])/2e-5
        np.testing.assert_allclose(fd,grad@v,atol=1e-8)
    dense=np.eye(64,16,dtype=complex)
    X=np.array([[0,1],[1,0]]);Y=np.array([[0,-1j],[1j,0]])
    for block in p.reshape(8,2,6):
        layer=np.ones((1,1))
        for x,y in block.T:layer=np.kron(layer,expm(-.5j*y*Y)@expm(-.5j*x*X))
        dense=CZ[:,None]*(layer@dense)
    expected=propagate(gates(p)[0],CZ)[-1]
    np.testing.assert_allclose(expected,dense,atol=1e-11)
    for s in forward_series(states(9,1,25),9,5):
        np.testing.assert_allclose(s.trace(),1,atol=1e-12)
    print("Dense-circuit, gradient and trace checks passed.",flush=True)

