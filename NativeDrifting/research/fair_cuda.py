"""FP64 held-out energy distances for NATIVE-024. No training imports this module."""
import math

from numba import cuda, complex128


@cuda.jit
def _triangle(factors, ends, d):
    # Contract Tr(U_i^dag U_j) along the chain. The three open spins are
    # the two first-layer diagonals and the common second-layer diagonal.
    j, i = cuda.grid(2)
    if i >= d.shape[0] or j >= i:
        return
    v = cuda.local.array(8, complex128)
    for k in range(8):
        v[k] = 1.
    for q in range(factors.shape[0]):
        if q:
            p = factors[q, 3, i].conjugate()
            r = factors[q, 4, i].conjugate()*factors[q, 4, j]
            s = factors[q, 3, j]
            for k in range(0, 8, 2):
                x, y = v[k], v[k+1]
                v[k], v[k+1] = p*x+p.conjugate()*y, p.conjugate()*x+p*y
            for block in range(0, 8, 4):
                for col in range(2):
                    k = block+col
                    x, y = v[k], v[k+2]
                    v[k], v[k+2] = r*x+r.conjugate()*y, r.conjugate()*x+r*y
            for k in range(4):
                x, y = v[k], v[k+4]
                v[k], v[k+4] = s*x+s.conjugate()*y, s.conjugate()*x+s*y
        # Each precomputed factor includes the two Z phases and the second RX.
        # Cyclicity replaces the two first RXs by their relative rotation.
        rel = factors[q, 0, i].conjugate()*factors[q, 0, j]
        for k in range(8):
            b = (k >> 1) & 1
            a, c = k & 1, k >> 2
            x = ends[q, a*2+b, i].conjugate()*ends[q, c*2+b, j]
            v[k] *= x * (.5*rel.real if a == c else .5j*rel.imag)
    z = 0j
    for k in range(8):
        z += v[k]
    d[i,j] = math.sqrt(max(0.,1.-z.real*z.real-z.imag*z.imag))


def within(torch, angles, n):
    """All unordered event pairs exactly once, double precision throughout."""
    length = len(angles)
    a, b = angles.chunk(2,dim=1)
    x, y = [torch.exp(-.5j*r) for r in (a,b)]
    one = x[:,:1]
    factors = torch.stack((x[:,:n], x[:,n:2*n], y[:,n:2*n],
                           torch.cat((one,x[:,2*n:]),1), torch.cat((one,y[:,2*n:]),1)),2)
    p,q,r = x[:,n:2*n],y[:,n:2*n],y[:,:n]
    ends = torch.stack((p*q*r.real, p*q.conj()*(1j*r.imag),
                        p.conj()*q*(1j*r.imag), p.conj()*q.conj()*r.real),2)
    f = factors.permute(1,2,0).contiguous()
    e = ends.permute(1,2,0).contiguous()
    out = torch.zeros((length,length),device=angles.device,dtype=torch.float64)
    stream = cuda.external_stream(torch.cuda.current_stream().cuda_stream)
    _triangle[((length+31)//32,(length+7)//8),(32,8),stream](
        cuda.as_cuda_array(f,sync=False),cuda.as_cuda_array(e,sync=False),cuda.as_cuda_array(out,sync=False))
    return 2*out.sum()/(length*(length-1))
