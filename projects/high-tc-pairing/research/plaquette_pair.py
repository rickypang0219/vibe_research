"""Four-site open square Hubbard model, t=1. Python 3.10+, no dependencies.
Sites 0,1,2,3 around square. Orbital index = site + 4*spin.
Diagonalize the imaginary-time pair removal matrix in all 10 singlet
channels; the N=2 ground energy is subtracted to normalize the filter.
"""
from math import sqrt, exp, atan2, cos, sin
from itertools import combinations_with_replacement

EDGES = [(0,1),(1,2),(2,3),(0,3)]
PAIRS = list(combinations_with_replacement(range(4),2))
D = [0.5*(-1)**EDGES.index(p) if p in EDGES else 0.0 for p in PAIRS]

def dot(x,y):
    return sum(a*b for a,b in zip(x,y))

def eig(matrix):
    # Jacobi rotations for small real symmetric matrices.
    a = [row[:] for row in matrix]
    n = len(a)
    v = [[float(i==j) for i in range(n)] for j in range(n)]
    for _ in range(100):
        off = 0
        for i in range(n):
            for j in range(i+1,n):
                b = a[i][j]
                off = max(off,abs(b))
                if abs(b)<1e-14:
                    continue
                theta = 0.5*atan2(2*b,a[j][j]-a[i][i])
                c,s = cos(theta),sin(theta)
                x,y = a[i][i],a[j][j]
                a[i][i] = c*c*x+s*s*y-2*c*s*b
                a[j][j] = s*s*x+c*c*y+2*c*s*b
                a[i][j] = a[j][i] = 0.
                for k in range(n):
                    x,y = v[i][k],v[j][k]
                    v[i][k],v[j][k] = c*x-s*y,s*x+c*y
                    if k!=i and k!=j:
                        x,y = a[i][k],a[j][k]
                        a[k][i] = a[i][k] = c*x-s*y
                        a[k][j] = a[j][k] = s*x+c*y
        if off<1e-13:
            break
    else:
        raise ArithmeticError('no convergence')
    for i,w in enumerate(v):
        assert max(abs(dot(row,w)-a[i][i]*z) for row,z in zip(matrix,w))<1e-10
    return sorted((a[i][i],w) for i,w in enumerate(v))

def act(state, ops):
    amp = 1
    for i,create in ops:
        mask = 1<<i
        if bool(state & mask)==create:
            return state,0
        amp *= (-1)**((state & (mask-1)).bit_count())
        state ^= mask
    return state,amp

def solve(n,u):
    basis = [s for s in range(256) if (s&15).bit_count()==(n+1)//2 and (s>>4).bit_count()==n//2]
    h = [[0.]*len(basis) for _ in basis]
    for k,s in enumerate(basis):
        h[k][k] = u*(s & (s>>4)).bit_count()
        for i,j in EDGES:
            for a,b in [(i,j),(j,i)]:
                for off in (0,4):
                    f,w = act(s,[(a+off,False),(b+off,True)])
                    if w:
                        h[basis.index(f)][k] -= w
    return basis,eig(h)

def run(u):
    b2,r2 = solve(2,u)
    _,r3 = solve(3,u)
    b4,r4 = solve(4,u)
    assert r4[1][0]-r4[0][0]>1e-8 and r2[1][0]-r2[0][0]>1e-8
    binding = 2*r3[0][0]-r4[0][0]-r2[0][0]
    # P_ij = (c_j,down c_i,up + c_i,down c_j,up) / sqrt(2*(1+delta_ij)).
    removed = []
    for i,j in PAIRS:
        y = [0.]*len(b2)
        for s,x in zip(b4,r4[0][1]):
            for a,b in [(i,j),(j,i)]:
                f,w = act(s,[(a,False),(b+4,False)])
                if w:
                    y[b2.index(f)] += w*x/sqrt(2*(1+(i==j)))
        removed.append(y)
    amplitudes = [[dot(y,v) for y in removed] for e,v in r2]
    weight = dot(amplitudes[0],amplitudes[0])
    overlap = dot(amplitudes[0],D)**2/weight
    assert abs(overlap-1)<1e-9
    print(f'{u:5.1f} {binding:9.5f} {weight:9.5f} {overlap:8.5f}', end='')
    for tau in (0,0.25,1,4):
        g = [[sum(exp(-tau*(e-r2[0][0]))*a[i]*a[j] for (e,_),a in zip(r2,amplitudes))
              for j in range(10)] for i in range(10)]
        if tau==0:
            assert abs(sum(g[i][i] for i in range(10))-3)<1e-9
        vals = eig(g)
        # Leading eigenvalue share of the trace, plus d-wave content of leading subspace.
        share = vals[-1][0]/sum(e for e,v in vals)
        d = sum(dot(v,D)**2 for e,v in vals if vals[-1][0]-e<1e-9)
        print(f'   {share:.4f}/{d:.3f}',end='')
    print()

if __name__=='__main__':
    print('  U/t   binding    weight    d^2     leading share/d^2 at tau*t=0,0.25,1,4')
    for u in (0.5,2,3,4,4.5,4.6,5,6,8,12,20):
        run(u)
