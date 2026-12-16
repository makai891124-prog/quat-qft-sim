"""Independent folding and symmetry checks with Python's standard library."""
from fractions import Fraction as F
from struct import pack, unpack
from math import sqrt, sin, cos


def f32(x):
    return unpack("!f", pack("!f",x))[0]


def outputs(R):
    def dot(a,b):
        return R(R(R(a[0])*R(b[0])) + R(R(a[1])*R(b[1])))
    c,s = R(F(3,5)), R(F(4,5))
    M = ((c,-s),(s,c))
    W,x = (3,4),(1,2**27)
    y = dot(W,[dot(row,x) for row in M])
    z = dot([dot(W,col) for col in zip(*M)],x)
    return y,z


if __name__ == "__main__":
    assert outputs(F)==(5,5)
    assert outputs(f32)==(0,5)
    print("exact, float32",outputs(F),outputs(f32))
    pts = [(c,s) for c in range(-2,3) for s in range(-2,3) if c*c+s*s==1]
    assert len(pts)==4
    # |01>+|10> leaves the symmetric line under a local Z rotation.
    theta=0.37
    assert abs((1-cos(theta)**2)-sin(theta)**2)<1e-15
    # U = plane rotation, V = inclusion of the first coordinate, B = identity.
    eps=1e-3
    residual=2*abs(sin(eps/2))
    for n in (1,2,5,32,1000,1000000):
        distance=sqrt((cos(n*eps)-1)**2+sin(n*eps)**2)
        assert distance <= n*residual + 1e-12
    print("integer unit pairs",pts,"one-step residual",residual)
