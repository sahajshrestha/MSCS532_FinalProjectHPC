import numpy as np
import math
from timeit import default_timer as timer
try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

def make_data(N, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.random(N, dtype=np.float64)
    y = rng.random(N, dtype=np.float64)
    z = rng.random(N, dtype=np.float64)
    return x,y,z

class Point:
    __slots__ = ("x","y","z")
    def __init__(self, x,y,z):
        self.x=x; self.y=y; self.z=z

def aos_kernel(points, a,b,c):
    total = 0.0
    for p in points:
        v = a * p.x + b * p.y
        total += math.sqrt(v*v + c * p.z)
    return total

def soa_kernel_py(x,y,z,a,b,c):
    total = 0.0
    for i in range(x.shape[0]):
        v = a * x[i] + b * y[i]
        total += math.sqrt(v*v + c * z[i])
    return total

if NUMBA_AVAILABLE:
    @njit(fastmath=True, parallel=True)
    def soa_kernel_numba(x, y, z, a, b, c):
        tmp = 0.0
        for i in prange(x.shape[0]):
            v = a * x[i] + b * y[i]
            tmp += math.sqrt(v*v + c * z[i])
        return tmp

def numpy_vectorized(x,y,z,a,b,c):
    v = a * x + b * y
    w = np.sqrt(v*v + c * z)
    return float(np.sum(w))

if __name__ == "__main__":
    N = 5_000_000
    a,b,c = 1.7, -0.9, 0.5
    x,y,z = make_data(N)
    points = [Point(float(x[i]), float(y[i]), float(z[i])) for i in range(N)]
    from timeit import repeat
    def bench(fn, *args, repeat_n=3):
        times = repeat(lambda: fn(*args), number=1, repeat=repeat_n)
        return sum(times)/len(times)
    print("AoS Python (N=1_000_000):", bench(aos_kernel, points[:1_000_000], a,b,c))
    print("SoA Python loop:", bench(soa_kernel_py, x,y,z, a,b,c))
    if NUMBA_AVAILABLE:
        print("SoA Numba (parallel):", bench(soa_kernel_numba, x,y,z, a,b,c))
    print("NumPy vectorized:", bench(numpy_vectorized, x,y,z, a,b,c))