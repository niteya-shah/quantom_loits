import time

import torch
import triton
import triton.language as tl

@triton.jit
def copy(src, dst, block: tl.constexpr):
    i = tl.program_id(0)*block + tl.arange(0, block)
    tl.store(dst+i, tl.load(src+i))

@triton.jit
def fma(src, dst, loops: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0)*block + tl.arange(0, block)
    a = tl.load(src+i)
    b, c, d = a+1., a+2., a+3.
    x = tl.full((block,), 0.9999, tl.float64)
    y = tl.full((block,), 0.001, tl.float64)
    for _ in range(loops):
        a = tl.fma(a,x,y)
        b = tl.fma(b,x,y)
        c = tl.fma(c,x,y)
        d = tl.fma(d,x,y)
    tl.store(dst+i,a+b+c+d)


def gpu(device):
    sync = getattr(torch, device).synchronize
    n = 1 << 26
    src = torch.ones(n, dtype=torch.float64, device=device)
    dst = torch.empty_like(src)

    def best(fn, work):
        fn()
        sync()
        times = []
        for _ in range(5):
            start = time.perf_counter()
            fn()
            sync()
            times.append(time.perf_counter()-start)
        return work/min(times)/1e9

    bw = max(best(lambda: copy[(n//block,)](src,dst,block), 16*n)
             for block in (256,512,1024))
    peak = max(best(lambda: fma[(groups,)](src,dst,8192,block), groups*block*8192*8)
               for groups in (1024,2048,4096) for block in (128,256))
    return bw, peak
