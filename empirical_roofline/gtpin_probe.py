from .workload import Region

if __name__ == "__main__":
    region = Region("intel-flops")

    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def add(x, y):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        tl.store(y + i, tl.load(x + i) + 1.0)

    n = 2**20
    x = torch.ones(n, device="xpu", dtype=torch.float64)
    y = torch.empty_like(x)

    add[(n // 256,)](x, y)
    torch.xpu.synchronize()

    region.switch(True)
    add[(n // 256,)](x, y)
    torch.xpu.synchronize()
    region.switch(False)

    assert torch.all(y == 2).item()
