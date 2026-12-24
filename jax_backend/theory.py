import jax
import jax.numpy as jnp


class JAXProxyTheoryLite:
    def __init__(self, grid_size=100, cdf_points=10):
        self.grid_size = grid_size
        self.cdf_points = cdf_points

    def get_xsection(self, p, x, y):
        p = jnp.array([-0.5, 2.75, 0, 3, 0]) + p * jnp.array([1.5, 1.25, 1.3, 1.5, 1.5])
        return x**p[0] * (1 - x)**p[1] * y**p[2] * (1 - y)**p[3] * (1 + p[4] * x * y)

    def compute_xsec_on_grid(self, p):
        grid = jnp.linspace(0.001, 0.999, self.grid_size, dtype=jnp.float64)
        lo = grid[:-1]
        delta = jnp.diff(grid)
        mid = (grid[:-1] + grid[1:]) / 2
        x, y = jnp.meshgrid(mid, mid, indexing="ij")
        dx, dy = jnp.meshgrid(delta, delta, indexing="ij")
        integrand = self.get_xsection(p, x, y) * (x * dx) * (y * dy)
        total = integrand.sum()
        weights = integrand / total
        acceptance = jnp.ones_like(weights, dtype=bool)

        bins = lo[:, None] + delta[:, None] * jnp.linspace(0, 1, self.cdf_points)
        xsec_x = self.get_xsection(p, bins[None, :, :], lo[:, None, None])
        xsec_q = self.get_xsection(p, lo[:, None, None], bins[None, :, :])
        return bins, xsec_x, bins, xsec_q, weights, acceptance, total

    def __call__(self, params):
        return jax.vmap(self.compute_xsec_on_grid)(params)
