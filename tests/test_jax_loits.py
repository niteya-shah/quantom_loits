import unittest

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    raise unittest.SkipTest("JAX is not installed")

import numpy as np

from jax_backend.gan import JAXGANTrainer, discriminator, discriminator_init, event_loss
from jax_backend.loits import allocation, loits_dynamic
from jax_backend.theory import JAXProxyTheoryLite


class TestJAXLOITS(unittest.TestCase):
    def test_dynamic_eager_and_jit_vjp(self):
        theory = JAXProxyTheoryLite(5, 7)
        params = jnp.array([[0.67, 0.20, 0.23, 0.67, 0.50],
                            [0.45, 0.35, 0.35, 0.55, 0.35]])
        n_events = 127
        key = jax.random.key(23)

        def outputs(p):
            data = theory(p)
            return (*data[:5], data[5].at[:, 0, 1].set(False), data[6])

        counts = allocation(outputs(params)[4], n_events)
        shape = (*counts.shape, int(counts.max()))
        uniforms = tuple(jax.random.uniform(k, shape, dtype=jnp.float64)
                         for k in jax.random.split(key))

        def sample(p, compile):
            return loits_dynamic(outputs(p), n_events, key, uniforms, compile=compile)

        eager, eager_vjp = jax.vjp(lambda p: sample(p, False), params)
        compiled, compiled_vjp = jax.vjp(lambda p: sample(p, True), params)
        np.testing.assert_allclose(compiled, eager, rtol=1e-12, atol=1e-12)
        upstream = jax.random.normal(key, eager.shape, dtype=jnp.float64)
        np.testing.assert_allclose(compiled_vjp(upstream)[0], eager_vjp(upstream)[0],
                                   rtol=2e-9, atol=2e-10)

    def test_training(self):
        for compile in (True, False):
            with self.subTest(compile=compile):
                self.check_training(compile)

    def check_training(self, compile):
        trainer = JAXGANTrainer(100, 4, 0, 5, compile=compile)
        before = trainer.state[0]
        losses = trainer.step()
        trainer.synchronize()
        self.assertTrue(np.isfinite(np.asarray(losses)).all())
        self.assertFalse(np.array_equal(before, trainer.state[0]))

    def test_torch_reference(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        from pytorch.theory import TorchProxyTheoryLite
        from pytorch.loits import TorchLOITSCore

        params = jnp.array([[0.67, 0.20, 0.23, 0.67, 0.50]])
        n_events = 257
        key = jax.random.key(0)
        theory = JAXProxyTheoryLite(5, 7)
        tp = torch.tensor(np.asarray(params), dtype=torch.float64, requires_grad=True)
        tt = TorchProxyTheoryLite(dict(n_points_x=5, n_points_y=5,
                                      n_cdf_points_x=7, n_cdf_points_y=7))
        outputs = theory(params)
        ref = tt(tp)
        for a, b in zip(outputs, ref):
            np.testing.assert_allclose(a, b.detach().numpy(), rtol=1e-12, atol=1e-12)

        core = TorchLOITSCore()
        xbins, xx, qbins, qx, weights, acc = ref[:6]
        nx, ny = weights.shape[1:]
        mask = core.allocation(weights, n_events)
        uniforms = tuple(jax.random.uniform(k, mask.shape, dtype=jnp.float64)
                         for k in jax.random.split(key))
        ux, uq = (torch.tensor(np.asarray(u)) for u in uniforms)
        cx = core.cdf_x(xbins, core.rho_x(xbins, xx), acc, True)
        cq = core.cdf_q2(qbins, core.rho_q2(qbins, qx), acc, False)
        cx, xbins = core.flatten_x(xbins, cx, nx, ny, True)
        cq, qbins = core.flatten_q2(qbins, cq, nx, ny, False)
        events = core.stream_compaction(core.interpolation_x(ux, cx, xbins, mask),
                                        core.interpolation_q2(uq, cq, qbins, mask), mask)

        def dynamic(p):
            return loits_dynamic(theory(p), n_events, key, uniforms)

        candidate, pullback = jax.vjp(dynamic, params)
        np.testing.assert_allclose(candidate, events.detach().numpy(), rtol=1e-12, atol=1e-12)
        upstream = jax.random.normal(key, candidate.shape, dtype=jnp.float64)
        tg = torch.autograd.grad((events * torch.tensor(np.asarray(upstream))).sum(), tp)[0]
        np.testing.assert_allclose(pullback(upstream)[0], tg.numpy(), rtol=2e-9, atol=2e-10)


if __name__ == "__main__":
    unittest.main()
