import jax
import jax.numpy as jnp

from .loits import loits_dynamic, loits_static
from .theory import JAXProxyTheoryLite


def discriminator_init(key, width=64):
    keys = jax.random.split(key, 6)
    dimensions = (2, width, width, 1)
    layers = []
    for i, (din, dout) in enumerate(zip(dimensions, dimensions[1:])):
        limit = din**-0.5
        w = jax.random.uniform(keys[2*i], (din, dout), dtype=jnp.float32, minval=-limit, maxval=limit)
        b = jax.random.uniform(keys[2*i+1], (dout,), dtype=jnp.float32, minval=-limit, maxval=limit)
        layers.append((w.astype(jnp.float64), b.astype(jnp.float64)))
    return tuple(layers)


def discriminator(params, events):
    for w, b in params[:-1]:
        events = jax.nn.gelu(events @ w + b, approximate=False)
    w, b = params[-1]
    return events @ w + b


def event_loss(logits, mask, real):
    loss = jax.nn.softplus(-logits if real else logits).reshape(-1)
    if mask is None:
        return loss.mean()
    return jnp.where(mask, loss, 0).sum() / mask.sum()


def adam_init(params):
    zeros = jax.tree.map(jnp.zeros_like, params)
    return jnp.array(0, dtype=jnp.int64), zeros, zeros


def adam_step(params, grads, state):
    t, m, v = state
    t = t + 1
    m = jax.tree.map(lambda m, g: 0.9*m + 0.1*g, m, grads)
    v = jax.tree.map(lambda v, g: 0.999*v + 0.001*g*g, v, grads)
    params = jax.tree.map(
        lambda p, m, v: p - 1e-3 * (m / (1-0.9**t)) / (jnp.sqrt(v / (1-0.999**t)) + 1e-8),
        params, m, v,
    )
    return params, (t, m, v)


class JAXGANTrainer:
    def __init__(self, backend="jax-dynamic", n_events=10000, grid_size=100, seed=0, cdf_points=10, compile=True):
        if backend not in ("jax-dynamic", "jax-static"):
            raise ValueError(backend)
        self.n_events = n_events
        self.theory = JAXProxyTheoryLite(grid_size, cdf_points)
        dynamic = backend == "jax-dynamic"
        partial_compile = compile and dynamic
        full_compile = compile and not dynamic
        theory = jax.jit(self.theory) if partial_compile else self.theory

        def generate(params, key):
            outputs = theory(params)
            if dynamic:
                return loits_dynamic(outputs, n_events, key, compile=compile)
            return loits_static(outputs, n_events, key)

        def discriminator_loss(discriminator_params, real_events, fake_events):
            real, real_mask = real_events
            fake, fake_mask = fake_events
            return (event_loss(discriminator(discriminator_params, real), real_mask, True)
                    + event_loss(discriminator(discriminator_params, fake), fake_mask, False))

        def generator_term(discriminator_params, fake, valid):
            return event_loss(discriminator(discriminator_params, fake), valid, True)

        generator_term = jax.jit(generator_term) if partial_compile else generator_term

        def generator_loss(params, discriminator_params, key):
            fake, valid = generate(params, key)
            return generator_term(discriminator_params, fake, valid)

        d_grad = jax.value_and_grad(discriminator_loss)
        g_grad = jax.value_and_grad(generator_loss)
        if partial_compile:
            d_grad = jax.jit(d_grad)
        update = jax.jit(adam_step) if partial_compile else adam_step

        def step(state, real_events):
            params, dp, g_opt, d_opt, key = state
            key, k1, k2 = jax.random.split(key, 3)
            fake = generate(params, k1)
            d_loss, dg = d_grad(dp, real_events, fake)
            dp, d_opt = update(dp, dg, d_opt)
            g_loss, gg = g_grad(params, dp, k2)
            params, g_opt = update(params, gg, g_opt)
            count = fake[0].shape[0] if fake[1] is None else fake[1].sum()
            return (params, dp, g_opt, d_opt, key), (d_loss, g_loss), count

        key, kd, kr = jax.random.split(jax.random.key(seed), 3)
        params = jnp.array([[0.45, 0.35, 0.35, 0.55, 0.35]], dtype=jnp.float64)
        dp = discriminator_init(kd)
        self.state = (params, dp, adam_init(params), adam_init(dp), key)
        true_params = jnp.array([[0.67, 0.20, 0.23, 0.67, 0.50]], dtype=jnp.float64)
        self.generate = jax.jit(generate) if full_compile else generate
        self.real_events = self.generate(true_params, kr)
        self._step = jax.jit(step) if full_compile else step

    def snapshot_generator_params(self):
        return self.state[0]

    def restore_generator_params(self, params):
        self.state = (params, *self.state[1:])

    def step(self):
        self.state, losses, self.generated_events = self._step(self.state, self.real_events)
        return losses

    def synchronize(self):
        jax.block_until_ready((self.state, self.real_events))
