import os

import jax
import jax.numpy as jnp

from .loits import loits_dynamic
from .theory import JAXProxyTheoryLite


def select_device(name):
    if name == "cpu":
        return jax.devices("cpu")[0]
    if name == "xpu":
        return jax.devices(os.environ.get("JAX_XPU_PLATFORM", "oneapi"))[0]
    if name == "cuda":
        return jax.devices("gpu")[0]
    raise ValueError(f"Unsupported JAX device: {name}")


def discriminator_init(key, width=64):
    keys = jax.random.split(key, 6)
    dimensions = (2, width, width, 1)
    layers = []
    for i, (din, dout) in enumerate(zip(dimensions, dimensions[1:])):
        limit = din**-0.5
        w = jax.random.uniform(keys[2*i], (din, dout), dtype=jnp.float64, minval=-limit, maxval=limit)
        b = jax.random.uniform(keys[2*i+1], (dout,), dtype=jnp.float64, minval=-limit, maxval=limit)
        layers.append((w, b))
    return tuple(layers)


def discriminator(params, events):
    for w, b in params[:-1]:
        events = jax.nn.gelu(events @ w + b, approximate=False)
    w, b = params[-1]
    return events @ w + b


def event_loss(logits, real):
    return jax.nn.softplus(-logits if real else logits).mean()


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
    def __init__(self, n_events=10000, grid_size=100, seed=0, cdf_points=10, compile=True):
        self.n_events = n_events
        self.theory = JAXProxyTheoryLite(grid_size, cdf_points)

        def theory(params):
            return self.theory(params)

        theory = jax.jit(theory) if compile else theory

        def generate(params, key):
            return loits_dynamic(theory(params), n_events, key, compile=compile)

        def discriminator_loss(discriminator_params, real, fake):
            return (event_loss(discriminator(discriminator_params, real), True)
                    + event_loss(discriminator(discriminator_params, fake), False))

        def generator_term(discriminator_params, fake):
            return event_loss(discriminator(discriminator_params, fake), True)

        generator_term = jax.jit(generator_term) if compile else generator_term

        def generator_loss(params, discriminator_params, key):
            return generator_term(discriminator_params, generate(params, key))

        d_grad = jax.value_and_grad(discriminator_loss)
        g_grad = jax.value_and_grad(generator_loss)
        if compile:
            d_grad = jax.jit(d_grad)
        update = jax.jit(adam_step) if compile else adam_step

        def step(state, real_events):
            params, dp, g_opt, d_opt, key = state
            key, k1, k2 = jax.random.split(key, 3)
            fake = generate(params, k1)
            d_loss, dg = d_grad(dp, real_events, fake)
            dp, d_opt = update(dp, dg, d_opt)
            g_loss, gg = g_grad(params, dp, k2)
            params, g_opt = update(params, gg, g_opt)
            count = fake.shape[0]
            return (params, dp, g_opt, d_opt, key), (d_loss, g_loss), count

        key, kd, kr = jax.random.split(jax.random.key(seed), 3)
        params = jnp.array([[0.45, 0.35, 0.35, 0.55, 0.35]], dtype=jnp.float64)
        self.device = params.device
        dp = discriminator_init(kd)
        self.state = (params, dp, adam_init(params), adam_init(dp), key)
        true_params = jnp.array([[0.67, 0.20, 0.23, 0.67, 0.50]], dtype=jnp.float64)
        self.generate = generate
        self.real_events = self.generate(true_params, kr)
        self._step = step

    def step(self):
        self.state, losses, self.generated_events = self._step(self.state, self.real_events)
        return losses

    def synchronize(self, losses=None):
        jax.block_until_ready((self.state, self.real_events, losses))
