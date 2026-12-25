import jax
import jax.numpy as jnp


def allocation(weights, n_events):
    return jnp.abs(jax.lax.stop_gradient(weights) * n_events).astype(jnp.int64).reshape(weights.shape[0], -1)


def cdf(bins, xsec, acceptance):
    delta = jnp.diff(bins[:, None, :, :], axis=-1)
    norm = jnp.trapezoid(xsec, bins[:, None, :, :], axis=-1)
    rho = xsec / norm[..., None]
    area = (rho[..., 1:] + rho[..., :-1]) * delta / 2
    return jnp.pad(jnp.cumsum(area, axis=-1), ((0, 0), (0, 0), (0, 0), (1, 0))) * acceptance[..., None]


def flatten(bins, cdf, nx, ny, transpose):
    batch, points = bins.shape[0], bins.shape[-1]
    if transpose:
        cdf = cdf.swapaxes(1, 2)
        bins = jnp.broadcast_to(bins[:, :, None, :], (batch, nx, ny, points))
    else:
        bins = jnp.broadcast_to(bins[:, None, :, :], (batch, nx, ny, points))
    return bins.reshape(batch, nx * ny, points), cdf.reshape(batch, nx * ny, points)


def prepare(outputs):
    xbins, xsec_x, qbins, xsec_q, weights, acceptance = outputs[:6]
    nx, ny = weights.shape[1:]
    cdf_x = cdf(xbins, xsec_x, acceptance.swapaxes(1, 2))
    cdf_q = cdf(qbins, xsec_q, acceptance)
    return *flatten(xbins, cdf_x, nx, ny, True), *flatten(qbins, cdf_q, nx, ny, False)


def interpolate(u, bins, cdf, epsilon=1e-5):
    m = jnp.diff(bins, axis=-1) / (jnp.diff(cdf, axis=-1) + epsilon)
    b = bins[..., :-1] - m * cdf[..., :-1]
    indices = (u[..., None] >= cdf[..., None, :]).sum(axis=-1) - 1
    indices = jnp.clip(indices, 0, m.shape[-1] - 1)
    return jnp.take_along_axis(m, indices, axis=-1) * u + jnp.take_along_axis(b, indices, axis=-1)


def valid_events(events, mask):
    return jax.lax.stop_gradient(mask & jnp.isfinite(events).all(axis=-1) & (events[..., 0] * events[..., 1] != 0))


def dense_events(outputs, mask, key, uniforms=None):
    xbins, cdf_x, qbins, cdf_q = prepare(outputs)
    if uniforms is None:
        kx, kq = jax.random.split(key)
        uniforms = (jax.random.uniform(kx, mask.shape, dtype=jnp.float64),
                    jax.random.uniform(kq, mask.shape, dtype=jnp.float64))
    x = interpolate(uniforms[0], xbins, cdf_x) * mask
    q = interpolate(uniforms[1], qbins, cdf_q) * mask
    events = jnp.stack((x, q), axis=-1)
    return events, valid_events(events, mask)


allocation_jit = jax.jit(allocation, static_argnames=("n_events",))
dense_events_jit = jax.jit(dense_events)


def loits_dynamic(outputs, n_events, key, uniforms=None, compile=True):
    allocate = allocation_jit if compile else allocation
    counts = jax.lax.stop_gradient(allocate(outputs[4], n_events))
    mask = jnp.arange(int(counts.max())) < counts[..., None]
    sample = dense_events_jit if compile else dense_events
    events, valid = sample(outputs, mask, key, uniforms)
    return events[jax.lax.stop_gradient(valid)]
