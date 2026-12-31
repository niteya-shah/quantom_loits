#include "loits_core.hpp"

#ifdef QUANTOM_OPENMP_OFFLOAD
#include <omp.h>
#pragma omp declare target
#endif
#include "../rng/philox.hpp"
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp end declare target
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace openmp_loits {
namespace {

#ifdef QUANTOM_OPENMP_OFFLOAD
thread_local int offload_device = 0;
#pragma omp declare target
#endif

inline int16_t interval(const double* restrict cdf, int64_t k, double u) noexcept {
  int64_t selected = -1;
  for (int64_t t = 0; t < k; ++t) selected += static_cast<int64_t>(u >= cdf[t]);
  if (selected < 0) selected = 0;
  if (selected > k - 2) selected = k - 2;
  return static_cast<int16_t>(selected);
}

inline void decode_cell(int64_t global_cell,
                        const Shape& s,
                        int64_t& b,
                        int64_t& ix,
                        int64_t& iy) noexcept {
  b = global_cell / s.cells;
  const int64_t cell = global_cell - b * s.cells;
  ix = cell / s.ny;
  iy = cell - ix * s.ny;
}



#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp end declare target
#endif

}  // namespace

#ifdef QUANTOM_OPENMP_OFFLOAD
void set_device(int device) {
  offload_device = device;
}

bool interop_probe(const double* input, double* output, int64_t n) {
  int initial = 1;
#pragma omp target device(offload_device) map(from : initial)
  { initial = omp_is_initial_device(); }
  if (initial) return false;
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(input, output)
  for (int64_t i = 0; i < n; ++i) output[i] = 2.0 * input[i] + 1.0;
  return true;
}
#endif

Allocation allocate_counts(const double* restrict weights,
                           int64_t* restrict counts,
                           int64_t n_events,
                           const Shape& s) noexcept {
  const int64_t n = s.batch * s.cells;
  int64_t nmax = 0;
  int64_t active = 0;
  const double scale = static_cast<double>(n_events);
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(weights, counts) map(tofrom : nmax, active) reduction(max : nmax) reduction(+ : active)
#else
#pragma omp parallel for schedule(static) reduction(max : nmax) reduction(+ : active)
#endif
  for (int64_t i = 0; i < n; ++i) {
    const int64_t count = static_cast<int64_t>(std::abs(weights[i] * scale));
    counts[i] = count;
    active += count;
    nmax = std::max(nmax, count);
  }
  return {nmax, active};
}

void fill_uniform(double* restrict values,
                  int64_t count,
                  uint64_t seed,
                  uint64_t stream) {
  const int64_t blocks = (count + 1) / 2;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(values)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t block = 0; block < blocks; ++block) {
    const auto random = quantom::rng::philox4x32_10(
        static_cast<uint64_t>(block), stream, seed);
    const int64_t base = block * 2;
    if (base < count) values[base] = quantom::rng::uniform_double(random.x0, random.x1);
    if (base + 1 < count) values[base + 1] = quantom::rng::uniform_double(random.x2, random.x3);
  }
}

void density_x(const double* restrict bins,
               const double* restrict xsec,
               double* restrict norm,
               double* restrict rho,
               const Shape& s) noexcept {
  const int64_t curves = s.batch * s.nx * s.ny;
  const int64_t bins_batch_stride = s.nx * s.kx;
  const int64_t xsec_y_stride = s.nx * s.kx;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, xsec, norm, rho) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t curve = 0; curve < curves; ++curve) {
    int64_t b, ix, iy;
    decode_cell(curve, s, b, ix, iy);
    const double* restrict xb = bins + b * bins_batch_stride + ix * s.kx;
    const double* restrict xs = xsec + (b * s.ny + iy) * xsec_y_stride + ix * s.kx;
    double* restrict r = rho + (b * s.ny + iy) * xsec_y_stride + ix * s.kx;
    double n = 0.0;
    for (int64_t t = 1; t < s.kx; ++t) n += 0.5 * (xb[t] - xb[t - 1]) * (xs[t - 1] + xs[t]);
    norm[(b * s.ny + iy) * s.nx + ix] = n;
    const double inv_n = 1.0 / n;
    for (int64_t t = 0; t < s.kx; ++t) r[t] = xs[t] * inv_n;
  }
}

void density_q(const double* restrict bins,
               const double* restrict xsec,
               double* restrict norm,
               double* restrict rho,
               const Shape& s) noexcept {
  const int64_t curves = s.batch * s.nx * s.ny;
  const int64_t bins_batch_stride = s.ny * s.kq;
  const int64_t xsec_x_stride = s.ny * s.kq;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, xsec, norm, rho) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t curve = 0; curve < curves; ++curve) {
    int64_t b, ix, iy;
    decode_cell(curve, s, b, ix, iy);
    const double* restrict qb = bins + b * bins_batch_stride + iy * s.kq;
    const double* restrict xs = xsec + (b * s.nx + ix) * xsec_x_stride + iy * s.kq;
    double* restrict r = rho + (b * s.nx + ix) * xsec_x_stride + iy * s.kq;
    double n = 0.0;
    for (int64_t t = 1; t < s.kq; ++t) n += 0.5 * (qb[t] - qb[t - 1]) * (xs[t - 1] + xs[t]);
    norm[(b * s.nx + ix) * s.ny + iy] = n;
    const double inv_n = 1.0 / n;
    for (int64_t t = 0; t < s.kq; ++t) r[t] = xs[t] * inv_n;
  }
}

void cdf_x(const double* restrict bins,
           const double* restrict rho,
           const bool* restrict acceptance,
           double* restrict cdf,
           const Shape& s) noexcept {
  const int64_t curves = s.batch * s.nx * s.ny;
  const int64_t bins_batch_stride = s.nx * s.kx;
  const int64_t curve_y_stride = s.nx * s.kx;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, rho, acceptance, cdf) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t curve = 0; curve < curves; ++curve) {
    int64_t b, ix, iy;
    decode_cell(curve, s, b, ix, iy);
    const double* restrict xb = bins + b * bins_batch_stride + ix * s.kx;
    const double* restrict r = rho + (b * s.ny + iy) * curve_y_stride + ix * s.kx;
    double* restrict out = cdf + (b * s.ny + iy) * curve_y_stride + ix * s.kx;
    const double acc = acceptance[(b * s.nx + ix) * s.ny + iy] ? 1.0 : 0.0;
    double cumulative = 0.0;
    out[0] = 0.0;
    for (int64_t t = 1; t < s.kx; ++t) {
      cumulative += 0.5 * (xb[t] - xb[t - 1]) * (r[t - 1] + r[t]);
      out[t] = cumulative * acc;
    }
  }
}

void cdf_q(const double* restrict bins,
           const double* restrict rho,
           const bool* restrict acceptance,
           double* restrict cdf,
           const Shape& s) noexcept {
  const int64_t curves = s.batch * s.nx * s.ny;
  const int64_t bins_batch_stride = s.ny * s.kq;
  const int64_t curve_x_stride = s.ny * s.kq;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, rho, acceptance, cdf) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t curve = 0; curve < curves; ++curve) {
    int64_t b, ix, iy;
    decode_cell(curve, s, b, ix, iy);
    const double* restrict qb = bins + b * bins_batch_stride + iy * s.kq;
    const double* restrict r = rho + (b * s.nx + ix) * curve_x_stride + iy * s.kq;
    double* restrict out = cdf + (b * s.nx + ix) * curve_x_stride + iy * s.kq;
    const double acc = acceptance[(b * s.nx + ix) * s.ny + iy] ? 1.0 : 0.0;
    double cumulative = 0.0;
    out[0] = 0.0;
    for (int64_t t = 1; t < s.kq; ++t) {
      cumulative += 0.5 * (qb[t] - qb[t - 1]) * (r[t - 1] + r[t]);
      out[t] = cumulative * acc;
    }
  }
}

void interpolate_x(const double* restrict bins,
                   const double* restrict cdf,
                   const double* restrict u,
                   const int64_t* restrict counts,
                   int64_t nmax,
                   double* restrict dense,
                   int16_t* restrict indices,
                   const Shape& s) noexcept {
  const int64_t global_cells = s.batch * s.cells;
  const int64_t slots_per_batch = s.cells * nmax;
  const int64_t bins_batch_stride = s.nx * s.kx;
  const int64_t cdf_batch_stride = s.ny * s.nx * s.kx;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, cdf, u, counts, dense, indices) map(to : s)
#else
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int64_t global_cell = 0; global_cell < global_cells; ++global_cell) {
    int64_t b, ix, iy;
    decode_cell(global_cell, s, b, ix, iy);
    const int64_t cell = ix * s.ny + iy;
    const int64_t count = counts[global_cell];
    const double* restrict bin = bins + b * bins_batch_stride + ix * s.kx;
    const double* restrict curve = cdf + b * cdf_batch_stride + (iy * s.nx + ix) * s.kx;
    const int64_t base = b * slots_per_batch + cell * nmax;
    for (int64_t slot = 0; slot < count; ++slot) {
      const int64_t p = base + slot;
      const double uv = static_cast<double>(u[p]);
      const int16_t j = interval(curve, s.kx, uv);
      indices[p] = j;
      const double c0 = curve[j];
      const double inv_d = 1.0 / (curve[j + 1] - c0 + kEpsilon);
      const double m = (bin[j + 1] - bin[j]) * inv_d;
      dense[p] = bin[j] + m * (uv - c0);
    }
  }
}

void interpolate_q(const double* restrict bins,
                   const double* restrict cdf,
                   const double* restrict u,
                   const int64_t* restrict counts,
                   int64_t nmax,
                   double* restrict dense,
                   int16_t* restrict indices,
                   const Shape& s) noexcept {
  const int64_t global_cells = s.batch * s.cells;
  const int64_t slots_per_batch = s.cells * nmax;
  const int64_t bins_batch_stride = s.ny * s.kq;
  const int64_t cdf_batch_stride = s.nx * s.ny * s.kq;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, cdf, u, counts, dense, indices) map(to : s)
#else
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int64_t global_cell = 0; global_cell < global_cells; ++global_cell) {
    int64_t b, ix, iy;
    decode_cell(global_cell, s, b, ix, iy);
    const int64_t cell = ix * s.ny + iy;
    const int64_t count = counts[global_cell];
    const double* restrict curve = cdf + b * cdf_batch_stride + (ix * s.ny + iy) * s.kq;
    const double* restrict bin = bins + b * bins_batch_stride + iy * s.kq;
    const int64_t base = b * slots_per_batch + cell * nmax;
    for (int64_t slot = 0; slot < count; ++slot) {
      const int64_t p = base + slot;
      const double uv = static_cast<double>(u[p]);
      const int16_t j = interval(curve, s.kq, uv);
      indices[p] = j;
      const double c0 = curve[j];
      const double inv_d = 1.0 / (curve[j + 1] - c0 + kEpsilon);
      const double m = (bin[j + 1] - bin[j]) * inv_d;
      dense[p] = bin[j] + m * (uv - c0);
    }
  }
}

int64_t compact(const double* restrict dense_x,
                const double* restrict dense_q,
                const int64_t* restrict counts,
                int64_t nmax,
                double* restrict events,
                int64_t* restrict packed,
                int64_t* restrict row_offsets,
                const Shape& s) noexcept {
  const int64_t global_cells = s.batch * s.cells;
  const int64_t slots_per_batch = s.cells * nmax;
#ifndef QUANTOM_OPENMP_OFFLOAD
  row_offsets[0] = 0;
#endif
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(dense_x, dense_q, counts, row_offsets) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t global_cell = 0; global_cell < global_cells; ++global_cell) {
    const int64_t b = global_cell / s.cells;
    const int64_t cell = global_cell - b * s.cells;
    const int64_t base = b * slots_per_batch + cell * nmax;
    int64_t valid = 0;
    for (int64_t slot = 0; slot < counts[global_cell]; ++slot) {
      const int64_t p = base + slot;
      const double xv = dense_x[p];
      const double qv = dense_q[p];
      valid += static_cast<int64_t>(std::isfinite(xv) && std::isfinite(qv) && xv * qv != 0.0);
    }
    row_offsets[global_cell + 1] = valid;
  }

#ifdef QUANTOM_OPENMP_OFFLOAD
  int64_t valid = 0;
#pragma omp target device(offload_device) is_device_ptr(row_offsets) map(from : valid)
  {
    row_offsets[0] = 0;
#endif
  for (int64_t global_cell = 0; global_cell < global_cells; ++global_cell) {
    row_offsets[global_cell + 1] += row_offsets[global_cell];
  }
#ifdef QUANTOM_OPENMP_OFFLOAD
    valid = row_offsets[global_cells];
  }
#endif

#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(dense_x, dense_q, counts, events, packed, row_offsets) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t global_cell = 0; global_cell < global_cells; ++global_cell) {
    const int64_t b = global_cell / s.cells;
    const int64_t cell = global_cell - b * s.cells;
    const int64_t base = b * slots_per_batch + cell * nmax;
    int64_t row = row_offsets[global_cell];
    for (int64_t slot = 0; slot < counts[global_cell]; ++slot) {
      const int64_t p = base + slot;
      const double xv = dense_x[p];
      const double qv = dense_q[p];
      if (std::isfinite(xv) && std::isfinite(qv) && xv * qv != 0.0) {
        events[row * 2] = xv;
        events[row * 2 + 1] = qv;
        packed[row] = p;
        ++row;
      }
    }
  }
#ifdef QUANTOM_OPENMP_OFFLOAD
  return valid;
#else
  return row_offsets[global_cells];
#endif
}

void interpolation_vjp_x(const double* restrict grad_events,
                         const int64_t* restrict packed,
                         const int64_t* restrict row_offsets,
                         const double* restrict bins,
                         const double* restrict cdf,
                         const double* restrict u,
                         const int16_t* restrict indices,
                         int64_t nmax,
                         double* restrict grad_cdf,
                         const Shape& s) noexcept {
  const int64_t global_cells = s.batch * s.cells;
  const int64_t slots_per_batch = s.cells * nmax;
  const int64_t bins_batch_stride = s.nx * s.kx;
  const int64_t cdf_batch_stride = s.ny * s.nx * s.kx;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(grad_events, packed, row_offsets, bins, cdf, u, indices, grad_cdf) map(to : s)
#else
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int64_t global_cell = 0; global_cell < global_cells; ++global_cell) {
    int64_t b, ix, iy;
    decode_cell(global_cell, s, b, ix, iy);
    const double* restrict curve = cdf + b * cdf_batch_stride + (iy * s.nx + ix) * s.kx;
    const double* restrict bin = bins + b * bins_batch_stride + ix * s.kx;
    double* restrict gcurve = grad_cdf + b * cdf_batch_stride + (iy * s.nx + ix) * s.kx;
    std::fill(gcurve, gcurve + s.kx, 0.0);
    for (int64_t row = row_offsets[global_cell]; row < row_offsets[global_cell + 1]; ++row) {
      const int64_t p = packed[row];
      const int64_t j = indices[p];
      const double c0 = curve[j];
      const double inv_d = 1.0 / (curve[j + 1] - c0 + kEpsilon);
      const double t = static_cast<double>(u[p]) - c0;
      const double upstream = grad_events[row * 2] * (bin[j + 1] - bin[j]);
      gcurve[j] += upstream * (-inv_d + t * inv_d * inv_d);
      gcurve[j + 1] -= upstream * t * inv_d * inv_d;
    }
  }
}

void interpolation_vjp_q(const double* restrict grad_events,
                         const int64_t* restrict packed,
                         const int64_t* restrict row_offsets,
                         const double* restrict bins,
                         const double* restrict cdf,
                         const double* restrict u,
                         const int16_t* restrict indices,
                         int64_t nmax,
                         double* restrict grad_cdf,
                         const Shape& s) noexcept {
  const int64_t global_cells = s.batch * s.cells;
  const int64_t bins_batch_stride = s.ny * s.kq;
  const int64_t cdf_batch_stride = s.nx * s.ny * s.kq;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(grad_events, packed, row_offsets, bins, cdf, u, indices, grad_cdf) map(to : s)
#else
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int64_t global_cell = 0; global_cell < global_cells; ++global_cell) {
    int64_t b, ix, iy;
    decode_cell(global_cell, s, b, ix, iy);
    const double* restrict curve = cdf + b * cdf_batch_stride + (ix * s.ny + iy) * s.kq;
    const double* restrict bin = bins + b * bins_batch_stride + iy * s.kq;
    double* restrict gcurve = grad_cdf + b * cdf_batch_stride + (ix * s.ny + iy) * s.kq;
    std::fill(gcurve, gcurve + s.kq, 0.0);
    for (int64_t row = row_offsets[global_cell]; row < row_offsets[global_cell + 1]; ++row) {
      const int64_t p = packed[row];
      const int64_t j = indices[p];
      const double c0 = curve[j];
      const double inv_d = 1.0 / (curve[j + 1] - c0 + kEpsilon);
      const double t = static_cast<double>(u[p]) - c0;
      const double upstream = grad_events[row * 2 + 1] * (bin[j + 1] - bin[j]);
      gcurve[j] += upstream * (-inv_d + t * inv_d * inv_d);
      gcurve[j + 1] -= upstream * t * inv_d * inv_d;
    }
  }
}

void cdf_vjp_x(const double* restrict bins,
               const bool* restrict acceptance,
               const double* restrict grad_cdf,
               double* restrict grad_rho,
               const Shape& s) noexcept {
  const int64_t curves = s.batch * s.nx * s.ny;
  const int64_t bins_batch_stride = s.nx * s.kx;
  const int64_t curve_y_stride = s.nx * s.kx;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, acceptance, grad_cdf, grad_rho) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t curve = 0; curve < curves; ++curve) {
    int64_t b, ix, iy;
    decode_cell(curve, s, b, ix, iy);
    const double* restrict xb = bins + b * bins_batch_stride + ix * s.kx;
    const double* restrict gc = grad_cdf + (b * s.ny + iy) * curve_y_stride + ix * s.kx;
    double* restrict gr = grad_rho + (b * s.ny + iy) * curve_y_stride + ix * s.kx;
    std::fill(gr, gr + s.kx, 0.0);
    const double acc = acceptance[(b * s.nx + ix) * s.ny + iy] ? 1.0 : 0.0;
    double suffix = 0.0;
    for (int64_t t = s.kx - 1; t > 0; --t) {
      suffix += gc[t];
      const double g = 0.5 * (xb[t] - xb[t - 1]) * acc * suffix;
      gr[t - 1] += g;
      gr[t] += g;
    }
  }
}

void cdf_vjp_q(const double* restrict bins,
               const bool* restrict acceptance,
               const double* restrict grad_cdf,
               double* restrict grad_rho,
               const Shape& s) noexcept {
  const int64_t curves = s.batch * s.nx * s.ny;
  const int64_t bins_batch_stride = s.ny * s.kq;
  const int64_t curve_x_stride = s.ny * s.kq;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, acceptance, grad_cdf, grad_rho) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t curve = 0; curve < curves; ++curve) {
    int64_t b, ix, iy;
    decode_cell(curve, s, b, ix, iy);
    const double* restrict qb = bins + b * bins_batch_stride + iy * s.kq;
    const double* restrict gc = grad_cdf + (b * s.nx + ix) * curve_x_stride + iy * s.kq;
    double* restrict gr = grad_rho + (b * s.nx + ix) * curve_x_stride + iy * s.kq;
    std::fill(gr, gr + s.kq, 0.0);
    const double acc = acceptance[(b * s.nx + ix) * s.ny + iy] ? 1.0 : 0.0;
    double suffix = 0.0;
    for (int64_t t = s.kq - 1; t > 0; --t) {
      suffix += gc[t];
      const double g = 0.5 * (qb[t] - qb[t - 1]) * acc * suffix;
      gr[t - 1] += g;
      gr[t] += g;
    }
  }
}

void density_vjp_x(const double* restrict bins,
                   const double* restrict xsec,
                   const double* restrict norm,
                   const double* restrict grad_rho,
                   double* restrict grad_xsec,
                   const Shape& s) noexcept {
  const int64_t curves = s.batch * s.nx * s.ny;
  const int64_t bins_batch_stride = s.nx * s.kx;
  const int64_t curve_y_stride = s.nx * s.kx;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, xsec, norm, grad_rho, grad_xsec) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t curve = 0; curve < curves; ++curve) {
    int64_t b, ix, iy;
    decode_cell(curve, s, b, ix, iy);
    const double* restrict xb = bins + b * bins_batch_stride + ix * s.kx;
    const double* restrict xs = xsec + (b * s.ny + iy) * curve_y_stride + ix * s.kx;
    const double* restrict gr = grad_rho + (b * s.ny + iy) * curve_y_stride + ix * s.kx;
    double* restrict gx = grad_xsec + (b * s.ny + iy) * curve_y_stride + ix * s.kx;
    const double n = norm[(b * s.ny + iy) * s.nx + ix];
    const double inv_n = 1.0 / n;
    const double inv_n2 = inv_n * inv_n;
    double grad_norm = 0.0;
    for (int64_t t = 0; t < s.kx; ++t) {
      gx[t] = gr[t] * inv_n;
      grad_norm -= gr[t] * xs[t] * inv_n2;
    }
    for (int64_t t = 1; t < s.kx; ++t) {
      const double g = 0.5 * (xb[t] - xb[t - 1]) * grad_norm;
      gx[t - 1] += g;
      gx[t] += g;
    }
  }
}

void density_vjp_q(const double* restrict bins,
                   const double* restrict xsec,
                   const double* restrict norm,
                   const double* restrict grad_rho,
                   double* restrict grad_xsec,
                   const Shape& s) noexcept {
  const int64_t curves = s.batch * s.nx * s.ny;
  const int64_t bins_batch_stride = s.ny * s.kq;
  const int64_t curve_x_stride = s.ny * s.kq;
#ifdef QUANTOM_OPENMP_OFFLOAD
#pragma omp target teams distribute parallel for device(offload_device) is_device_ptr(bins, xsec, norm, grad_rho, grad_xsec) map(to : s)
#else
#pragma omp parallel for schedule(static)
#endif
  for (int64_t curve = 0; curve < curves; ++curve) {
    int64_t b, ix, iy;
    decode_cell(curve, s, b, ix, iy);
    const double* restrict qb = bins + b * bins_batch_stride + iy * s.kq;
    const double* restrict xs = xsec + (b * s.nx + ix) * curve_x_stride + iy * s.kq;
    const double* restrict gr = grad_rho + (b * s.nx + ix) * curve_x_stride + iy * s.kq;
    double* restrict gx = grad_xsec + (b * s.nx + ix) * curve_x_stride + iy * s.kq;
    const double n = norm[(b * s.nx + ix) * s.ny + iy];
    const double inv_n = 1.0 / n;
    const double inv_n2 = inv_n * inv_n;
    double grad_norm = 0.0;
    for (int64_t t = 0; t < s.kq; ++t) {
      gx[t] = gr[t] * inv_n;
      grad_norm -= gr[t] * xs[t] * inv_n2;
    }
    for (int64_t t = 1; t < s.kq; ++t) {
      const double g = 0.5 * (qb[t] - qb[t - 1]) * grad_norm;
      gx[t - 1] += g;
      gx[t] += g;
    }
  }
}

}  // namespace openmp_loits
