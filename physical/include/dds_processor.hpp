// Author: Rajib Dash
// Delay-Doppler processing: FFTs, OTFS (de)modulation, 2D-FFT delay-Doppler maps,
// pilot-based path detection, and LMMSE equalization.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "ofdm_channel.hpp"

namespace isac {

inline bool is_power_of_two(int n) { return n > 0 && (n & (n - 1)) == 0; }

// In-place unitary radix-2 FFT (inverse = conjugate kernel).
inline void fft(CVec& x, bool inverse) {
  const int n = static_cast<int>(x.size());
  if (!is_power_of_two(n)) throw std::invalid_argument("FFT size must be a power of two");
  for (int i = 1, j = 0; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(x[i], x[j]);
  }
  for (int len = 2; len <= n; len <<= 1) {
    const double angle = (inverse ? 2.0 : -2.0) * kPi / len;
    for (int k = 0; k < len / 2; ++k) {
      const cd w = std::polar(1.0, angle * k);
      for (int i = k; i < n; i += len) {
        const cd u = x[i];
        const cd v = x[i + len / 2] * w;
        x[i] = u + v;
        x[i + len / 2] = u - v;
      }
    }
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(n));
  for (cd& v : x) v *= scale;
}

// Eq. (1)-(2) with rectangular pulses: u = vec(X F_N^H). X is row-major [M delay][N Doppler].
inline CVec otfs_modulate(const CVec& x, int m, int n) {
  CVec s(x.size()), row(n);
  for (int l = 0; l < m; ++l) {
    std::copy_n(x.begin() + static_cast<long>(l) * n, n, row.begin());
    fft(row, true);
    for (int t = 0; t < n; ++t) s[l + t * m] = row[t];
  }
  return s;
}

// Receiver side of Eq. (5): Y = R F_N.
inline CVec otfs_demodulate(const CVec& r, int m, int n) {
  CVec y(r.size()), row(n);
  for (int l = 0; l < m; ++l) {
    for (int t = 0; t < n; ++t) row[t] = r[l + t * m];
    fft(row, false);
    std::copy(row.begin(), row.end(), y.begin() + static_cast<long>(l) * n);
  }
  return y;
}

// 2D-FFT of a time-frequency channel [subcarrier][symbol] into [delay][Doppler].
// A unit path at (l, k) becomes a peak of height sqrt(rows*cols) at (l, k mod cols).
inline CVec tf_to_delay_doppler(const CVec& h, int rows, int cols) {
  CVec out(h);
  CVec line(cols);
  for (int r = 0; r < rows; ++r) {
    std::copy_n(out.begin() + static_cast<long>(r) * cols, cols, line.begin());
    fft(line, false);
    std::copy(line.begin(), line.end(), out.begin() + static_cast<long>(r) * cols);
  }
  line.assign(rows, cd{});
  for (int c = 0; c < cols; ++c) {
    for (int r = 0; r < rows; ++r) line[r] = out[r * cols + c];
    fft(line, true);
    for (int r = 0; r < rows; ++r) out[r * cols + c] = line[r];
  }
  return out;
}

// Threshold t with P(sum of n_rx unit exponentials > t) = false_alarm.
inline double detection_threshold(int n_rx, double false_alarm) {
  const auto tail = [n_rx](double t) {
    double term = 1.0, sum = 1.0;
    for (int i = 1; i < n_rx; ++i) sum += (term *= t / i);
    return std::exp(-t) * sum;
  };
  double lo = 0.0, hi = 200.0;
  for (int i = 0; i < 100; ++i) {
    const double mid = 0.5 * (lo + hi);
    (tail(mid) > false_alarm ? lo : hi) = mid;
  }
  return hi;
}

// Finds paths in a pilot response pilot[a][l * n + (k + n/2)], l in [0, max_delay].
// `amplitude` is the pilot amplitude; cells below the noise threshold are dropped.
inline std::vector<Tap> detect_taps(const std::vector<CVec>& pilot, int max_delay, int n,
                                    double amplitude, double noise_var, double false_alarm,
                                    int max_taps) {
  const int n_rx = static_cast<int>(pilot.size());
  const double threshold = detection_threshold(n_rx, false_alarm) * noise_var;
  std::vector<std::pair<double, Tap>> found;
  for (int l = 0; l <= max_delay; ++l) {
    for (int c = 0; c < n; ++c) {
      double power = 0.0;
      for (int a = 0; a < n_rx; ++a) power += std::norm(pilot[a][l * n + c]);
      if (power <= threshold) continue;
      Tap tap{l, c - n / 2, CVec(n_rx)};
      for (int a = 0; a < n_rx; ++a) tap.gain[a] = pilot[a][l * n + c] / amplitude;
      found.emplace_back(power, std::move(tap));
    }
  }
  std::sort(found.begin(), found.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  if (static_cast<int>(found.size()) > max_taps) found.resize(max_taps);
  std::vector<Tap> taps;
  for (auto& f : found) taps.push_back(std::move(f.second));
  return taps;
}

// Solves (H^H H + noise_var I) s = H^H r by conjugate gradients.
inline CVec lmmse_equalize(const DelayDopplerOperator& h, const std::vector<CVec>& r,
                           double noise_var, int max_iter, double tolerance = 1e-3) {
  CVec residual = h.adjoint(r);
  CVec s(residual.size()), p = residual;
  double rho = 0.0;
  for (const cd& v : residual) rho += std::norm(v);
  const double stop = rho * tolerance * tolerance;
  for (int it = 0; it < max_iter && rho > stop && rho > 0.0; ++it) {
    CVec ap = h.adjoint(h.apply(p));
    double curvature = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
      ap[i] += noise_var * p[i];
      curvature += std::real(std::conj(p[i]) * ap[i]);
    }
    const double alpha = rho / curvature;
    double next = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
      s[i] += alpha * p[i];
      residual[i] -= alpha * ap[i];
      next += std::norm(residual[i]);
    }
    const double beta = next / rho;
    for (size_t i = 0; i < p.size(); ++i) p[i] = residual[i] + beta * p[i];
    rho = next;
  }
  return s;
}

}  // namespace isac
