// Author: Rajib Dash
// Wideband multi-user channel: TDL power profiles, ULA steering with beam squint,
// Doppler, LoS blockage, and the cyclic delay/Doppler operator of paper Eq. (4).
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace isac {

using cd = std::complex<double>;
using CVec = std::vector<cd>;

constexpr double kPi = 3.14159265358979323846;
constexpr double kLightSpeed = 299792458.0;

inline int wrap(long long value, int size) {
  const long long r = value % size;
  return static_cast<int>(r < 0 ? r + size : r);
}

// One propagation path. Delay and Doppler are integer grid indices, as in the paper.
struct Path {
  int delay = 0;
  int doppler = 0;
  double aoa = 0.0;  // theta_p [rad]
  double aod = 0.0;  // phi_p [rad]
  cd gain{1.0, 0.0};
};

// A path as seen at the receive array: one complex gain per RX antenna.
struct Tap {
  int delay = 0;
  int doppler = 0;
  CVec gain;
};

// Phase of ULA element `ant` (half-wavelength spacing at the carrier) for a
// subcarrier offset from the carrier by `freq_offset`. With freq_offset = 0 this is
// the exp(j*pi*n*sin(angle)) term of Eq. (4); otherwise it includes beam squint.
inline cd steering(int ant, double angle, double freq_offset, double carrier_hz) {
  return std::polar(1.0, kPi * ant * std::sin(angle) * (1.0 + freq_offset / carrier_hz));
}

// Gain of a beam matched to `beam_angle` on `active` TX antennas, towards `angle`.
inline cd beam_gain(int active, double beam_angle, double angle, double freq_offset,
                    double carrier_hz) {
  cd sum{0.0, 0.0};
  for (int n = 0; n < active; ++n) {
    sum += steering(n, angle, freq_offset, carrier_hz) *
           std::conj(steering(n, beam_angle, 0.0, carrier_hz));
  }
  return sum / std::sqrt(static_cast<double>(active));
}

// Bistatic geometry, Eq. (6).
inline double bistatic_delay(double range_tx, double range_rx) {
  return (range_tx + range_rx) / kLightSpeed;
}
inline double bistatic_doppler(double speed, double carrier_hz, double heading, double aoa,
                               double aod) {
  return speed / kLightSpeed * carrier_hz * std::cos(heading - (aoa + aod) / 2.0) *
         std::cos((aoa - aod) / 2.0);
}

// (normalized delay, power dB) from 3GPP TR 38.901 Tables 7.7.2-2 and 7.7.2-3.
inline const std::vector<std::pair<double, double>>& tdl_profile(const std::string& name) {
  static const std::vector<std::pair<double, double>> b = {
      {0.0, 0.0},      {0.1072, -2.2},  {0.2155, -4.0}, {0.2095, -3.2},  {0.2870, -9.8},
      {0.2986, -1.2},  {0.3752, -3.4},  {0.5055, -5.2}, {0.3681, -7.6},  {0.3697, -3.0},
      {0.5700, -8.9},  {0.5283, -9.0},  {1.1021, -4.8}, {1.2756, -5.7},  {1.5474, -7.5},
      {1.7842, -1.9},  {2.0169, -7.6},  {2.8294, -12.2}, {3.0219, -9.8}, {3.6187, -11.4},
      {4.1067, -14.9}, {4.2790, -9.2},  {4.7834, -11.3}};
  static const std::vector<std::pair<double, double>> c = {
      {0.0, -4.4},     {0.2099, -1.2},  {0.2219, -3.5},  {0.2329, -5.2},  {0.2176, -2.5},
      {0.6366, 0.0},   {0.6448, -2.2},  {0.6560, -3.9},  {0.6584, -7.4},  {0.7935, -7.1},
      {0.8213, -10.7}, {0.9336, -11.1}, {1.2285, -5.1},  {1.3083, -6.8},  {2.1704, -8.7},
      {2.7105, -13.2}, {4.2589, -13.9}, {4.6003, -13.9}, {5.4902, -15.8}, {5.6077, -17.1},
      {6.3065, -16.0}, {6.6374, -15.7}, {7.0427, -21.6}, {8.6523, -22.8}};
  if (name == "TDL-B") return b;
  if (name == "TDL-C") return c;
  throw std::invalid_argument("unknown channel profile '" + name + "' (use TDL-B or TDL-C)");
}

// Power of the profile tap nearest to a normalized delay.
inline double tdl_power_db(const std::string& name, double normalized_delay) {
  const auto& taps = tdl_profile(name);
  const auto it = std::min_element(taps.begin(), taps.end(), [&](const auto& a, const auto& b) {
    return std::abs(a.first - normalized_delay) < std::abs(b.first - normalized_delay);
  });
  return it->second;
}

// r[a][q] = sum_p g_p[a] exp(j 2 pi k_p (q - l_p) / MN) s[(q - l_p) mod MN],
// i.e. (sum_p g_p Pi^{l_p} Delta^{k_p}) s, the channel of Eq. (3)-(4).
class DelayDopplerOperator {
 public:
  DelayDopplerOperator(std::vector<Tap> taps, int length, int n_rx)
      : taps_(std::move(taps)), len_(length), n_rx_(n_rx), roots_(length) {
    for (int q = 0; q < len_; ++q) roots_[q] = std::polar(1.0, 2.0 * kPi * q / len_);
  }

  std::vector<CVec> apply(const CVec& s) const {
    std::vector<CVec> r(n_rx_, CVec(len_));
    CVec rotated(len_);
    for (const Tap& t : taps_) {
      for (int q = 0; q < len_; ++q) rotated[q] = s[q] * root(t.doppler, q);
      for (int a = 0; a < n_rx_; ++a) {
        const cd g = t.gain[a];
        int out = wrap(t.delay, len_);
        for (int q = 0; q < len_; ++q) {
          r[a][out] += g * rotated[q];
          if (++out == len_) out = 0;
        }
      }
    }
    return r;
  }

  CVec adjoint(const std::vector<CVec>& r) const {
    CVec s(len_), acc(len_);
    for (const Tap& t : taps_) {
      std::fill(acc.begin(), acc.end(), cd{});
      for (int a = 0; a < n_rx_; ++a) {
        const cd g = std::conj(t.gain[a]);
        int in = wrap(t.delay, len_);
        for (int q = 0; q < len_; ++q) {
          acc[q] += g * r[a][in];
          if (++in == len_) in = 0;
        }
      }
      for (int q = 0; q < len_; ++q) s[q] += acc[q] * std::conj(root(t.doppler, q));
    }
    return s;
  }

 private:
  cd root(int doppler, int q) const {
    return roots_[wrap(static_cast<long long>(doppler) * q, len_)];
  }

  std::vector<Tap> taps_;
  int len_;
  int n_rx_;
  CVec roots_;
};

}  // namespace isac
