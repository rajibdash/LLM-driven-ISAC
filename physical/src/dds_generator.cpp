// Author: Rajib Dash
#include "dds_generator.hpp"

#include <atomic>
#include <exception>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>

namespace isac {
namespace {

uint64_t mix_seed(uint64_t seed, uint64_t index) {  // splitmix64
  uint64_t z = seed * 0x9E3779B97F4A7C15ULL + (index + 1) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

double db_to_amplitude(double db) { return std::pow(10.0, db / 20.0); }

void require(bool ok, const char* message) {
  if (!ok) throw std::invalid_argument(message);
}

}  // namespace

void SimConfig::validate() const {
  require(waveform == "otfs" || waveform == "ofdm", "waveform must be 'otfs' or 'ofdm'");
  require(is_power_of_two(n_subcarriers) && is_power_of_two(n_symbols),
          "n_subcarriers and n_symbols must be powers of two");
  require(n_symbols >= 4, "n_symbols must be at least 4");
  require(carrier_hz > 0 && subcarrier_spacing_hz > 0 && symbol_stride >= 1 && delay_spread_s > 0,
          "carrier, spacing, stride and delay spread must be positive");
  require(n_rx >= 1 && n_tx >= 1 && n_tx_active >= 1 && n_tx_active <= n_tx,
          "need n_rx >= 1 and 1 <= n_tx_active <= n_tx");
  require(max_delay_bin >= 1 && n_users >= 1 && n_users <= max_delay_bin,
          "n_users must be in [1, max_delay_bin]: users occupy distinct delay bins");
  require(n_report >= 1 && n_report <= n_users, "n_report must be in [1, n_users]");
  require(blockage_probability >= 0 && blockage_probability <= 1,
          "blockage_probability must be in [0, 1]");
  require(false_alarm > 0 && false_alarm < 1, "false_alarm must be in (0, 1)");
  require(snr_min_db <= snr_max_db, "snr_min_db must not exceed snr_max_db");
  require(min_speed_mps >= 0 && min_speed_mps <= max_speed_mps, "invalid speed range");
  require(max_doppler_bin() < n_symbols / 2,
          "max speed aliases in Doppler: reduce symbol_stride or raise n_symbols");
  require(2 * max_delay_bin + 1 < n_subcarriers,
          "guard region (2*max_delay_bin+1 rows) leaves no room for data");
  if (waveform == "ofdm") {
    require(pilot_stride >= 2 && is_power_of_two(pilot_stride) &&
                n_subcarriers / pilot_stride > max_delay_bin,
            "pilot_stride must be a power of two >= 2 with n_subcarriers/pilot_stride > "
            "max_delay_bin");
    require(control_symbols >= 0 && control_symbols < n_symbols,
            "control_symbols must be in [0, n_symbols)");
  }
  tdl_profile(channel_profile);
  constellation(modulation_order);
}

double SimConfig::frame_duration_s() const {
  return static_cast<double>(n_symbols) * symbol_stride / subcarrier_spacing_hz;
}
double SimConfig::range_resolution_m() const {
  return kLightSpeed / (n_subcarriers * subcarrier_spacing_hz);
}
double SimConfig::velocity_resolution_mps() const {
  return kLightSpeed / carrier_hz / frame_duration_s();
}
int SimConfig::min_doppler_bin() const {
  return static_cast<int>(std::lround(min_speed_mps / velocity_resolution_mps()));
}
int SimConfig::max_doppler_bin() const {
  return static_cast<int>(std::lround(max_speed_mps / velocity_resolution_mps()));
}

CVec constellation(int order) {
  int bits = 0;
  while ((1 << bits) < order) ++bits;
  require(order >= 4 && order <= 1024 && (1 << bits) == order,
          "modulation_order must be a power of two in [4, 1024]");
  const int q_bits = bits / 2, i_bits = bits - q_bits;
  const auto level = [](int gray, int n_bits) {
    int binary = 0;
    for (int g = gray; g; g >>= 1) binary ^= g;
    return 2.0 * binary - ((1 << n_bits) - 1);
  };
  CVec points(order);
  double power = 0.0;
  for (int i = 0; i < order; ++i) {
    points[i] = {level(i >> q_bits, i_bits), level(i & ((1 << q_bits) - 1), q_bits)};
    power += std::norm(points[i]);
  }
  const double scale = 1.0 / std::sqrt(power / order);
  for (cd& p : points) p *= scale;
  return points;
}

MultiUserDDSGenerator::MultiUserDDSGenerator(SimConfig config) : cfg_(std::move(config)) {
  cfg_.validate();
  points_ = constellation(cfg_.modulation_order);
}

Sample MultiUserDDSGenerator::generate(uint64_t seed) const {
  const int m = cfg_.n_subcarriers, n = cfg_.n_symbols, mn = m * n, n_rx = cfg_.n_rx;
  const int lmax = cfg_.max_delay_bin;
  const bool otfs = cfg_.waveform == "otfs";
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::normal_distribution<double> gauss(0.0, 1.0);
  const auto uniform = [&](double lo, double hi) { return lo + (hi - lo) * unit(rng); };

  Sample out;
  const double snr_db = uniform(cfg_.snr_min_db, cfg_.snr_max_db);
  const double noise_var = std::pow(10.0, -snr_db / 10.0);
  out.snr_db = static_cast<float>(snr_db);
  out.blocked = unit(rng) < cfg_.blockage_probability;

  // Paths: LoS at delay 0 plus one reflection per user at distinct delays.
  std::vector<int> bins(lmax);
  std::iota(bins.begin(), bins.end(), 1);
  std::shuffle(bins.begin(), bins.end(), rng);
  bins.resize(cfg_.n_users);
  std::sort(bins.begin(), bins.end());

  std::vector<Path> paths(1);
  const double max_angle = kPi / 3.0;
  paths[0].aoa = uniform(-max_angle, max_angle);
  paths[0].aod = uniform(-max_angle, max_angle);
  paths[0].gain = std::polar(1.0, uniform(0.0, 2.0 * kPi));
  const double delay_step = 1.0 / (m * cfg_.subcarrier_spacing_hz) / cfg_.delay_spread_s;
  std::uniform_int_distribution<int> speed_bin(cfg_.min_doppler_bin(), cfg_.max_doppler_bin());
  for (int bin : bins) {
    Path p;
    p.delay = bin;
    p.doppler = speed_bin(rng) * (unit(rng) < 0.5 ? -1 : 1);
    p.aoa = uniform(-max_angle, max_angle);
    p.aod = uniform(-max_angle, max_angle);
    const double db = std::max(cfg_.min_target_power_db,
                               tdl_power_db(cfg_.channel_profile, bin * delay_step)) +
                      cfg_.target_offset_db + 2.0 * gauss(rng);
    p.gain = std::polar(db_to_amplitude(db), uniform(0.0, 2.0 * kPi));
    paths.push_back(p);
  }

  // Beam towards the LoS; normalize received power before any blockage.
  const double beam = paths[0].aod;
  const auto tx_gain = [&](const Path& p, double freq_offset) {
    return beam_gain(cfg_.n_tx_active, beam, p.aod, freq_offset, cfg_.carrier_hz);
  };
  double power = 0.0;
  for (const Path& p : paths) power += std::norm(p.gain * tx_gain(p, 0.0));
  for (Path& p : paths) p.gain /= std::sqrt(power);
  if (out.blocked) paths[0].gain *= db_to_amplitude(-cfg_.blockage_loss_db);

  for (int i = 1; i <= cfg_.n_report; ++i) {
    const Path& p = paths[i];
    out.delay_bins.push_back(static_cast<float>(p.delay));
    out.doppler_bins.push_back(static_cast<float>(p.doppler));
    out.aoa_rad.push_back(static_cast<float>(p.aoa));
    out.gain_db.push_back(
        static_cast<float>(20.0 * std::log10(std::abs(p.gain * tx_gain(p, 0.0)) + 1e-6)));
  }

  // Symbols, pilots and the received grid.
  out.labels.assign(mn, -1);
  CVec grid(mn);
  std::uniform_int_distribution<int> symbol(0, cfg_.modulation_order - 1);
  const auto is_data = [&](int row) {
    return otfs ? row > 2 * lmax : row % cfg_.pilot_stride != 0;
  };
  for (int l = 0; l < m; ++l) {
    if (!is_data(l)) continue;
    for (int k = 0; k < n; ++k) {
      if (!otfs && k < cfg_.control_symbols) {  // control REs load the grid but carry no label
        grid[l * n + k] = std::polar(1.0, kPi / 2.0 * std::floor(4.0 * unit(rng)) + kPi / 4.0);
        continue;
      }
      const int s = symbol(rng);
      out.labels[l * n + k] = s;
      grid[l * n + k] = points_[s];
    }
  }
  const double noise_scale = std::sqrt(noise_var / 2.0);
  const auto noise = [&] { return cd{noise_scale * gauss(rng), noise_scale * gauss(rng)}; };

  std::vector<CVec> cube(n_rx, CVec(mn));               // what the encoder sees
  std::vector<CVec> pilot(n_rx, CVec((lmax + 1) * n));  // de-rotated pilot response
  std::vector<Tap> taps;
  CVec equalized(mn);

  if (otfs) {
    const double amplitude = db_to_amplitude(cfg_.pilot_boost_db);
    CVec pilot_grid(mn);
    pilot_grid[lmax * n + n / 2] = amplitude;
    const CVec s_pilot = otfs_modulate(pilot_grid, m, n);
    CVec s = otfs_modulate(grid, m, n);
    for (int q = 0; q < mn; ++q) s[q] += s_pilot[q];

    std::vector<Tap> truth;
    for (const Path& p : paths) {
      Tap t{p.delay, p.doppler, CVec(n_rx)};
      for (int a = 0; a < n_rx; ++a)
        t.gain[a] = p.gain * tx_gain(p, 0.0) * steering(a, p.aoa, 0.0, cfg_.carrier_hz);
      truth.push_back(std::move(t));
    }
    std::vector<CVec> r = DelayDopplerOperator(std::move(truth), mn, n_rx).apply(s);
    for (int a = 0; a < n_rx; ++a) {
      for (cd& v : r[a]) v += noise();
      cube[a] = otfs_demodulate(r[a], m, n);
      for (int l = 0; l <= lmax; ++l)
        for (int c = 0; c < n; ++c)
          pilot[a][l * n + c] = cube[a][(lmax + l) * n + c] *
                                std::polar(1.0, -2.0 * kPi * (c - n / 2) * lmax / mn);
    }
    taps = detect_taps(pilot, lmax, n, amplitude, noise_var, cfg_.false_alarm, 4 * lmax);
    const DelayDopplerOperator h(taps, mn, n_rx);
    const std::vector<CVec> known = h.apply(s_pilot);
    for (int a = 0; a < n_rx; ++a)
      for (int q = 0; q < mn; ++q) r[a][q] -= known[a][q];
    equalized = otfs_demodulate(
        lmmse_equalize(h, r, noise_var, cfg_.equalizer_iterations), m, n);
  } else {
    // CP-OFDM: per-subcarrier channel with beam squint, comb pilots, 2D-FFT sensing map.
    const int stride = cfg_.pilot_stride, mp = m / stride;
    std::vector<CVec> y(n_rx, CVec(mn));
    for (const Path& p : paths) {
      for (int f = 0; f < m; ++f) {
        const double offset = (f - m / 2) * cfg_.subcarrier_spacing_hz;
        const cd g = p.gain * tx_gain(p, offset) *
                     std::polar(1.0, -2.0 * kPi * wrap(static_cast<long long>(f) * p.delay, m) / m);
        for (int a = 0; a < n_rx; ++a) {
          const cd ga = g * steering(a, p.aoa, offset, cfg_.carrier_hz);
          for (int t = 0; t < n; ++t)
            y[a][f * n + t] +=
                ga * std::polar(1.0, 2.0 * kPi * wrap(static_cast<long long>(p.doppler) * t, n) / n);
        }
      }
    }
    for (int a = 0; a < n_rx; ++a) {
      for (int f = 0; f < m; ++f)
        for (int t = 0; t < n; ++t) {
          cd& v = y[a][f * n + t];
          v = v * (is_data(f) ? grid[f * n + t] : cd{1.0, 0.0}) + noise();
        }
      CVec comb(mp * n);
      for (int f = 0; f < mp; ++f)
        std::copy_n(y[a].begin() + static_cast<long>(f) * stride * n, n,
                    comb.begin() + static_cast<long>(f) * n);
      const CVec map = tf_to_delay_doppler(comb, mp, n);
      // Same layout as the OTFS cube: delay l, Doppler k at [lmax + l][N/2 + k].
      for (int l = 0; l <= lmax; ++l)
        for (int c = 0; c < n; ++c)
          cube[a][(lmax + l) * n + c] = pilot[a][l * n + c] = map[l * n + wrap(c - n / 2, n)];
    }
    taps = detect_taps(pilot, lmax, n, std::sqrt(static_cast<double>(mp) * n), noise_var,
                       cfg_.false_alarm, 4 * lmax);
    for (int f = 0; f < m; ++f)
      for (int t = 0; t < n; ++t) {
        cd matched{};
        double energy = noise_var;
        for (int a = 0; a < n_rx; ++a) {
          cd h{};
          for (const Tap& tap : taps)
            h += tap.gain[a] *
                 std::polar(1.0, 2.0 * kPi * (static_cast<double>(tap.doppler) * t / n -
                                              static_cast<double>(tap.delay) * f / m));
          matched += std::conj(h) * y[a][f * n + t];
          energy += std::norm(h);
        }
        equalized[f * n + t] = matched / energy;
      }
  }

  // Classical estimate: strongest Doppler per delay, strongest n_users delays, nearest first.
  // `taps` is sorted by power. Undetected targets fall back to the grid centre.
  std::vector<Tap> targets;
  double total = 0.0, los = 0.0, mean = 0.0, second = 0.0;
  int max_doppler = 0;
  for (const Tap& t : taps) {
    double w = 0.0;
    for (const cd& g : t.gain) w += std::norm(g);
    total += w;
    mean += w * t.delay;
    second += w * t.delay * t.delay;
    if (t.delay == 0) {
      los += w;
      continue;
    }
    max_doppler = std::max(max_doppler, std::abs(t.doppler));
    const bool seen = std::any_of(targets.begin(), targets.end(),
                                  [&](const Tap& o) { return o.delay == t.delay; });
    if (!seen && static_cast<int>(targets.size()) < cfg_.n_users) targets.push_back(t);
  }
  std::sort(targets.begin(), targets.end(),
            [](const Tap& a, const Tap& b) { return a.delay < b.delay; });
  for (int i = 0; i < cfg_.n_report; ++i) {
    const bool found = i < static_cast<int>(targets.size());
    out.est_delay_bins.push_back(found ? targets[i].delay : 0.5f * (lmax + 1));
    out.est_doppler_bins.push_back(found ? targets[i].doppler : 0.0f);
  }
  const double w = total > 0 ? total : 1.0;
  const double variance = second / w - (mean / w) * (mean / w);
  out.telemetry = {static_cast<float>(taps.size()), static_cast<float>(los / w),
                   static_cast<float>(max_doppler),
                   static_cast<float>(std::sqrt(std::max(0.0, variance)))};

  // Unit noise variance keeps the input scale independent of the SNR definition.
  const double scale = 1.0 / std::sqrt(noise_var);
  out.cube.resize(2u * n_rx * mn);
  out.equalized.resize(2u * mn);
  for (int a = 0; a < n_rx; ++a)
    for (int i = 0; i < mn; ++i) {
      out.cube[a * mn + i] = static_cast<float>(cube[a][i].real() * scale);
      out.cube[(n_rx + a) * mn + i] = static_cast<float>(cube[a][i].imag() * scale);
    }
  for (int i = 0; i < mn; ++i) {
    out.equalized[i] = static_cast<float>(equalized[i].real());
    out.equalized[mn + i] = static_cast<float>(equalized[i].imag());
  }
  return out;
}

std::vector<Sample> MultiUserDDSGenerator::generate_batch(int batch, uint64_t seed,
                                                          int threads) const {
  require(batch >= 1, "batch must be positive");
  if (threads <= 0) threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  threads = std::min(threads, batch);
  std::vector<Sample> out(batch);
  std::atomic<int> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto work = [&] {
    try {
      for (int i; (i = next.fetch_add(1)) < batch;) out[i] = generate(mix_seed(seed, i));
    } catch (...) {
      const std::lock_guard<std::mutex> lock(error_mutex);
      error = std::current_exception();
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  if (error) std::rethrow_exception(error);
  return out;
}

}  // namespace isac
