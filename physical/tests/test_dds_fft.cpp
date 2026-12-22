// Author: Rajib Dash
#include <gtest/gtest.h>

#include "dds_generator.hpp"

using namespace isac;

namespace {

SimConfig high_snr(const std::string& waveform) {
  SimConfig c;
  c.waveform = waveform;
  c.snr_min_db = c.snr_max_db = 35.0;
  return c;
}

double symbol_error_rate(const Sample& s, const CVec& points) {
  const size_t mn = s.labels.size();
  int errors = 0, total = 0;
  for (size_t i = 0; i < mn; ++i) {
    if (s.labels[i] < 0) continue;
    const cd x{s.equalized[i], s.equalized[mn + i]};
    size_t best = 0;
    for (size_t p = 1; p < points.size(); ++p)
      if (std::norm(x - points[p]) < std::norm(x - points[best])) best = p;
    errors += static_cast<int64_t>(best) != s.labels[i];
    ++total;
  }
  return static_cast<double>(errors) / total;
}

}  // namespace

TEST(Fft, RoundTripAndSingleTone) {
  CVec x(16);
  for (int i = 0; i < 16; ++i) x[i] = std::polar(1.0, 2.0 * kPi * 3 * i / 16);
  CVec y = x;
  fft(y, false);
  for (int i = 0; i < 16; ++i) EXPECT_NEAR(std::abs(y[i]), i == 3 ? 4.0 : 0.0, 1e-9);
  fft(y, true);
  for (int i = 0; i < 16; ++i) EXPECT_NEAR(std::abs(y[i] - x[i]), 0.0, 1e-9);
  CVec odd(12);
  EXPECT_THROW(fft(odd, false), std::invalid_argument);
}

TEST(DelayDopplerMap, PeakSitsAtPathDelayAndDoppler) {
  const int m = 32, n = 16, delay = 5, doppler = -3;
  CVec h(m * n);
  for (int f = 0; f < m; ++f)
    for (int t = 0; t < n; ++t)
      h[f * n + t] = std::polar(1.0, 2.0 * kPi * (double(doppler) * t / n - double(delay) * f / m));
  const CVec map = tf_to_delay_doppler(h, m, n);
  for (int l = 0; l < m; ++l)
    for (int k = 0; k < n; ++k)
      EXPECT_NEAR(std::abs(map[l * n + k]),
                  l == delay && k == n + doppler ? std::sqrt(m * n) : 0.0, 1e-9);
}

TEST(Otfs, ModulationRoundTrip) {
  CVec x(32 * 8);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::polar(1.0, 0.37 * i);
  const CVec y = otfs_demodulate(otfs_modulate(x, 32, 8), 32, 8);
  for (size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(std::abs(y[i] - x[i]), 0.0, 1e-9);
}

TEST(Constellation, UnitPowerAndGrayNeighbours) {
  for (int order : {4, 16, 32, 64}) {
    const CVec p = constellation(order);
    double power = 0.0, dmin = 1e9;
    for (const cd& v : p) power += std::norm(v);
    EXPECT_NEAR(power / order, 1.0, 1e-9);
    for (int i = 0; i < order; ++i)
      for (int j = 0; j < i; ++j) dmin = std::min(dmin, std::abs(p[i] - p[j]));
    for (int i = 0; i < order; ++i)
      for (int j = 0; j < i; ++j) {
        const int differing = i ^ j;
        if (std::abs(p[i] - p[j]) < dmin * 1.001) {
          EXPECT_EQ(differing & (differing - 1), 0);
        }
      }
  }
}

TEST(Detection, ThresholdMeetsFalseAlarmRate) {
  EXPECT_NEAR(detection_threshold(1, 1e-3), -std::log(1e-3), 1e-9);
}

class Waveform : public ::testing::TestWithParam<const char*> {};

TEST_P(Waveform, HighSnrRecoversTargetsAndSymbols) {
  const MultiUserDDSGenerator generator(high_snr(GetParam()));
  const CVec points = constellation(32);
  for (uint64_t seed = 0; seed < 5; ++seed) {
    const Sample s = generator.generate(seed);
    EXPECT_EQ(s.est_delay_bins, s.delay_bins);
    EXPECT_EQ(s.est_doppler_bins, s.doppler_bins);
    EXPECT_LT(symbol_error_rate(s, points), 0.02);
  }
}
INSTANTIATE_TEST_SUITE_P(Both, Waveform, ::testing::Values("otfs", "ofdm"));

TEST(ResourceGrid, OfdmSeparatesControlPilotAndDataElements) {
  const SimConfig c = high_snr("ofdm");
  const Sample s = MultiUserDDSGenerator(c).generate(1);
  for (int f = 0; f < c.n_subcarriers; ++f)
    for (int t = 0; t < c.n_symbols; ++t) {
      const bool data = f % c.pilot_stride != 0 && t >= c.control_symbols;
      EXPECT_EQ(s.labels[f * c.n_symbols + t] >= 0, data);
    }
}

TEST(Generator, BatchIsIndependentOfThreadCount) {
  const MultiUserDDSGenerator generator{SimConfig{}};
  const auto a = generator.generate_batch(6, 42, 1);
  const auto b = generator.generate_batch(6, 42, 4);
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(a[i].cube, b[i].cube);
    EXPECT_EQ(a[i].labels, b[i].labels);
  }
  EXPECT_NE(a[0].cube, a[1].cube);
}
