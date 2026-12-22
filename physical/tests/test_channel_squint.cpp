// Author: Rajib Dash
#include <gtest/gtest.h>

#include "dds_generator.hpp"

using namespace isac;

TEST(BeamSquint, VanishesAtCarrierAndGrowsLinearlyWithOffset) {
  const double fc = 140e9, angle = 0.7;
  EXPECT_NEAR(std::arg(steering(1, angle, 0.0, fc)), kPi * std::sin(angle), 1e-12);
  for (double offset : {-2e9, 1e9, 4e9}) {
    const cd ratio = steering(7, angle, offset, fc) / steering(7, angle, 0.0, fc);
    EXPECT_NEAR(std::arg(ratio), kPi * 7 * std::sin(angle) * offset / fc, 1e-12);
  }
}

TEST(BeamSquint, WideSubThzBandLosesBeamGainNarrowBandDoesNot) {
  const double angle = 0.9;
  EXPECT_NEAR(std::abs(beam_gain(64, angle, angle, 0.0, 140e9)), 8.0, 1e-9);
  EXPECT_LT(std::abs(beam_gain(64, angle, angle, 4e9, 140e9)), 4.0);
  EXPECT_NEAR(std::abs(beam_gain(4, angle, angle, 0.96e6, 3.5e9)), 2.0, 1e-5);
}

TEST(Doppler, OperatorAppliesExpectedPhaseAndDelay) {
  const int len = 64, delay = 3, doppler = 5;
  const CVec s(len, cd{1.0, 0.0});
  const auto r = DelayDopplerOperator({{delay, doppler, {cd{1.0, 0.0}}}}, len, 1).apply(s);
  for (int q = 0; q < len; ++q) {
    const cd expected = std::polar(1.0, 2.0 * kPi * doppler * (q - delay) / len);
    EXPECT_NEAR(std::abs(r[0][q] - expected), 0.0, 1e-9);
  }
}

TEST(Doppler, AdjointMatchesForwardOperator) {
  const int len = 32;
  const DelayDopplerOperator h(
      {{0, 0, {{1.0, 0.2}, {0.3, -1.0}}}, {4, -3, {{0.5, 0.5}, {-0.2, 0.1}}}}, len, 2);
  CVec x(len);
  std::vector<CVec> y(2, CVec(len));
  for (int i = 0; i < len; ++i) {
    x[i] = std::polar(1.0 + i % 3, 0.7 * i);
    y[0][i] = std::polar(0.5 + i % 2, -1.3 * i);
    y[1][i] = std::polar(1.0, 2.1 * i);
  }
  const auto hx = h.apply(x);
  const auto hy = h.adjoint(y);
  cd left{}, right{};
  for (int i = 0; i < len; ++i) {
    left += std::conj(y[0][i]) * hx[0][i] + std::conj(y[1][i]) * hx[1][i];
    right += std::conj(hy[i]) * x[i];
  }
  EXPECT_NEAR(std::abs(left - right), 0.0, 1e-9);
}

TEST(Geometry, BistaticDelayAndDopplerFollowEquationSix) {
  EXPECT_NEAR(bistatic_delay(100.0, 200.0), 300.0 / kLightSpeed, 1e-18);
  EXPECT_NEAR(bistatic_doppler(20.0, 3.5e9, 0.3, 0.3, 0.3), 20.0 * 3.5e9 / kLightSpeed, 1e-9);
}

TEST(Config, RejectsAliasedDopplerAndBadPilotStride) {
  SimConfig c;
  EXPECT_NO_THROW(c.validate());
  c.max_speed_mps = 80.0;
  EXPECT_THROW(c.validate(), std::invalid_argument);
  c = SimConfig{};
  c.waveform = "ofdm";
  c.pilot_stride = 8;  // 64 / 8 = 8 delay bins < 11 needed
  EXPECT_THROW(c.validate(), std::invalid_argument);
}
