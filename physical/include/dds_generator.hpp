// Author: Rajib Dash
// Multi-user ISAC signal generator producing labelled delay-Doppler-spatial cubes.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "dds_processor.hpp"
#include "ofdm_channel.hpp"

namespace isac {

struct SimConfig {
  // Waveform and grid
  std::string waveform = "ofdm";  // "ofdm" (README resource grid) or "otfs" (paper)
  double carrier_hz = 3.5e9;
  double subcarrier_spacing_hz = 30e3;
  int n_subcarriers = 64;  // paper M, delay bins
  int n_symbols = 32;      // paper N, Doppler bins
  int symbol_stride = 24;  // spacing of sampled symbols; stretches the observation time
  int n_rx = 4;
  int n_tx = 4;
  int n_tx_active = 1;  // TX elements forming the beam (fewer = wider, no nulls)
  int modulation_order = 32;
  double pilot_boost_db = 20.0;  // OTFS embedded-pilot power over a data symbol
  int pilot_stride = 4;          // OFDM DMRS/sensing comb spacing in subcarriers
  int control_symbols = 2;       // leading OFDM symbols carrying QPSK control (PDCCH)
  // Channel
  std::string channel_profile = "TDL-C";
  double delay_spread_s = 600e-9;
  int max_delay_bin = 10;
  double target_offset_db = -3.0;   // target power relative to the LoS path
  double min_target_power_db = -15.0;
  double blockage_probability = 0.0;
  double blockage_loss_db = 20.0;
  // Users
  int n_users = 3;         // moving users/targets, one NLoS path each
  int n_report = 3;        // targets reported in the labels (nearest first)
  double min_speed_mps = 0.0;
  double max_speed_mps = 20.0;
  // Receiver
  double snr_min_db = 0.0;
  double snr_max_db = 10.0;
  double false_alarm = 1e-5;
  int equalizer_iterations = 30;

  void validate() const;
  double frame_duration_s() const;
  double range_resolution_m() const;       // bistatic range per delay bin
  double velocity_resolution_mps() const;  // radial velocity per Doppler bin
  int min_doppler_bin() const;
  int max_doppler_bin() const;
};

struct Sample {
  std::vector<float> cube;       // [2][n_rx][M][N] received signal, unit noise variance
  std::vector<float> equalized;  // [2][M][N] LMMSE symbol estimates
  std::vector<int64_t> labels;   // [M][N] constellation index, -1 where no data is sent
  std::vector<float> delay_bins, doppler_bins, aoa_rad, gain_db;  // [n_report] ground truth
  std::vector<float> est_delay_bins, est_doppler_bins;            // [n_report] peak detector
  float snr_db = 0.0f;
  bool blocked = false;
  // Receiver-side telemetry: [paths found, LoS power share, max |Doppler| bin, RMS delay bin]
  std::vector<float> telemetry;
};

// Gray-mapped rectangular QAM with unit average power; index bits are the label bits.
CVec constellation(int order);

class MultiUserDDSGenerator {
 public:
  explicit MultiUserDDSGenerator(SimConfig config);
  const SimConfig& config() const { return cfg_; }
  Sample generate(uint64_t seed) const;
  // Independent samples; output does not depend on the number of threads.
  std::vector<Sample> generate_batch(int batch, uint64_t seed, int threads) const;

 private:
  SimConfig cfg_;
  CVec points_;
};

}  // namespace isac
