// Author: Rajib Dash
// Python module `isac_physical`.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dds_generator.hpp"

namespace py = pybind11;
using namespace isac;

namespace {

// Hands a buffer to NumPy without copying; the capsule frees it.
template <typename T>
py::array_t<T> to_numpy(std::vector<T>&& data, std::vector<py::ssize_t> shape) {
  auto* owned = new std::vector<T>(std::move(data));
  py::capsule free(owned, [](void* p) { delete static_cast<std::vector<T>*>(p); });
  return py::array_t<T>(std::move(shape), owned->data(), free);
}

template <typename T, typename Field>
std::vector<T> gather(const std::vector<Sample>& samples, Field field) {
  std::vector<T> all;
  all.reserve(samples.size() * field(samples[0]).size());
  for (const Sample& s : samples) all.insert(all.end(), field(s).begin(), field(s).end());
  return all;
}

py::dict batch_to_dict(const std::vector<Sample>& samples, const SimConfig& c) {
  const py::ssize_t b = static_cast<py::ssize_t>(samples.size());
  const py::ssize_t m = c.n_subcarriers, n = c.n_symbols, p = c.n_report;
  std::vector<float> snr;
  std::vector<uint8_t> blocked;
  for (const Sample& s : samples) {
    snr.push_back(s.snr_db);
    blocked.push_back(s.blocked);
  }
  py::dict d;
#define ISAC_FIELD(name, type, ...)                                                          \
  d[#name] = to_numpy(                                                                       \
      gather<type>(samples, [](const Sample& s) -> const std::vector<type>& { return s.name; }), \
      __VA_ARGS__)
  ISAC_FIELD(cube, float, {b, 2, c.n_rx, m, n});
  ISAC_FIELD(equalized, float, {b, 2, m, n});
  ISAC_FIELD(labels, int64_t, {b, m, n});
  ISAC_FIELD(delay_bins, float, {b, p});
  ISAC_FIELD(doppler_bins, float, {b, p});
  ISAC_FIELD(aoa_rad, float, {b, p});
  ISAC_FIELD(gain_db, float, {b, p});
  ISAC_FIELD(est_delay_bins, float, {b, p});
  ISAC_FIELD(est_doppler_bins, float, {b, p});
  ISAC_FIELD(telemetry, float, {b, 4});
#undef ISAC_FIELD
  d["snr_db"] = to_numpy(std::move(snr), {b});
  d["blocked"] = to_numpy(std::move(blocked), {b});
  return d;
}

CVec to_vec(const py::array_t<cd, py::array::c_style | py::array::forcecast>& a) {
  return CVec(a.data(), a.data() + a.size());
}

}  // namespace

PYBIND11_MODULE(isac_physical, m) {
  m.doc() = "Multi-user MIMO OTFS/OFDM ISAC simulator";
  py::class_<SimConfig>(m, "SimConfig")
      .def(py::init<>())
#define ISAC_RW(name) .def_readwrite(#name, &SimConfig::name)
      // clang-format off
      ISAC_RW(waveform) ISAC_RW(carrier_hz) ISAC_RW(subcarrier_spacing_hz)
      ISAC_RW(n_subcarriers) ISAC_RW(n_symbols) ISAC_RW(symbol_stride)
      ISAC_RW(n_rx) ISAC_RW(n_tx) ISAC_RW(n_tx_active) ISAC_RW(modulation_order)
      ISAC_RW(pilot_boost_db) ISAC_RW(pilot_stride) ISAC_RW(control_symbols) ISAC_RW(channel_profile)
      ISAC_RW(delay_spread_s) ISAC_RW(max_delay_bin) ISAC_RW(target_offset_db)
      ISAC_RW(min_target_power_db) ISAC_RW(blockage_probability) ISAC_RW(blockage_loss_db)
      ISAC_RW(n_users) ISAC_RW(n_report) ISAC_RW(min_speed_mps) ISAC_RW(max_speed_mps)
      ISAC_RW(snr_min_db) ISAC_RW(snr_max_db) ISAC_RW(false_alarm)
      ISAC_RW(equalizer_iterations)
      // clang-format on
#undef ISAC_RW
      .def("validate", &SimConfig::validate)
      .def_property_readonly("range_resolution_m", &SimConfig::range_resolution_m)
      .def_property_readonly("velocity_resolution_mps", &SimConfig::velocity_resolution_mps)
      .def_property_readonly("max_doppler_bin", &SimConfig::max_doppler_bin);

  py::class_<MultiUserDDSGenerator>(m, "MultiUserDDSGenerator")
      .def(py::init<SimConfig>(), py::arg("config"))
      .def(
          "generate_batch",
          [](const MultiUserDDSGenerator& g, int batch, uint64_t seed, int threads) {
            std::vector<Sample> samples;
            {
              py::gil_scoped_release release;
              samples = g.generate_batch(batch, seed, threads);
            }
            return batch_to_dict(samples, g.config());
          },
          py::arg("batch"), py::arg("seed"), py::arg("threads") = 0,
          "Simulate `batch` labelled frames; returns a dict of NumPy arrays.");

  m.def("constellation", [](int order) {
    return to_numpy(constellation(order), {static_cast<py::ssize_t>(order)});
  });
  m.def(
      "otfs_channel",
      [](const py::array_t<cd, py::array::c_style | py::array::forcecast>& x,
         const std::vector<int>& delays, const std::vector<int>& dopplers,
         const std::vector<cd>& gains) {
        if (x.ndim() != 2) throw std::invalid_argument("x must have shape [M, N]");
        if (delays.size() != dopplers.size() || delays.size() != gains.size())
          throw std::invalid_argument("delays, dopplers and gains must have equal length");
        const int rows = static_cast<int>(x.shape(0)), cols = static_cast<int>(x.shape(1));
        std::vector<Tap> taps;
        for (size_t i = 0; i < delays.size(); ++i)
          taps.push_back({delays[i], dopplers[i], {gains[i]}});
        const auto r = DelayDopplerOperator(taps, rows * cols, 1)
                           .apply(otfs_modulate(to_vec(x), rows, cols));
        return to_numpy(otfs_demodulate(r[0], rows, cols), {rows, cols});
      },
      py::arg("x"), py::arg("delays"), py::arg("dopplers"), py::arg("gains"),
      "Noise-free delay-Doppler input-output relation, Eq. (5), for one antenna pair.");
}
