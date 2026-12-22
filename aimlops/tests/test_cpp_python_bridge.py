# Author: Rajib Dash
import numpy as np
import pytest

import isac_physical
from aimlops.config import Environment, load_environment, load_scenarios


def reference_channel(x, delays, dopplers, gains):
    """Eq. (1)-(5) written with explicit matrices."""
    m, n = x.shape
    mn = m * n
    f_n = np.fft.fft(np.eye(n), norm="ortho")
    to_time = np.kron(f_n.conj().T, np.eye(m))
    shift = np.roll(np.eye(mn), 1, axis=0)  # forward cyclic shift
    h = sum(g * np.linalg.matrix_power(shift, l) @ np.diag(np.exp(2j * np.pi * k * np.arange(mn) / mn))
            for l, k, g in zip(delays, dopplers, gains))
    y = to_time.conj().T @ h @ to_time @ x.flatten(order="F")
    return y.reshape(m, n, order="F")


def test_channel_matches_matrix_reference():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 8)) + 1j * rng.normal(size=(16, 8))
    paths = [0, 2, 5], [0, 3, -2], [1.0, 0.4j, -0.3 + 0.1j]
    np.testing.assert_allclose(isac_physical.otfs_channel(x, *paths), reference_channel(x, *paths),
                               atol=1e-10)


def test_arrays_are_writable_views_with_expected_layout(source):
    raw = source.generator.generate_batch(3, 5)
    assert raw["cube"].shape == (3, 2, 4, 64, 32) and raw["cube"].dtype == np.float32
    assert raw["labels"].dtype == np.int64 and raw["labels"].max() < 32
    assert not raw["cube"].flags.owndata and raw["cube"].flags.writeable
    keep = raw["cube"]
    expected = keep.copy()
    del raw
    source.generator.generate_batch(3, 6)
    np.testing.assert_array_equal(keep, expected)  # buffer outlives the dict


def test_batches_are_reproducible_and_seeds_differ(source):
    a, b, c = (source.generator.generate_batch(4, s, t) for s, t in ((1, 1), (1, 4), (2, 4)))
    np.testing.assert_array_equal(a["cube"], b["cube"])
    assert not np.array_equal(a["cube"], c["cube"])


def test_noise_variance_is_one(env):
    """Rows no path can reach hold only noise, scaled to unit variance."""
    if env.sim["waveform"] != "otfs":
        pytest.skip("the OFDM cube has no signal-free rows")
    fixed = env.with_sim(snr_min_db=3.0, snr_max_db=3.0, max_speed_mps=0.0)
    cube = isac_physical.MultiUserDDSGenerator(fixed.sim_config()).generate_batch(16, 0)["cube"]
    # Static scene: pilot-only rows 10..20 carry signal in the centre Doppler column only.
    noise = np.delete(cube[:, :, :, 10:21], 16, axis=-1)
    assert (noise**2).sum(1).mean() == pytest.approx(1.0, abs=0.03)


def test_configs_load_and_bad_values_are_rejected():
    for waveform in ("ofdm", "otfs"):
        for scenario in load_scenarios("sim_env_unseen_shifts.yaml", waveform):
            scenario.sim_config()
    paper = load_environment("sim_env_paper_table1.yaml").sim_config()
    assert (paper.n_subcarriers, paper.n_symbols, paper.max_doppler_bin) == (128, 512, 8)
    with pytest.raises(ValueError, match="unknown sim parameter"):
        Environment("x", {"carier_hz": 1.0}).sim_config()
    with pytest.raises(ValueError, match="aliases"):
        Environment("x", {"max_speed_mps": 90.0}).sim_config()
    assert Environment("x", {"carrier_hz": "2.8e9"}).sim_config().carrier_hz == 2.8e9
