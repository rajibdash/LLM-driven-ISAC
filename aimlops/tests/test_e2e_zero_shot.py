# Author: Rajib Dash
import json

import pytest

from aimlops.cli import main


@pytest.mark.parametrize("waveform", ["ofdm", "otfs"])
def test_full_pipeline(waveform, tmp_path):
    common = ["--train", "train_smoke.yaml", "--waveform", waveform, "--outputs", str(tmp_path)]
    assert main(["run-all", *common]) == 0
    report = json.loads((tmp_path / "results" / f"{waveform}.json").read_text())
    assert set(report["snr_sweep"]) == {"0", "10"}
    assert "paper_unseen" in report["scenarios"]
    assert ("sub_thz" in report["scenarios"]) == (waveform == "ofdm")
    methods = report["scenarios"]["nominal"]["methods"]
    assert {"range_nmse", "velocity_nmse", "ber"} <= set(methods["llm_isac"])
    assert "ber" not in methods["cnn3d"] and "range_nmse" not in methods["conv_comm"]
    # At 10 dB the classical receiver must work, whatever the (untrained) networks do.
    assert report["snr_sweep"]["10"]["classical"]["velocity_nmse"] < 0.1
    figures = list((tmp_path / "figures" / waveform).glob("*.png"))
    assert len(figures) == 7 and all(f.stat().st_size > 5000 for f in figures)


def test_evaluate_without_checkpoints_explains_itself(tmp_path):
    with pytest.raises(FileNotFoundError, match="train first"):
        main(["evaluate", "--train", "train_smoke.yaml", "--outputs", str(tmp_path)])
