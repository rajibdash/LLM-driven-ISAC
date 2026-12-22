# Paper alignment

How this repository maps to the paper it is based on:

> Q. Cheng, Z. Shi, W. Yuan, D. Jayalath, Y. Ma, S. Li, D. W. K. Ng, "LLM-ISAC: A Large Language
> Model Empowered Integrated Sensing and Communication System," *IEEE GLOBECOM 2025*,
> pp. 4915-4920, doi: 10.1109/GLOBECOM59602.2025.11432346.

The authors' code and data are not public here, so this is an independent implementation. Where
the paper leaves something open, the choice made is listed below.

## Equations

| Paper | Topic | Code |
|---|---|---|
| Eq. (1)-(2) | OTFS modulation, rectangular pulses | `otfs_modulate` in `physical/include/dds_processor.hpp` |
| Eq. (3)-(4) | Multipath channel with cyclic delay and Doppler matrices | `DelayDopplerOperator`, `steering` in `physical/include/ofdm_channel.hpp` |
| Eq. (5) | Delay-Doppler input-output relation | `otfs_channel` binding, checked against explicit matrices in `test_cpp_python_bridge.py` |
| Eq. (6) | Bistatic delay and Doppler | `bistatic_delay`, `bistatic_doppler` (tested helpers; see "Range and velocity" below) |
| Eq. (7)-(9) | Delay-Doppler attention with bias B_dd | `DelayDopplerAttention` in `aimlops/models/dds_transformer.py` |
| Eq. (10)-(11) | Spatial attention with log D | `SpatialAttention` |
| Eq. (12) | Encoder output normalization | `DDSTransformer.norm` |
| Fig. 3 | ISAC-specific context prompt | `to_text` in `aimlops/agents/prompt_constructor.py` |
| Eq. (13)-(14) | Dual-path cross-attention, gated fusion | `aimlops/models/cross_modal_fusion.py` |
| Eq. (15) | LoRA | `aimlops/models/lora.py` |
| Eq. (16)-(17) | Range, velocity and symbol outputs | `aimlops/models/heads.py` |
| Eq. (18) | Joint loss | `joint_loss` in `aimlops/training/common.py` |
| Figs. 4-7 | NMSE, BER and generalization plots | `aimlops/evaluation/plot_results.py` |

## Settings

| Parameter | Paper | `sim_env_paper_table1.yaml` | `sim_env_nominal.yaml` (default) |
|---|---|---|---|
| Waveform | OTFS | OTFS | OFDM, or OTFS with `--waveform otfs` |
| Carrier | 3.5 GHz | 3.5 GHz | 3.5 GHz |
| Subcarriers M x symbols N | 128 x 512 | 128 x 512 | 64 x 32, every 24th symbol |
| Bandwidth | not stated | 1.92 MHz (15 kHz assumed) | 1.92 MHz |
| MIMO | 4 x 4 | 4 x 4 | 4 x 4 |
| Modulation | 32QAM | 32QAM | 32QAM |
| Targets | 8 | 8 | 3 |
| Training channel, speed | TDL-C, up to 20 m/s | same | same |
| Unseen channel, speed | TDL-B, 20-40 m/s | - | `paper_unseen` scenario |
| Max delay index | 10 | 10 | 10 |
| LLM | LLaMA-3-8B | LLaMA-3-8B (`train_paper.yaml`) | DistilGPT-2 (`train_poc.yaml`) |
| Training | 200 epochs, batch 64, lr 1e-3 | same | 600 steps, batch 32, lr 1e-3 |

The full-size configuration loads and validates, but it has **not** been trained here.

## README design versus paper

| Topic | README design | Paper | In this repository |
|---|---|---|---|
| Waveform | OFDM grid with PDCCH, DMRS, PDSCH | OTFS | Both; the default is OFDM |
| Carrier | 140 GHz with beam squint | 3.5 GHz | 3.5 GHz default, `sub_thz` test scenario |
| LLM adaptation | Frozen LLM, train the projector only | Frozen LLM with LoRA | LoRA, as in the paper |
| Outputs | AoA, velocity, channel gain | Range, velocity, symbols | All of them; AoA and gain are auxiliary outputs |
| Encoder input | 3D patch embedding | Every cell is a token | Patch embedding (cell-level attention is quadratic in M x N) |
| Slow loop | Agents, tools, drift monitor | Not covered | Implemented in `aimlops/agents/` |

## Choices the paper leaves open

- **Pilots.** The paper does not describe them, yet symbols cannot be detected through an unknown
  channel without a reference. OTFS uses one embedded pilot with a full Doppler guard. OFDM uses a
  comb of pilot subcarriers whose 2D-FFT gives the delay-Doppler map. Both produce the same cube
  layout: the response of a path at delay `l`, Doppler `k` is at `[max_delay_bin + l, N/2 + k]`.
- **Symbol detection.** Every model that detects symbols starts from the LMMSE equalizer in the C++
  engine and learns a correction. Detecting 32QAM from the raw cube alone is not attempted.
- **Eq. (14)** concatenates signal and prompt features of different lengths. The prompt-to-signal
  path first grounds the prompt in the signal; the result is averaged and appended to each token.
- **Eq. (15)** uses alpha as the scaling factor. The code uses `lora_alpha / lora_rank`, as in the
  LoRA paper.
- **Fig. 3** calls N subcarriers and M symbols; the text and Table I say the opposite. The prompt
  follows Table I.
- **Range and velocity** labels are drawn as integer delay and Doppler indices, as in Sec. IV-A, and
  converted with `range = c * tau` and `velocity = lambda * nu`. The bistatic angle factors of
  Eq. (6) are not applied, so velocity means the radial component.
- **TDL profiles** come from 3GPP TR 38.901, where they are defined; the paper cites TS 38.104.
- **Prompt statistics** (paths, delay spread, Doppler) are measured by the receiver, never taken
  from ground truth.
- **Data split.** Frames are simulated on demand. Training and test use disjoint seeds instead of the
  paper's 60/40 split of a stored dataset.

## Simplifications of the simulator

- With `symbol_stride > 1` the OTFS channel keeps the matrix form of Eq. (4) on the reduced grid, so
  phase rotation inside one symbol is overstated compared with a physical signal.
- OFDM assumes a sufficient cyclic prefix and ignores inter-carrier interference.
- Beam squint is modelled in the OFDM path only.
- One data stream is beamformed over the transmit array; users are moving reflectors, each with one
  path. Noise variance is known to the receiver.
- Doppler aliasing is not simulated: a configuration whose speed exceeds the Doppler grid raises an error.

## Baselines

The compared networks are compact stand-ins, not the original authors' models:

| Name | Role in the paper's comparison | Difference |
|---|---|---|
| `cnn3d` | 3D-CNN [9], sensing only | Smaller, trained on this simulator |
| `conv_joint` | ISAC-NET [12], joint | Plain CNN instead of the unfolded model-driven network |
| `conv_comm` | SG-ODDM [10], communication only | CNN without adversarial training |
| `classical` | not in the paper | Pilot peak detector and LMMSE equalizer; needs no training |
