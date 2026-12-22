
<h1 align="center">LLM-driven-ISAC (PoC)</h1>

<p align="center">
  <b>A Large Language Model Empowered ISAC (Integrated Sensing and Communication) System.</b>
</p>

<p align="center">
  <a href="https://github.com/rajibdash/LLM-driven-ISAC/actions/workflows/ci_cpp_python_tests.yml"><img alt="CI workflow" src="https://img.shields.io/github/actions/workflow/status/rajibdash/LLM-driven-ISAC/ci_cpp_python_tests.yml?branch=main&amp;label=CI%20workflow&amp;logo=githubactions&amp;logoColor=white"></a>
  <a href="docker/"><img alt="Docker files" src="https://img.shields.io/badge/Docker-CPU%20%7C%20GPU-2496ED?logo=docker&amp;logoColor=white"></a>
  <a href="https://www.python.org/"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="https://en.cppreference.com/w/cpp/17"><img alt="C++17" src="https://img.shields.io/badge/C++-17-00599C?logo=cplusplus&amp;logoColor=white"></a>
  <a href="https://cmake.org/"><img alt="CMake" src="https://img.shields.io/badge/CMake-3.18+-064F8C?logo=cmake&amp;logoColor=white"></a>
  <a href="https://pybind11.readthedocs.io/"><img alt="pybind11" src="https://img.shields.io/badge/pybind11-2.12+-4B8BBE"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&amp;logoColor=white"></a>
  <a href="https://huggingface.co/docs/transformers"><img alt="Transformers" src="https://img.shields.io/badge/Transformers-4.40+-FFD21E?logo=huggingface&amp;logoColor=white"></a>
  <a href="https://numpy.org/"><img alt="NumPy" src="https://img.shields.io/badge/NumPy-1.24+-013243?logo=numpy&amp;logoColor=white"></a>
  <a href="https://matplotlib.org/"><img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-3.7+-11557C"></a>
  <a href="https://google.github.io/googletest/"><img alt="GoogleTest" src="https://img.shields.io/badge/GoogleTest-1.15.2-4285F4"></a>
  <a href="https://pytest.org/"><img alt="pytest" src="https://img.shields.io/badge/pytest-7.4+-0A9EDC?logo=pytest&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-green"></a>
</p>

<p align="center">
  <a href="#summaryabstarct">Summary</a> |
  <a href="#system-design-details-notes-repo-directory-and-simulation-ideas">System design</a> |
  <a href="#system-architecture">Architecture</a> |
  <a href="#implementation-status">Implementation status</a> |
  <a href="#repoproject-structure-draft">Project structure</a> |
  <a href="#getting-started">Getting started</a> |
  <a href="#tool-versions">Tool versions</a> |
  <a href="#ci-workflows">CI workflows</a> |
  <a href="#results">Results</a> |
  <a href="#project-information">Project information</a>
</p>

### Summary/Abstarct

In my understanding, today Deep learning (DL) Ops has become pivotal in advancing the ISAC systems with environmental 
drifts. However, though conventional DL models often require frequent updating or retraining to adapt to rapid changes 
in dynamic ISAC environments. In order to address those limitations, this repo work creatively proposes a large language 
model (LLM) based ISAC system, called __LLM-ISAC__, which can enable concurrent sensing-communication processing within 
an unified framework approach, with some enhanced generalization and environmental robustness. To realize LLM-ISAC, we 
compell to design a novel signal encoder to transform ISAC signals into LLM-compatible representations through a delay 
Doppler spatial transformer, thus enabling discriminative cross domain signal feature extraction for considered the
downstream tasks. Moreover, we might develop an innovative ISAC specific context prompt to construct structured machine 
readable prompts, dynamically guiding the LLM’s reasoning without retraining and ensuring robust generalization to 
unseen scenarios. To the best of knowledge, this is the first simulation work leveraging the property of LLM in ISAC 
systems. Extensive simulations will demonstrate that LLMI-ISAC achieves significant superiority in sensing accuracy gain, 
communication reliability, and environmental robustness, compared to state-of-the-art DL based ISAC methods. Hopefully, 
multi-user ISAC signals will be considered for simulation work of this PoC and plotting the performance graphs as well.

## System Design details, Notes, Repo directory and Simulation ideas

<mark>Coming soon...</mark>

### Reference paper

This PoC follows the paper in this repository, [LLM empowered-ISAC.pdf](LLM%20empowered-ISAC.pdf):

It is an independent implementation, not the authors' code. [docs/PAPER_ALIGNMENT.md](docs/PAPER_ALIGNMENT.md) maps every
equation to code and lists where the PoC differs from the paper.

### Paper model

```text
 received signal --> [1. Delay-Doppler-spatial encoder] --+
                      delay-Doppler attention, Eq. (8-9)  |
                      spatial attention, Eq. (10-12)      v
                                              [3. Cross-modal fusion] --> [4. Frozen LLM + LoRA] --> range, velocity (NMSE)
                                               two-way attention + gate    Eq. (15), task heads      symbols (BER)
                                               Eq. (13-14)            ^    Eq. (16-17)
 environment -----> [2. ISAC-specific context prompt, Fig. 3] --------+
```

1. **Signal encoder**: turns the delay-Doppler-spatial cube into tokens.
2. **Context prompt**: describes signal, channel, deployment and task goals as structured text.
3. **Fusion**: combines both with cross-attention and a gate driven by SNR and task weights.
4. **Multi-task decoder**: a frozen pre-trained LLM with trainable LoRA matrices, plus output layers. It is trained with the
   joint loss of Eq. (18).

### Waveforms

Both waveforms share the same models, scenarios and metrics. Select one with `--waveform`.

| | OFDM (default) | OTFS (paper) |
|---|---|---|
| Resource grid | PDCCH control, DMRS pilot comb, PDSCH data | Embedded pilot, Doppler guard, data |
| Sensing map | 2D-FFT of the pilot comb | Pilot response in the delay-Doppler domain |
| Equalizer | One-tap MMSE with antenna combining | LMMSE on the full delay-Doppler channel |
| Beam squint | Yes | No |

### Environments

| Scenario | Channel | Speed | Change from training |
|---|---|---|---|
| `nominal` (training) | TDL-C | 0-20 m/s | - |
| `paper_unseen` | TDL-B | 20-40 m/s | The paper's generalization test |
| `v2x_fast` | TDL-B | 40-50 m/s | Highway V2X |
| `blockage_60` | TDL-C | 0-20 m/s | LoS blocked in 60 % of frames |
| `users_8` | TDL-C | 0-20 m/s | 8 users instead of 3 |
| `combined` | TDL-B | 40-50 m/s | Speed, blockage and 8 users together |
| `sub_thz` (OFDM) | TDL-C | 0-20 m/s | 140 GHz carrier, 123 MHz bandwidth |

The default grid is a reduced version of the paper's Table I that trains on a CPU. The full 128 x 512 grid with LLaMA-3-8B is
in [configs/sim_env_paper_table1.yaml](configs/sim_env_paper_table1.yaml) and [configs/train_paper.yaml](configs/train_paper.yaml).

### System architecture

```text

+---------------------------------------------------------------------------------------------------+
|                             [C++ PHYSICAL LAYER & DSP ENGINE (module:physical/)]                  |
|                                                                                                   |
|  [Multi-User Sub-THz Channel] ---> [OFDM Resource Grid] ---> [2D-FFT Delay-Doppler-Spatial Cube]  |
|   - Beam Squint (140 GHz)           - Control (PDCCH)         - Tensor Shape: [2, M, N_c, N_s]    |
|   - V2X Doppler & LoS Blockage      - Pilot/Sensing (DMRS)    - Exposed via PyBind11 (Zero-Copy)  |
|                                     - Multi-User Data (PDSCH)                                     |
+-------------------------------------------------|-------------------------------------------------+
                                                  |  isac_physical (PyBind11 C++ <-> Python Bridge)
                                                  |  [NOTE: It is the compiled Python extension binary (.so / .pyd)
                                                  |  generated from the physical/ directory via CMakeLists.txt and
                                                  |  physical/src/pybind_wrapper.cpp]
                                                  v
+---------------------------------------------------------------------------------------------------+
|                           [PYTHON AI AGENTS & LLM-ISAC CORE (module: aimlops/)]                   |
|                                                                                                   |
|   [DDS Signal Cube] ---> [3D Patch-Embedding DDS-Transformer] ---> [Cross-Modal Signal Projector] |
|                                                                                  |                |
|   [Telemetry & KPIs] --> [Env Monitor Agent] --> [Context Prompt Builder] -------+                |
|                                                         |                        |                |
|                                                         v                        v                |
|                                         +-----------------------------------------------+         |
|                                         |     FROZEN LLM BACKBONE (Zero-Shot Core)      |         |
|                                         +-----------------------------------------------+         |
|                                                         |                                         |
|                          +------------------------------+------------------------------+          |
|                          v                                                             v          |
|          [Joint Sensing & CSI Output]                                 [PHY Tool Guardrails]       |
|           - User Azimuth (AoA) & Velocity                              - Pilot Subcarrier Stride  |
|           - Normalized Channel Gain                                    - Control/Data RE Ratio    |
+---------------------------------------------------------------------------------------------------+

```

---

The initial thinking is that LLMs cannot meet sub-millisecond physical layer (PHY)/L1 latency requirements. To build my 
LLM-ISAC Proof of Concept (PoC), the core architectural shift is moving away from conventional Deep Learning (DL) models 
that rely on continuous retraining (DL Ops) toward zero-shot cross-domain generalization.</br>

So, hopefully the system architecture would be splited decision making into two loops: 
* a) a fast C++ physical-layer execution engine and 
* b) a slower Python-based semantic and MLOps control plane.

### PoC System Architecture (CBT)

  * A Fast Loop for signal generation and DDS pre-processing (Sub-millisecond PHY Layer in C++): Which handles multi-user MIMO beamforming, OFDM waveform generation, channel estimation, and radar range Doppler processing using compiled PyTorch (LibTorch) or TensorRT models.
    
  * A Slow Loop (Semantic & MLOps Plane in Python): Which monitors high-level KPIs (communication SINR, radar Cramér-Rao Bound, target clutter changes). When unexpected environmental drift is detected, the LLM interprets telemetry, updates optimization weights, or triggers fine-tuning/re-deployment of the neural beamforming model. Also, helps in automated evaluation & performance plotting.

### Implementation status

How the design above maps to the code in this repository:

| Design element | Status | Where |
|---|---|---|
| Multi-user channel with Doppler, LoS blockage and beam squint | Done; one data stream, users are moving reflectors | `physical/include/ofdm_channel.hpp` |
| OFDM grid with PDCCH, DMRS and PDSCH | Done; OTFS added from the paper | `physical/src/dds_generator.cpp` |
| 2D-FFT delay-Doppler-spatial cube | Done | `physical/include/dds_processor.hpp` |
| `isac_physical` Python bridge | Done | `physical/src/pybind_wrapper.cpp` |
| DDS transformer, signal projector, frozen LLM | Done; LoRA added from the paper | `aimlops/models/` |
| Environment monitor, prompt builder, PHY tool guardrails | Done | `aimlops/agents/` |
| Range, velocity, AoA, channel gain and symbol outputs | Done | `aimlops/models/heads.py` |
| Automated evaluation and plots | Done | `aimlops/evaluation/` |
| LibTorch or TensorRT models in the fast loop | Not implemented; the models run in PyTorch | - |
| Radar Cramér-Rao bound as a KPI | Not implemented; the monitor uses paths, LoS share, Doppler and delay spread | - |
| Agent-triggered fine-tuning or re-deployment | Not implemented; the agent only changes PHY settings | - |

### Repo/Project structure (Draft)

```text

LLM-ISAC-PoC/
├── .github/                            # [CI/CD pipeline & GITHUB WORKFLOWS]
│   ├── workflows/
│   │   ├── ci_cpp_python_tests.yml     # Runs CMake build, CTest, & Pytest on every push/PR/commit
│   │   └── poc_benchmark_smoke.yml     # Runs a fast zero-shot benchmark & uploads plots as artifacts
│   └── PULL_REQUEST_TEMPLATE.md        # Checklist for PHYSICAL math, agent schema, & test coverage
|
├── docker/                             # [DOCKER PACKAGING & CONTAINERS]
│   ├── Dockerfile.gpu                  # CUDA + CMake + Eigen + PyTorch GPU runtime image
│   ├── Dockerfile.cpu                  # Lightweight CPU image for CI & local laptop testing
│   ├── docker-compose.yml              # One-command launch mounting ./outputs & HF cache
│   └── .dockerignore                   # Excludes build/, __pycache__/, and large checkpoints
│
├── pyproject.toml                      # [PYTHON PACKAGING] Defines `llm-isac` CLI executable
├── README.md                           # Architecture overview, setup, & reproduction guide to refer
├── CMakeLists.txt                      # Root CMake build file for C++ PHY & PyBind11 module
├── pytest.ini                          # Pytest configuration for Python unit & integration tests
├── requirements.txt                    # Python dependencies (torch, transformers, pybind11, pytest, etc.)
├── configs/
│   ├── sim_env_nominal.yaml            # Trained distribution (e.g., 3 users, low mobility, LoS) - what is load (low/high/moderate)? fullbuffer/periodicbuffer UEs
│   └── sim_env_unseen_shifts.yaml      # Out-of-distribution test sets (e.g., V2X >40 m/s, 60% blockage, 8 users) - need more unexpected drift consideration.
│
├── physical/                           # Fast C++ Multi-User MIMO-OFDM & DDS Signal Engine
│   ├── include/
│   │   ├── ofdm_channel.hpp            # Sub-THz/mmWave wideband channel (frequency, beam squint, Doppler, blockage)
│   │   └── dds_processor.hpp           # 2D-FFT Delay-Doppler & Spatial cube transformation
│   ├── src/
│   │   ├── dds_generator.cpp           # Multi-user ISAC signal synthesis & DDS cube generation
│   │   └── pybind_wrapper.cpp          # Exposes C++ MultiUserDDSGenerator to Python
│   └── tests/                          # [C++ TEST MODULE] GoogleTest / Catch2 PHY verification
│       ├── test_channel_squint.cpp     # Verifies sub-THz beam squint & Doppler phase accuracy
│       └── test_dds_fft.cpp            # Verifies 2D-FFT Delay-Doppler range/velocity peak extraction
│
├── aimlops/                            # Python LLM-ISAC Core, Agents, & Evaluation
│   ├── cli.py                          # [PYTHON EXECUTABLE] Unified `llm-isac` CLI entrypoint
│   ├── models/
│   │   ├── dds_transformer.py          # 3D Patch-Embedding Delay-Doppler-Spatial Transformer encoder
│   │   ├── llm_isac_backbone.py        # Frozen LLM + Cross-Modal Signal Projector
│   │   └── baseline_dl_isac.py         # Conventional DL-ISAC baseline (ResNet/Transformer)
│   │
│   ├── agents/                         # [AI AGENTS MODULE] Autonomous ISAC Reasoning & Orchestration
│   │   ├── semantic_isac_agent.py      # Core LLM agent interpreting DDS tokens + context prompts
│   │   ├── env_monitor_agent.py        # Detects unseen regime shifts (V2X velocity, blockage, user load)
│   │   ├── prompt_constructor.py       # Dynamically builds machine-readable JSON/XML context prompts
│   │   └── agent_tools.py              # Callable PHY tools (adjust beamwidth, pilot stride, waveform)
│   │
│   ├── training/
│   │   ├── stage1_pretrain_dds.py      # Self-supervised masked DDS reconstruction pre-training
│   │   ├── stage2_align_projector.py   # Trains only the signal projector while keeping LLM frozen
│   │   └── train_baseline_dl.py        # Trains conventional DL-ISAC on nominal data only
│   │
│   ├── evaluation/
│   │   ├── benchmark_zero_shot.py      # Evaluates LLM-ISAC Agent vs. DL-ISAC across unseen shifts
│   │   └── plot_results.py             # Generates Sensing RMSE, Sum-Rate robustness, & DDS figures
│   │
│   └── tests/                          # [PYTHON TEST MODULE] Pytest unit, agent, & E2E tests
│       ├── test_dds_encoder.py         # Verifies tensor shapes, patch embeddings, & gradient flow
│       ├── test_agent_reasoning.py     # Tests structured JSON schema adherence & tool-calling logic
│       ├── test_cpp_python_bridge.py   # Tests PyBind11 memory transfer & C++ <-> Python parity
│       └── test_e2e_zero_shot.py       # Smoke test running 1 full simulation step -> agent -> plot
│
├── scripts/
│   ├── build_cpp.sh                    # Compiles C++ PHY engine and C++ unit tests
│   ├── run_all_tests.sh                # Executes both CTest (C++) and Pytest (Python) suites
│   └── run_full_poc.sh                 # End-to-end pipeline: build -> train -> evaluate -> plot
│
└── outputs/
    ├── checkpoints/                    # Saved DDS encoder & projector weights
    └── figures/                        # Output JPEG/PNG/PDF plots (RMSE vs SINR, Robustness bars, DDS maps)

```

### Additional files

Files added beyond the draft structure above:

| File | Purpose |
|---|---|
| `physical/include/dds_generator.hpp` | Declares `SimConfig` and `MultiUserDDSGenerator` |
| `aimlops/config.py`, `data.py`, `metrics.py` | Configuration, simulated batches, NMSE/BER/rate |
| `aimlops/models/cross_modal_fusion.py`, `lora.py`, `heads.py` | Paper Eq. (13)-(17) |
| `aimlops/training/common.py` | Joint loss, optimizer loop, checkpoints |
| `aimlops/tests/test_metrics.py`, `conftest.py` | Metric tests and shared fixtures |
| `configs/sim_env_paper_table1.yaml`, `train_poc.yaml`, `train_paper.yaml`, `train_smoke.yaml` | Paper-scale environment and training settings |
| `docs/PAPER_ALIGNMENT.md` | Equation-to-code map, assumptions, differences |
| `Makefile`, `CITATION.cff`, `.dockerignore` | Shortcuts, citation data, effective Docker ignore file |

## Getting started

### Quick start

You need Python 3.9 or newer and a C++17 compiler. CMake and Ninja come from `requirements.txt`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

scripts/build_cpp.sh        # C++ engine, Python module, C++ tests
scripts/run_all_tests.sh    # CTest and Pytest

scripts/run_full_poc.sh --train configs/train_smoke.yaml --outputs build/smoke   # quick offline check
scripts/run_full_poc.sh     # full PoC, OFDM and OTFS; downloads DistilGPT-2
```

### Command line

Install the `llm-isac` command, or build a wheel:

```bash
pip install .
llm-isac simulate --waveform ofdm      # classical receiver only, no training
llm-isac run-all --waveform otfs       # pretrain, align, baseline, evaluate, plot
python -m build                        # wheel and source package in dist/
```

| Command | Purpose |
|---|---|
| `simulate` | Simulate frames and score the classical receiver |
| `pretrain` | Stage 1: masked pre-training of the DDS encoder |
| `align` | Stage 2: train fusion, projector, LoRA and task heads |
| `baseline` | Train the conventional DL baselines |
| `evaluate` | Benchmark all methods on seen and unseen environments |
| `plot` | Draw the figures |
| `run-all` | All of the above except `simulate` |

### Docker

```bash
docker compose -f docker/docker-compose.yml run --rm cpu run-all --waveform ofdm
```

Use the `gpu` service for the CUDA image. The images have not been built or tested yet.

### Changing the LLM

- **Signal model:** set `model.llm` in the training configuration to any Hugging Face causal language model. The value `tiny` is
  a random-weight stand-in for offline tests.
- **Slow-loop agent:** `llm-isac evaluate --agent-llm <instruct-model>` replaces the built-in rules. Every reply is checked
  against a JSON schema, and invalid replies fall back to the rules.

### Tool versions

Minimum or pinned versions used by the build files:

| Tool | Version | Set in |
|---|---|---|
| [Python](https://www.python.org/downloads/) | 3.9+ | `pyproject.toml` |
| [C++](https://en.cppreference.com/w/cpp/17) | 17 | `CMakeLists.txt` |
| [CMake](https://cmake.org/download/) | 3.18+ | `CMakeLists.txt` |
| [pybind11](https://github.com/pybind/pybind11/releases) | 2.12+ | `requirements.txt` |
| [GoogleTest](https://github.com/google/googletest/releases/tag/v1.15.2) | 1.15.2 | `CMakeLists.txt` |
| [pytest](https://docs.pytest.org/en/stable/changelog.html) | 7.4+ | `requirements.txt` |
| [PyTorch](https://pytorch.org/get-started/previous-versions/) | 2.2+ | `requirements.txt` |
| [Transformers](https://github.com/huggingface/transformers/releases) | 4.40+ | `requirements.txt` |
| [NumPy](https://numpy.org/news/#releases) | 1.24+ | `requirements.txt` |
| [Matplotlib](https://matplotlib.org/stable/users/release_notes.html) | 3.7+ | `requirements.txt` |
| [CUDA](https://developer.nvidia.com/cuda-12-1-0-download-archive) | 12.1 | `docker/Dockerfile.gpu` |

### CI workflows

| Workflow | Runs on | What it does |
|---|---|---|
| [C++ and Python tests](https://github.com/rajibdash/LLM-driven-ISAC/actions/workflows/ci_cpp_python_tests.yml) | Every push and pull request | Builds the engine, runs CTest and Pytest, builds and installs the wheel |
| [PoC benchmark smoke run](https://github.com/rajibdash/LLM-driven-ISAC/actions/workflows/poc_benchmark_smoke.yml) | Pull requests, or started by hand | Runs the whole pipeline with a tiny model and uploads the figures |

## Results

### Setup and findings

Measured with [configs/train_poc.yaml](configs/train_poc.yaml): DistilGPT-2 backbone, 600 training steps per learned model on
nominal frames only, 512 test frames per point, one random seed. Lower NMSE and BER are better.

**In this short run LLM-ISAC did not learn sensing, and the paper's gains are not reproduced.**

- **Sensing:** LLM-ISAC scores the same as always guessing the typical target, for both waveforms and all scenarios. Its
  velocity error therefore stays the same in unseen environments, but that is not robustness.
- **Communication:** all learned detectors lower the BER slightly below the LMMSE equalizer they start from. LLM-ISAC is level
  with the plain CNNs.
- **Classical receiver:** the pilot peak detector is the best velocity estimator everywhere and needs no training.
- **Unseen environments:** the velocity estimates of the CNN baselines, trained up to 20 m/s, become as bad as a constant guess
  above 40 m/s.

The run is far smaller than the paper's (LLaMA-3-8B, 200 epochs on 10^6 samples), so it neither confirms nor refutes the paper.

### Nominal environment

SNR 4 dB.

**OFDM**

| Method | Range NMSE | Velocity NMSE | BER | Rate (bit/RE) |
|---|---|---|---|---|
| Classical (peak + LMMSE) | 0.000 | 0.000 | 0.134 | 1.513 |
| 3D-CNN | 0.029 | 0.488 | - | - |
| Joint CNN | 0.047 | 0.708 | 0.129 | 1.570 |
| Comm-only CNN | - | - | 0.129 | 1.569 |
| **LLM-ISAC** | 0.092 | 1.000 | 0.129 | 1.570 |
| *Constant guess (no skill)* | 0.095 | 1.000 | - | - |

**OTFS**

| Method | Range NMSE | Velocity NMSE | BER | Rate (bit/RE) |
|---|---|---|---|---|
| Classical (peak + LMMSE) | 0.098 | 0.580 | 0.141 | 1.385 |
| 3D-CNN | 0.064 | 0.914 | - | - |
| Joint CNN | 0.077 | 0.991 | 0.135 | 1.444 |
| Comm-only CNN | - | - | 0.135 | 1.443 |
| **LLM-ISAC** | 0.090 | 1.000 | 0.135 | 1.441 |
| *Constant guess (no skill)* | 0.095 | 1.000 | - | - |

### Unseen environments

Velocity NMSE / RMSE in m/s at 4 dB, without retraining.

**OFDM**

| Scenario | Classical (peak + LMMSE) | 3D-CNN | Joint CNN | LLM-ISAC |
|---|---|---|---|---|
| `nominal` | 0.000 / 0.0 | 0.488 / 8.4 | 0.708 / 10.2 | 1.000 / 12.1 |
| `paper_unseen` | 0.000 / 0.0 | 0.860 / 28.6 | 0.954 / 30.1 | 1.000 / 30.8 |
| `v2x_fast` | 0.000 / 0.0 | 1.040 / 46.2 | 1.028 / 46.0 | 1.000 / 45.4 |
| `blockage_60` | 0.000 / 0.0 | 0.491 / 8.5 | 0.715 / 10.2 | 1.000 / 12.1 |
| `users_8` | 0.000 / 0.0 | 1.142 / 12.9 | 0.986 / 12.0 | 1.000 / 12.1 |
| `combined` | 0.000 / 0.0 | 1.008 / 45.5 | 1.009 / 45.6 | 1.000 / 45.4 |
| `sub_thz` | 0.000 / 0.0 | 0.488 / 8.5 | 0.708 / 10.3 | 1.000 / 12.2 |

**OTFS**

| Scenario | Classical (peak + LMMSE) | 3D-CNN | Joint CNN | LLM-ISAC |
|---|---|---|---|---|
| `nominal` | 0.580 / 9.2 | 0.914 / 11.5 | 0.991 / 12.0 | 1.000 / 12.1 |
| `paper_unseen` | 0.234 / 14.9 | 0.945 / 30.0 | 0.993 / 30.7 | 1.000 / 30.8 |
| `v2x_fast` | 0.194 / 20.0 | 0.985 / 45.0 | 0.997 / 45.3 | 1.000 / 45.4 |
| `blockage_60` | 0.580 / 9.2 | 0.931 / 11.6 | 0.995 / 12.0 | 1.000 / 12.1 |
| `users_8` | 0.398 / 7.6 | 0.895 / 11.4 | 0.986 / 12.0 | 1.000 / 12.1 |
| `combined` | 0.313 / 25.4 | 0.991 / 45.1 | 0.997 / 45.3 | 1.000 / 45.4 |

NMSE divides by the signal energy, so compare methods within a row; use RMSE to compare rows with different speeds. `sub_thz`
matches `nominal` because beam squint is negligible for 4 antennas and 0.1 % relative bandwidth.

### Slow-loop agent

The rule-based agent acts only when the receiver finds too few paths. For OTFS at 4 dB it raises the pilot
power from 20 to 26 dB, which lowers the classical velocity NMSE from 0.580 to 0.022 (nominal). For OFDM it finds all paths and
changes nothing. The rules were adjusted after checking them on these scenarios, so this is a demonstration, not a blind test.

### Figures

| OFDM | OTFS |
|---|---|
| ![OFDM velocity NMSE](outputs/figures/ofdm/fig5_velocity_nmse.png) | ![OTFS velocity NMSE](outputs/figures/otfs/fig5_velocity_nmse.png) |
| ![OFDM BER](outputs/figures/ofdm/fig6_ber.png) | ![OTFS BER](outputs/figures/otfs/fig6_ber.png) |
| ![OFDM delay-Doppler map](outputs/figures/ofdm/dds_map.png) | ![OTFS delay-Doppler map](outputs/figures/otfs/dds_map.png) |

All figures are in [outputs/figures/](outputs/figures/), the full numbers in [outputs/results/](outputs/results/).

## Project information

### Disclaimer

<mark>Coming soon...</mark>

This is a research proof of concept based on simulation. It is not validated on radio hardware and must not be used for
safety-related decisions. It is not affiliated with or endorsed by the authors of the paper. The baseline networks are compact
stand-ins for the methods the paper compares with, so results here do not rank the original methods.


### License and copyright

<mark>Coming soon...</mark>

The source code is released under the [MIT License](LICENSE), copyright (c) 2026 Rajib Kumar Dash.

The paper is copyright IEEE and is not covered by the MIT License. Pre-trained models keep their own licences; LLaMA-3 requires
accepting Meta's licence on Hugging Face.

