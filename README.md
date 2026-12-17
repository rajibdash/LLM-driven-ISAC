
<h1 align="center">LLM-driven-ISAC (PoC)</h1>

<p align="center">
  <b>A Large Language Model Empowered ISAC (Integrated Sensing and Communication) System.</b>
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

### Disclaimer

<mark>Coming soon...</mark>


### License and copyright

<mark>Coming soon...</mark>

