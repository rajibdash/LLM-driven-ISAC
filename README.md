# LLM-driven-ISAC
A Large Language Model Empowered ISAC (Integrated Sensing and Communication) System.

### Summary for PoC

In my understanding, today Deep learning (DL) Ops has become pivotal in advancing the ISAC systems. However, 
though conventional DL models often require frequent updating or retraining to adapt to rapid changes in dynamic 
ISAC environments. In order to address those limitations, this repo work creatively proposes a large language model 
(LLM) based ISAC system, called __LLM-ISAC__, which can enable concurrent sensing-communication processing within an 
unified framework approach, with some enhanced generalization and environmental robustness. To realize LLM-ISAC, 
we need to design a novel signal encoder to transform ISAC signals into LLM-compatible representations through a 
delay-Doppler-spatial transformer, thus enabling discriminative cross domain signal feature extraction for considered
downstream tasks. Moreover, we develop an innovative ISAC specific context prompt to construct structured machine 
readable prompts, dynamically guiding the LLM’s reasoning without retraining and ensuring robust generalization to 
unseen scenarios. To the best of knowledge, this is the first simulation work leveraging the property of LLM in ISAC 
systems. Extensive simulations will demonstrate that LLMI-SAC achieves significant superiority in sensing accuracy gain, 
communication reliability, and environmental robustness, compared to state-of-the-art DL based ISAC methods.
Hopefully, multi-user ISAC signals considered for simulation of this PoC and plotting the performance graphs as well.

### Design details, Notes, Repo directory and Simulation ideas

<mark>Coming soon...</mark>

The initial thinking is that LLMs cannot meet sub-millisecond physical layer (PHY)/L1 latency requirements. To build my 
LLM-ISAC Proof of Concept (PoC), the core architectural shift is moving away from conventional Deep Learning (DL) models 
that rely on continuous retraining (DL Ops) toward zero-shot cross-domain generalization.</br>

So, hopefully the system architecture would be splited decision making into two loops: 
* a) a fast C++ physical-layer execution engine and 
* b) a slower Python-based semantic and MLOps control plane.

### PoC System Architecture (CBT)

  * A Fast Loop for signal generation and DDS pre-processing (Sub-millisecond PHY Layer in C++): Which handles multi-user MIMO beamforming, OFDM/OTFS waveform generation, channel estimation, and radar range Doppler processing using compiled PyTorch (LibTorch) or TensorRT models.
    
  * A Slow Loop (Semantic & MLOps Plane in Python): Which monitors high-level KPIs (communication SINR, radar Cramér-Rao Bound, target clutter changes). When unexpected environmental drift is detected, the LLM interprets telemetry, updates optimization weights, or triggers fine-tuning/re-deployment of the neural beamforming model. Also, helps in automated evaluation & performance plotting.
