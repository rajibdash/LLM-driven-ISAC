# Author: Rajib Dash
"""LLM-ISAC: LLM-empowered integrated sensing and communication proof of concept."""

import os

# Keep `transformers` from importing TensorFlow/Flax when they happen to be installed.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "0.1.0"
