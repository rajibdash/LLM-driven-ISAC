# Author: Rajib Dash
import pytest

from aimlops.config import load_environment, load_yaml
from aimlops.data import FrameSource, GridSpec


@pytest.fixture(params=["ofdm", "otfs"])
def env(request):
    return load_environment("sim_env_nominal.yaml", request.param)


@pytest.fixture
def source(env):
    return FrameSource(env)


@pytest.fixture
def spec(env):
    return GridSpec.from_environment(env)


@pytest.fixture
def smoke_config():
    return load_yaml("train_smoke.yaml")
