"""Fixtures for every test: no network, a seeded generator, and the tiny dataset."""

import socket
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from fashion_mnist import data
from fashion_mnist.data import DatasetFile
from helpers import FIXTURE_DIR, FIXTURE_FILES


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any attempt to open a URL in a test is an error."""

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(autouse=True)
def _seeded():
    """Every test starts from the same state of NumPy's global generator."""
    np.random.seed(1234)


@pytest.fixture
def fixture_dir() -> Path:
    return FIXTURE_DIR


@pytest.fixture
def fixture_files() -> dict[str, DatasetFile]:
    return dict(FIXTURE_FILES)


@pytest.fixture
def as_fashion_mnist(monkeypatch) -> Path:
    """Make the tiny fixture stand in for the real dataset in code that takes no file list."""
    monkeypatch.setattr(data, "FASHION_MNIST_FILES", dict(FIXTURE_FILES))
    return FIXTURE_DIR
