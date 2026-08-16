"""Shared fixtures. Everything is module-scoped so the corpus is built once."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clearance.index import SingleIndexAppFilter, StructuralIsolationIndex  # noqa: E402
from clearance.synth import SynthConfig, build_scenario  # noqa: E402

TEST_CFG = SynthConfig(n_docs=400, n_principals=80, seed=7)


@pytest.fixture(scope="session")
def scenario():
    return build_scenario(TEST_CFG, n_askers=8)


@pytest.fixture(scope="session")
def corpus(scenario):
    return scenario.corpus


@pytest.fixture(scope="session")
def struct_index(corpus):
    return StructuralIsolationIndex(corpus)


@pytest.fixture(scope="session")
def single_index(corpus):
    return SingleIndexAppFilter(corpus)


@pytest.fixture(scope="session")
def graphy_index(corpus):
    """A structural index forced to build real HNSW graphs.

    The test corpus is small, so at the production ``flat_threshold`` every
    compartment takes the exact-scan path and no adjacency lists exist to
    inspect. Lowering the threshold exercises the graph code path -- which is
    where the edge-containment property actually has to hold -- without paying
    for a large corpus in every test.
    """
    return StructuralIsolationIndex(corpus, flat_threshold=8)


@pytest.fixture(scope="session")
def cfg():
    return TEST_CFG
