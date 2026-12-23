"""Shared deterministic fixtures for Document Intelligence tests."""

from __future__ import annotations

import pytest

from data.generate_data import generate_documents
from src.model import fit_document_model, routed_documents


@pytest.fixture(scope="session")
def documents():
    return generate_documents(seed=42, n_documents=900)


@pytest.fixture(scope="session")
def run(documents):
    return fit_document_model(documents, seed=42)


@pytest.fixture(scope="session")
def routed60(run):
    return routed_documents(run, 0.60)
