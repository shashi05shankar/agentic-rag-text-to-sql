"""
Purpose:        Load and type the synthetic persona + vendor catalog (configs/persona.yaml).
Responsibilities: Parse the YAML into typed objects the generator consumes.
Dependencies:   pydantic, pyyaml.
Future extensions: multiple personas; per-vendor seasonality.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel

from rag_multi.core.config import PROJECT_ROOT
from rag_multi.generation.models import ChargeKind

DEFAULT_PERSONA_PATH: Path = PROJECT_ROOT / "configs" / "persona.yaml"


class VendorSpec(BaseModel):
    name: str
    category: str
    kind: ChargeKind
    amount: tuple[float, float]
    foreign: bool = False


class CardSpec(BaseModel):
    issuer: str
    product: str
    last4: str


class CardholderSpec(BaseModel):
    name: str
    address: str
    email: str


class PolicySpec(BaseModel):
    tax_rate: float
    foreign_transaction_fee_rate: float
    late_fee: float
    minimum_payment_rate: float
    currency: str = "USD"


class Persona(BaseModel):
    cardholder: CardholderSpec
    card: CardSpec
    vendors: list[VendorSpec]
    policy: PolicySpec


def load_persona(path: Path | None = None) -> Persona:
    """Load the persona catalog from YAML (defaults to configs/persona.yaml)."""
    path = path or DEFAULT_PERSONA_PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Persona.model_validate(data)
