"""Validation des sorties de rôle : contrat structurel et juge sémantique.

Deux niveaux, volontairement séparés :

- le CONTRAT (`OutputContract`) est déterministe et gratuit — JSON Schema,
  longueur, motifs. Il répare localement au rôle avant de remonter ;
- le JUGE (`LLMJudge`) est sémantique et payant. Par défaut il MESURE sans
  bloquer : il voit ce que le schéma ne peut pas voir, au prix d'un appel.
"""

from loom_ia.validation.base import (
    JsonSchema,
    MaxChars,
    NonEmpty,
    OutputContract,
    Regex,
    ValidationResult,
    Validator,
    build_contract,
    extract_json,
)
from loom_ia.validation.judge import LLMJudge, build_judge

__all__ = [
    "JsonSchema",
    "LLMJudge",
    "MaxChars",
    "NonEmpty",
    "OutputContract",
    "Regex",
    "ValidationResult",
    "Validator",
    "build_contract",
    "build_judge",
    "extract_json",
]
