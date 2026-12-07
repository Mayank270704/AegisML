"""Review bands for estimated remaining cycles (prototype policy, not validated thresholds)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

Band = Literal["urgent review", "investigate", "monitor"]

URGENT: Band = "urgent review"
INVESTIGATE: Band = "investigate"
MONITOR: Band = "monitor"
BANDS: tuple[Band, ...] = (URGENT, INVESTIGATE, MONITOR)

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")
DEFAULT_LABEL = "Prototype review policy, not validated maintenance thresholds"


def _check_thresholds(urgent: float, investigate: float) -> None:
    for name, value in (("urgent", urgent), ("investigate", investigate)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} threshold must be a finite number, got {value!r}")
    if not urgent < investigate:
        raise ValueError(f"urgent threshold ({urgent}) must be below investigate threshold ({investigate})")


def review_band(predicted_rul: float, urgent: float = 30, investigate: float = 75) -> Band:
    """Map an estimated remaining-cycles value to a review band.

    Edges are inclusive: a value of exactly ``urgent`` is "urgent review" and a
    value of exactly ``investigate`` is "investigate". Negative estimates (which a
    regressor can produce) fall into "urgent review".
    """
    _check_thresholds(urgent, investigate)
    if isinstance(predicted_rul, bool):
        raise ValueError(f"predicted_rul must be a number, got {predicted_rul!r}")
    try:
        value = float(predicted_rul)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"predicted_rul must be a number, got {predicted_rul!r}") from exc
    if math.isnan(value):
        raise ValueError("predicted_rul is NaN; cannot assign a review band")
    if value <= urgent:
        return URGENT
    if value <= investigate:
        return INVESTIGATE
    return MONITOR


@dataclass(frozen=True)
class BandPolicy:
    urgent: float = 30
    investigate: float = 75
    label: str = DEFAULT_LABEL

    def __post_init__(self) -> None:
        _check_thresholds(self.urgent, self.investigate)

    def band(self, predicted_rul: float) -> Band:
        return review_band(predicted_rul, urgent=self.urgent, investigate=self.investigate)

    def describe(self) -> str:
        return (
            f"{self.label}: urgent review <= {self.urgent:g}, "
            f"investigate <= {self.investigate:g}, monitor above that "
            "(estimated remaining cycles)."
        )


def load_band_policy(path: str | Path = DEFAULT_CONFIG_PATH) -> BandPolicy:
    """Load thresholds from the ``review_bands`` section of a YAML file."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    section = data.get("review_bands")
    if not isinstance(section, dict):
        raise ValueError(f"{path}: missing 'review_bands' mapping")
    try:
        urgent = section["urgent"]
        investigate = section["investigate"]
    except KeyError as exc:
        raise ValueError(f"{path}: review_bands is missing {exc.args[0]!r}") from exc
    label = str(section.get("label") or DEFAULT_LABEL)
    return BandPolicy(urgent=urgent, investigate=investigate, label=label)
