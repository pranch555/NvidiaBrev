"""Compact structured output for box-defect detection.

SPEED NOTE: generation latency is dominated by the number of OUTPUT tokens. This
schema is deliberately tiny -- one yes/no boolean per defect type, no `reasoning`
and no `confidence` free-text. With vLLM guided decoding the model emits only
~10 booleans (a few dozen tokens), which is the single biggest latency win
available here. The overall `defective` decision the robot arm acts on is derived
from the flags (defective = any flag true).
"""
from __future__ import annotations

from typing import List

from pydantic import BaseModel

# Order matters only for readability of the raw output.
DEFECT_FIELDS: List[str] = [
    "dent",
    "tear",
    "bent_side",
    "crushed_corner",
    "hole",
    "open_flap",
    "water_damage",
    "label_issue",
    "other",
]


class DefectResult(BaseModel):
    # One required yes/no per defect. All keys always present -> deterministic, tiny.
    dent: bool
    tear: bool
    bent_side: bool
    crushed_corner: bool
    hole: bool
    open_flap: bool
    water_damage: bool
    label_issue: bool
    other: bool

    @property
    def defective(self) -> bool:
        """The single decision the arm uses: pull the box if ANY defect is true."""
        return any(getattr(self, f) for f in DEFECT_FIELDS)

    @property
    def defect_types(self) -> List[str]:
        return [f for f in DEFECT_FIELDS if getattr(self, f)]

    def to_record(self) -> dict:
        """Flat dict for raw logs: the flags plus the two derived fields."""
        rec = {f: getattr(self, f) for f in DEFECT_FIELDS}
        rec["defective"] = self.defective
        rec["defect_types"] = self.defect_types
        return rec


# JSON Schema passed to vLLM via extra_body={"guided_json": GUIDED_JSON_SCHEMA}.
# Forcing additionalProperties=false keeps the model from adding extra prose keys.
GUIDED_JSON_SCHEMA = DefectResult.model_json_schema()
GUIDED_JSON_SCHEMA["additionalProperties"] = False
