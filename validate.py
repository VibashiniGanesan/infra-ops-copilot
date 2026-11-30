"""
validate.py — output schemas for the Infra Ops Copilot.

Every LLM output is checked against these models before the rest of the code uses it.
Literal fields mean that any value outside the allowed list is rejected,
e.g. severity="severe" fails, severity="high" passes.

Self-test:  python validate.py
"""

from typing import Literal

from pydantic import BaseModel, Field, ValidationError

# ---------------------------------------------------------------- allowed values
Severity = Literal["low", "medium", "high", "critical"]

Component = Literal[
    "fan", "psu", "dimm", "cpu", "disk", "nic", "firmware",
    "temperature", "battery", "storage_controller", "bmc", "unknown",
]

Status = Literal["open", "resolved", "informational"]


# ---------------------------------------------------------------- schema
class Incident(BaseModel):
    """One hardware incident extracted from an iLO / server log line."""

    server: str = Field(description="server hostname from the log, or 'unknown' if not present")
    severity: Severity = Field(description="low | medium | high | critical")
    component: Component = Field(description="affected hardware part; 'unknown' if unclear")
    status: Status = Field(description="'informational' for successful events such as completed updates")
    summary: str = Field(max_length=200, description="one-sentence summary")
    recommended_action: str = Field(description="next step for the operator")
    rack_location: str | None = Field(default=None, description="only if stated in the log; never guess")


# Rules added to the system prompt so the model knows how to fill the schema.
PROMPT_RULES = """Rules:
- Use only the allowed values for severity, component and status (all lowercase).
- If a value is not in the log, use 'unknown' (or null for rack_location). Never invent data.
- Successful events (e.g. firmware update completed) are status 'informational', severity 'low'."""


def parse_incident(raw_json: str) -> Incident | None:
    """Validate LLM JSON. Returns an Incident, or None and prints why it failed."""
    try:
        return Incident.model_validate_json(raw_json)
    except ValidationError as e:
        for err in e.errors():
            field = ".".join(str(p) for p in err["loc"])
            print(f"  [invalid] {field}: {err['msg']} (got {err.get('input')!r})")
        return None


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    good = ('{"server": "srv-blade-07", "severity": "high", "component": "psu", "status": "open", '
            '"summary": "PSU 2 failed, redundancy lost", "recommended_action": "Replace PSU 2"}')
    bad = ('{"server": "srv-09", "severity": "severe", "component": "Fan", "status": "open", '
           '"summary": "Fan 3 critical", "recommended_action": "Check fan"}')
    missing = '{"server": "srv-10", "severity": "low"}'

    for name, raw in [("good", good), ("bad literals", bad), ("missing fields", missing)]:
        print(f"\n{name}:")
        result = parse_incident(raw)
        if result:
            print("  [valid]", result.model_dump())
