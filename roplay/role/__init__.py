"""Old name for a scenario's job (roles were folded into scenarios on 12-04; roplay.scenario).

``RoleProfile`` is ``roplay.scenario.Job``; ``load_role(name)`` loads a scenario's job by scenario id,
a parked role (configs/_parked/roles) or an old role name (mapped to its scenario, logged).
"""

from __future__ import annotations

from roplay.scenario import DEFAULT_SCENARIO, PARKED_DIR, Job, load_job

RoleProfile = Job
DEFAULT_ROLE = DEFAULT_SCENARIO
load_role = load_job

__all__ = ["RoleProfile", "DEFAULT_ROLE", "PARKED_DIR", "load_role"]
