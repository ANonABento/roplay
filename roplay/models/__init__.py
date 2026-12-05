"""Model slots: which model fills which slot (configs/models.yaml) -- the start of hot-swappable
models (docs/research/landscape/modular_brain.md).

    from roplay.models import spec, default
    spec("decider").chat_url        # the tool brain's server
    default("stt")                  # 'nemotron' (run.py's --stt default)
"""

from roplay.models.config import ModelSpec, choose, config_path, default, expand, fallback_of, load_config, slots, spec

__all__ = ["ModelSpec", "choose", "config_path", "default", "expand", "fallback_of", "load_config", "slots", "spec"]
