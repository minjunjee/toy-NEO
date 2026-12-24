"""Name -> class registries and the one strict builder used by every config block."""

from __future__ import annotations

import inspect

ENCODERS: dict[str, type] = {}
DECODERS: dict[str, type] = {}
PROGRAMMERS: dict[str, type] = {}
CODES: dict[str, type] = {}
EXECUTORS: dict[str, type] = {}
MODELS: dict[str, type] = {}
METHODS: dict[str, type] = {}
EVALS: dict[str, object] = {}
DATASETS: dict[str, type] = {}


def build(registry: dict, block: dict, **extra):
    """Instantiate ``registry[block["type"]]`` with the remaining keys as kwargs.

    Unknown keys raise so a stale yaml never runs silently with a default.
    """

    if not isinstance(block, dict) or "type" not in block:
        raise KeyError(f"config block must be a mapping with a 'type' key, got {block!r}")
    block = dict(block)
    name = block.pop("type")
    try:
        target = registry[name]
    except KeyError as error:
        raise KeyError(f"unknown type {name!r}; registered: {sorted(registry)}") from error
    parameters = inspect.signature(target).parameters
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        unknown = set(block) | set(extra)
        unknown -= set(parameters)
        if unknown:
            raise KeyError(f"{name}: unknown keys {sorted(unknown)}; accepts {sorted(parameters)}")
    return target(**block, **extra)


def import_all() -> None:
    """Import every module that registers something, so registries are populated."""

    import data.datasets  # noqa: F401
    import data.babytheorist  # noqa: F401
    import data.babytheorist_labeled  # noqa: F401
    import data.babytheorist_episodes  # noqa: F401
    import data.arc_tasks  # noqa: F401
    import data.arc_paired  # noqa: F401
    import data.arc_process  # noqa: F401
    import data.arc_context  # noqa: F401
    import data.carc_episodes  # noqa: F401
    import data.named_programs  # noqa: F401
    import data.carc_groups  # noqa: F401
    import components.codes  # noqa: F401
    import components.codes_growable  # noqa: F401
    import components.codes_restart  # noqa: F401
    import components.codes_orbit  # noqa: F401
    import components.decoders  # noqa: F401
    import components.encoders  # noqa: F401
    import components.cnn_any_size  # noqa: F401
    import components.executors  # noqa: F401
    import components.executors_expert  # noqa: F401
    import components.executors_lora  # noqa: F401
    import components.programmers  # noqa: F401
    import components.programmer_pair  # noqa: F401
    import components.code_tokens  # noqa: F401
    import components.code_map  # noqa: F401
    import components.object_encoder  # noqa: F401
    import components.patches  # noqa: F401
    import components.place  # noqa: F401
    import models.neo  # noqa: F401
    import models.neo_visible_state  # noqa: F401
    import models.neo_repeat  # noqa: F401
    import models.neo_counted  # noqa: F401
    import models.neo_expert  # noqa: F401
    import models.neo_compete  # noqa: F401
    import models.neo_oracle  # noqa: F401
    import models.neo_em  # noqa: F401
    import models.neo_episode  # noqa: F401
    import models.neo_arc  # noqa: F401
    import models.neo_arc_codebook  # noqa: F401
    import models.neo_arc_taught  # noqa: F401
    import models.neo_arc_sketch  # noqa: F401
    import models.neo_arc_context  # noqa: F401
    import models.neo_arc_l2t  # noqa: F401
    import models.neo_arc_em  # noqa: F401
    import models.neo_carc_theory  # noqa: F401
    import models.neo_carc_masked  # noqa: F401
    import models.vae  # noqa: F401
    import models.cog_e2e  # noqa: F401
    import methods.neo  # noqa: F401
    import methods.neo_warm  # noqa: F401
    import methods.neo_compose  # noqa: F401
    import methods.neo_em  # noqa: F401
    import methods.neo_dream  # noqa: F401
    import methods.neo_arc  # noqa: F401
    import methods.neo_arc_process  # noqa: F401
    import methods.neo_arc_em  # noqa: F401
    import methods.vae_pretrain  # noqa: F401
    import evals.self_explain_exact  # noqa: F401
    import evals.transfer_exact  # noqa: F401
    import evals.babytheorist  # noqa: F401
    import evals.codebook_snapshot  # noqa: F401
    import evals.arc  # noqa: F401
