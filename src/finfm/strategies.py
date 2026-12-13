"""Fine-tuning strategies that keep TimesFM's architecture (the baselines).

Each strategy is just a rule for which parameters receive gradients:
regexes over parameter paths such as
``core_layer/stacked_transformer_layer/x_layers_3/ff_layer/...``.
"""

from __future__ import annotations

import dataclasses
from typing import Sequence


@dataclasses.dataclass(frozen=True)
class Strategy:
    name: str
    exclusion: Sequence[str] = ()
    inclusion: Sequence[str] = ()
    learner_kwargs: dict = dataclasses.field(default_factory=dict)
    lora_rank: int = 0  # > 0 => insert LoRA matrices before training


# LoRA (rank 8, attention + MLP) uses the hyper-parameters of TimesFM's
# official adapter fine-tuning example.
LORA_LEARNER = dict(
    learning_rate=1e-3,
    epsilon=1e-8,
    clip_threshold=1.0,
    lr_initial=1e-3,
    lr_final=1e-4,
    total_steps=1000,
    ema_decay=0.9999,
)

STRATEGIES = {
    "full": Strategy("full"),
    "bitfit": Strategy("bitfit", exclusion=[r"^(?!.*(?:/b|bias)).*"]),
    "layernorm": Strategy("layernorm", exclusion=[r"^(?!.*layer_norm).*"]),
    "residual_only": Strategy(
        "residual_only", exclusion=[r"^(?!.*(input_ff_layer|horizon_ff_layer)).*"]
    ),
    "lora": Strategy("lora", inclusion=[r"^.*lora.*$"], learner_kwargs=LORA_LEARNER, lora_rank=8),
}


def get(name: str) -> Strategy:
    try:
        return STRATEGIES[name]
    except KeyError as err:
        raise ValueError(f"Unknown strategy {name!r}; choose from {sorted(STRATEGIES)}") from err


def build_plain_model(tfm):
    """PAX config of the unchanged TimesFM decoder (for the baselines)."""
    from praxis import pax_fiddle
    from timesfm import patched_decoder

    return pax_fiddle.Config(
        patched_decoder.PatchedDecoderFinetuneModel,
        name="patched_decoder_finetune",
        core_layer_tpl=tfm.model_p,
    )


def add_lora(tfm, model_cfg, rank: int, target_modules: str = "all") -> None:
    """Swaps TimesFM layers for LoRA layers and adds the (trainable) matrices."""
    from .adapters import load_adapter_layer

    load_adapter_layer(
        mdl_vars=tfm._train_state.mdl_vars,
        model=model_cfg.core_layer_tpl,
        lora_rank=rank,
        lora_target_modules=target_modules,
        use_dora=False,
    )
