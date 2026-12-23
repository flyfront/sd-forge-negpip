# https://github.com/david419kr/sd-webui-negpip/blob/main/scripts/negpip.py

import weakref
from functools import wraps
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from scripts.negpip import NegPiP

    from backend.diffusion_engine.anima import Anima as AnimaEngine
    from backend.nn.anima import Anima
    from backend.text_processing.anima_engine import AnimaTextProcessingEngine
    from modules.prompt_parser import SdConditioning

import torch
import torch.nn.functional as F
from einops import rearrange

from backend.nn.anima import SelfCrossAttention
from lib_negpip.conditioning import hook_compile_conditions
from modules import shared


# weak references: after a generation that failed (out of memory), a strong one would keep
# the weights of this model in VRAM while Forge loads the next
_PATCHED_MODEL: Optional[weakref.ref] = None
_PATCHED_DIT: Optional[weakref.ref] = None


def patch_anima_negpip(cls: "NegPiP", *, unpatch=False):
    global _PATCHED_MODEL, _PATCHED_DIT

    if unpatch != cls._patched[1]:
        return

    if unpatch:
        # shared.sd_model may be another model by now: a generation that failed
        # never reaches postprocess, so the hooks stay until the next one
        if _PATCHED_MODEL is not None and (model := _PATCHED_MODEL()) is not None:
            _hook_get_learned_conditioning(model, True)
        if _PATCHED_DIT is not None and (dit := _PATCHED_DIT()) is not None:
            _hook_dit_forward(dit, True)
        _hook_forwards(True)
        hook_compile_conditions(True)

        _PATCHED_MODEL = None
        _PATCHED_DIT = None
        cls._patched[1] = False
        return

    model: "AnimaEngine" = shared.sd_model
    dit: "Anima" = model.forge_objects.unet.model.diffusion_model
    _hook_get_learned_conditioning(model, False)
    _hook_dit_forward(dit, False)
    _hook_forwards(False)
    hook_compile_conditions(False)

    _PATCHED_MODEL = weakref.ref(model)
    _PATCHED_DIT = weakref.ref(dit)
    cls._patched[1] = True


# ================================================================================ #


def _hook_get_learned_conditioning(model: "AnimaEngine", remove: bool):
    if remove:
        if hasattr(model, "_negpip_orig_get_learned_conditioning"):
            model.get_learned_conditioning = model._negpip_orig_get_learned_conditioning
            del model._negpip_orig_get_learned_conditioning
        return

    if hasattr(model, "_negpip_orig_get_learned_conditioning"):
        return

    orig_get_learned_conditioning = model.get_learned_conditioning

    # Forge Neo 2.29.2 renamed the engine (AnimaTextProcessingEngine -> Qwen06Engine)
    engine: "AnimaTextProcessingEngine" = getattr(
        model, "text_processing_engine_anima", None
    ) or model.text_processing_engine_qwen

    @torch.inference_mode()
    @wraps(orig_get_learned_conditioning)
    def negpip_learned_conditioning(prompt: "SdConditioning"):
        conds = orig_get_learned_conditioning(prompt)
        assert isinstance(conds, list)
        assert len(prompt) == len(conds)

        crossattn = []
        negpip_mask = []
        _count = 0

        for line, cond in zip(prompt, conds):
            assert isinstance(cond, torch.Tensor)

            cond_data = cond.reshape(-1, cond.shape[-1])
            assert cond_data.ndim == 2

            mask = _build_negpip_mask(
                engine,
                line,
                cond_data.shape[0],
                cond_data.device,
                cond_data.dtype,
            )

            _count += int((mask < 0).sum())

            crossattn.append(cond_data * mask.unsqueeze(-1).to(cond_data))
            negpip_mask.append(mask.unsqueeze(-1).to(cond_data))

        if _count > 0:
            key = "Negative" if prompt.is_negative_prompt else "Positive"
            print(f"NegPiP Enable ({key}: {_count})")

        # Other extensions rely on these names: they read "crossattn" / "c_negpip_mask"
        # from this dict and pass the mask on as transformer_options["negpip_mask"]
        # in their own forward paths. Renaming any of them breaks the combination
        # silently: negative weights get applied as positive ones.
        return {
            "crossattn": torch.stack(crossattn, dim=0),
            "c_negpip_mask": torch.stack(negpip_mask, dim=0),
        }

    model._negpip_orig_get_learned_conditioning = orig_get_learned_conditioning
    model.get_learned_conditioning = negpip_learned_conditioning


def _build_negpip_mask(
    text_processing_engine: "AnimaTextProcessingEngine",
    line: str,
    token_length: torch.Size,
    device: torch.device,
    dtype: torch.dtype,
):
    multipliers = _t5_multipliers(text_processing_engine, line)

    if len(multipliers) == 0:
        return torch.ones(token_length, device=device, dtype=dtype)

    weights = torch.tensor(multipliers, device=device, dtype=dtype)
    ones = torch.ones_like(weights)
    mask = torch.where(weights < 0, -ones, ones)

    if mask.shape[0] < token_length:
        mask = F.pad(mask, (0, token_length - mask.shape[0]), value=1.0)
    elif mask.shape[0] > token_length:
        mask = mask[:token_length]

    return mask


def _t5_multipliers(text_processing_engine, line: str) -> list[float]:
    """the per-token weights the engine multiplies into the T5-aligned conditioning"""

    if hasattr(text_processing_engine, "tokenize_line"):
        multipliers = []
        for chunk in text_processing_engine.tokenize_line(line):
            multipliers.extend(getattr(chunk, "t5_multipliers", []))
        return multipliers

    # Forge Neo 2.29.2+: mirror Qwen06Engine.__call__
    emphasis_name = text_processing_engine.emphasis.name
    if emphasis_name == "Ignore":
        return []

    chunk = text_processing_engine.t5_tokenizer.tokenize_with_weights(
        line, disable_weights=emphasis_name == "None"
    )
    return [weight for _, weight in chunk[0]]


def _hook_dit_forward(dit: "Anima", remove: bool):
    if remove:
        if getattr(dit.forward, "_negpip", False):
            dit.forward = dit.forward._negpip_orig
        return

    if getattr(dit.forward, "_negpip", False):
        return

    orig_forward = dit.forward

    @torch.inference_mode()
    @wraps(orig_forward)
    def negpip_forward(
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        transformer_options = kwargs.get("transformer_options", {})

        negpip_mask = kwargs.get("c_negpip_mask", None)
        if negpip_mask is None:
            negpip_mask = torch.ones(
                context.shape[0],
                context.shape[1],
                1,
                device=context.device,
                dtype=context.dtype,
            )

        transformer_options["negpip_mask"] = negpip_mask
        kwargs["transformer_options"] = transformer_options

        return orig_forward(x, timesteps, context, padding_mask, **kwargs)

    negpip_forward._negpip = True
    negpip_forward._negpip_orig = orig_forward
    dit.forward = negpip_forward


def _hook_forwards(remove: bool):
    if remove:
        if getattr(SelfCrossAttention.forward, "_negpip", False):
            SelfCrossAttention.forward = SelfCrossAttention.forward._negpip_orig
        return

    if getattr(SelfCrossAttention.forward, "_negpip", False):
        return

    # keep the original in the closure rather than on the class, so that a wrapper
    # captured by another extension still works after NegPiP has been unhooked
    orig_forward = SelfCrossAttention.forward

    @torch.inference_mode()
    @wraps(orig_forward)
    def negpip_forward(
        self: SelfCrossAttention,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_emb: Optional[torch.Tensor] = None,
        transformer_options: Optional[dict] = {},
    ):
        if self.is_SelfAttn or context is None:
            return orig_forward(self, x, context, rope_emb, transformer_options)

        negpip_mask: torch.Tensor = transformer_options.get("negpip_mask", None)
        if negpip_mask is None or negpip_mask.shape[1] != context.shape[1]:
            return orig_forward(self, x, context, rope_emb, transformer_options)

        q = self.q_proj(x)
        context_k = context
        context_v = context_k
        assert negpip_mask.ndim == context_v.ndim
        if (batch := (x.size(0) // negpip_mask.size(0))) > 1:
            negpip_mask = negpip_mask.repeat(batch, 1, 1)
        context_v = context_v * negpip_mask.to(context_v)

        k = self.k_proj(context_k)
        v = self.v_proj(context_v)

        q, k, v = map(
            lambda t: rearrange(
                t, "b ... (h d) -> b ... h d", h=self.n_heads, d=self.head_dim
            ),
            (q, k, v),
        )

        q = self.q_norm(q)
        k = self.k_norm(k)
        v = self.v_norm(v)

        if self.is_SelfAttn and rope_emb is not None:
            q = self.apply_rotary_pos_emb(q, rope_emb)
            k = self.apply_rotary_pos_emb(k, rope_emb)

        return self.compute_attention(q, k, v, transformer_options=transformer_options)

    negpip_forward._negpip = True
    negpip_forward._negpip_orig = orig_forward
    SelfCrossAttention.forward = negpip_forward
