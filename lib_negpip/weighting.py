# How prompt weights reach the attention values of the joint-attention models, where the
# text and image tokens share one sequence (Krea 2, MOSS-Image, MiniMax H3): the options of the
# current generation, and the per-token masks both hooks work with.

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch

_V_SCALING: ContextVar[float] = ContextVar("negpip_v_scaling", default=0.0)

# Which queries read the sign-flipped values of a negative token. True: only the image
# queries, so that the text stream keeps the meaning of the prompt through all blocks.
# False: the text queries as well, the behavior before 2026-12.
_IMAGE_ONLY = True


def set_image_only(enabled: bool):
    global _IMAGE_ONLY
    _IMAGE_ONLY = bool(enabled)


def v_scaling_strength() -> float:
    """0 while V-Scaling is off"""
    return _V_SCALING.get()


@contextmanager
def v_scaling_scope(strength: float):
    token = _V_SCALING.set(strength)
    try:
        yield
    finally:
        _V_SCALING.reset(token)


def scope_v_scaling_method(obj, name: str, strength: float):
    current = getattr(obj, name, None)
    if current is None:
        return

    # functools.wraps copies __dict__, so a foreign wrapper built around our
    # scoped function inherits these attributes; only unwrap through them when
    # the self-reference proves the function really is our own wrapper.
    if getattr(current, "_negpip_scoped", None) is current:
        original = current._negpip_original
    else:
        original = current

    @wraps(original)
    def scoped(*args, **kwargs):
        try:
            with v_scaling_scope(strength):
                return original(*args, **kwargs)
        finally:
            if getattr(obj, name, None) is scoped:
                setattr(obj, name, original)

    scoped._negpip_original = original
    scoped._negpip_scoped = scoped
    setattr(obj, name, scoped)


# ================================================================================ #


def neutralize_whitespace(hf_tokenizer, tokens: list[int], multipliers: list[float]) -> list[float]:
    """
    Never subtract a line break or other bare whitespace. It carries no concept of its
    own, and with only the image reading the flipped values the whole picture falls apart
    (seen on MOSS-Image, for a line break before as well as inside of the weighted text).
    """
    if not _IMAGE_ONLY:
        return multipliers

    def is_whitespace(token: int) -> bool:
        text = hf_tokenizer.decode([token])
        # a token such as ",\n" counts as well
        return not text.strip() or "\n" in text or "\r" in text

    return [1.0 if m < 0 and is_whitespace(t) else m for t, m in zip(tokens, multipliers)]


def split_weights(
    multipliers: list[float],
    v_scaling: float = 0.0,
    *,
    weak_negatives_in_values: bool = False,
) -> tuple[list[float], torch.Tensor]:
    """
    split the per-token prompt weights between the text encoder and the attention values;
    returns (encoder_scales, mask) where mask is what build_mask() makes of them.

    weak_negatives_in_values: with only the image reading the flipped values, apply the
    magnitude of the weights between -1 and 0 to the values, with V-scaling off too
    """
    encoder_fade = min(max(v_scaling, 0.0), 1.0)
    if encoder_fade >= 1.0:
        encoder_scales = [1.0] * len(multipliers)
    else:
        # Fade the ComfyUI-compatible encoder lerp out continuously as V-scaling
        # takes over, while retaining the exact endpoints at Strength 0 and 1.
        encoder_scales = [abs(m) + (1.0 - abs(m)) * encoder_fade for m in multipliers]

    weights = torch.tensor(multipliers, dtype=torch.float32)
    ones = torch.ones_like(weights)
    sign_mask = torch.where(weights < 0, -ones, ones)
    if v_scaling > 0.0:
        # Strength is an exponent: 0 gives the sign-only mask, 1 gives the raw
        # weight, and values above 1 strengthen magnitude without crossing zero.
        # Floor |w| so a zero weight still fades continuously from the sign-only
        # mask at Strength 0 instead of snapping to 0 for any Strength above it.
        image_mask = sign_mask * weights.abs().clamp_min(1e-4).pow(v_scaling)
    else:
        image_mask = sign_mask

    if weak_negatives_in_values and _IMAGE_ONLY:
        encoder_scales = [1.0 if -1 < m < 0 else scale for m, scale in zip(multipliers, encoder_scales)]
        magnitude = weights.abs().pow(max(v_scaling, 1.0))
        image_mask = torch.where((weights < 0) & (weights > -1), -magnitude, image_mask)

    return encoder_scales, build_mask(image_mask, sign_mask, split=v_scaling > 0.0)


def build_mask(image_mask: torch.Tensor, sign_mask: torch.Tensor, split: bool) -> torch.Tensor:
    """[tokens, 1] shared by all queries, or [tokens, 2] for (image queries, text queries)"""
    # always two channels here, even without a negative token: the masks of all prompts
    # in a batch are stacked. collapse_mask() drops the second one when it is not needed
    if _IMAGE_ONLY:
        return torch.stack((image_mask, torch.ones_like(sign_mask)), dim=-1)
    if split:
        return torch.stack((image_mask, sign_mask), dim=-1)
    return sign_mask.unsqueeze(-1)


def collapse_mask(mask: torch.Tensor) -> torch.Tensor:
    """avoid the split attention when the image and text queries read the same values"""
    if _IMAGE_ONLY and mask.size(-1) > 1 and torch.equal(mask[..., :1], mask[..., 1:]):
        return mask[..., :1]
    return mask
