import math
import re
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing

from lib_negpip import IS_NEO

NEG_PATTERN = re.compile(r"\(\s*(?:[^\\(:)]|\\[\(\)])+?\s*\:\s*-\s*\d*\.?\d+\s*\)")


def reset_prompt_cache(p: "StableDiffusionProcessing"):
    c = 3 if IS_NEO else 2

    p.cached_c = [None] * c
    p.cached_uc = [None] * c
    if hasattr(p, "cached_hr_c"):
        p.cached_hr_c = [None] * c
        p.cached_hr_uc = [None] * c


def hr_dealer(p: "StableDiffusionProcessing") -> tuple[bool, bool]:
    return (
        bool(getattr(p, "hr_prompts", None)),
        bool(getattr(p, "hr_negative_prompts", None)),
    )


def has_negative(prompt: str) -> bool:
    return bool(re.search(NEG_PATTERN, prompt))


def have_negative(prompts: list[str]) -> bool:
    return any(has_negative(p) for p in prompts)


def any_negative(p: "StableDiffusionProcessing") -> bool:
    return any(
        [
            have_negative(p.prompts),
            have_negative(p.negative_prompts),
            have_negative(getattr(p, "hr_prompts", None) or ""),
            have_negative(getattr(p, "hr_negative_prompts", None) or ""),
        ]
    )


def any_weighted(p: "StableDiffusionProcessing") -> bool:
    from backend.text_processing.emphasis import uses_emphasis

    prompts = [
        *p.prompts,
        *p.negative_prompts,
        *(getattr(p, "hr_prompts", None) or []),
        *(getattr(p, "hr_negative_prompts", None) or []),
    ]

    return any(uses_emphasis(x) for x in prompts)


TARGET_LABEL = "NegPiP Negative Target"
TARGET_IMAGE = "Image only"
TARGET_IMAGE_TEXT = "Image + Text"

# as recorded in the infotext
TARGET_KEY = "NegPiP-Target"
TARGET_VALUE = "Image-Only"


def is_image_only(target) -> bool:
    return "".join(str(target).lower().split()) != "image+text"


def target_from_infotext(params: dict) -> Optional[str]:
    """
    only TARGET_IMAGE is recorded, so NegPiP without a target means "Image + Text"
    (including every image made before the option existed); None keeps the user's choice
    """
    if "NegPiP" not in params:
        return None
    recorded = params.get(TARGET_KEY, TARGET_IMAGE_TEXT)
    return TARGET_IMAGE if is_image_only(recorded) else TARGET_IMAGE_TEXT


def normalize_v_scaling(enabled, strength) -> float:
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() in {"1", "true", "yes", "on"}
    elif not isinstance(enabled, bool):
        enabled = enabled == 1

    if not enabled:
        return 0.0

    try:
        strength = float(strength)
    except (TypeError, ValueError):
        return 0.0

    if not math.isfinite(strength):
        return 0.0

    return max(0.0, min(2.0, strength))
