# MiniMax H3 / MiniMax-H3-Image, through the extensions that bring them to Forge Neo:
#
# - https://github.com/aoleg/pruna-P-H3-Image-forge-neo (still images)
# - https://github.com/eduardoabreu81/minimax-h3-forge-neo (the one it was forked from)
#
# Both name the engine MiniMaxH3Engine and run one joint attention over the packed sequence
# [text | condition rows | audio | video], without a batch dimension and with the text first.
#
# Unlike Krea 2 and MOSS-Image, the attention is not rewritten here: it reaches Forge's
# attention_function, which hands the call to transformer_options["optimized_attention_override"].
# The refiner over the text alone gets no transformer_options and so keeps the original values.

import copy
import unicodedata
import weakref
from functools import lru_cache, wraps
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from scripts.negpip import NegPiP

    from modules.prompt_parser import SdConditioning

import torch

from backend.args import dynamic_args
from backend.text_processing import emphasis, parsing
from lib_negpip.conditioning import hook_compile_conditions
from lib_negpip.weighting import neutralize_whitespace, split_weights, v_scaling_strength
from modules import shared

# weak references: after a generation that failed (out of memory), a strong one would keep
# the weights of this model in VRAM while Forge loads the next
_PATCHED_MODEL: Optional[weakref.ref] = None
_PATCHED_DIT: Optional[weakref.ref] = None

_OVERRIDE = "optimized_attention_override"


def is_minimax_h3(model) -> bool:
    return type(model).__name__ == "MiniMaxH3Engine"


def _unsupported(model, dit) -> Optional[str]:
    """a reason not to patch this implementation, or None"""
    engine = getattr(model, "text_processing_engine_h3", None)
    if engine is None:
        return "the engine has no text engine"
    if not hasattr(engine, "tokens"):
        return "the text engine has no tokens"
    if hasattr(engine, "donor_tokenizer"):
        return "this text encoder uses the tokens of another model"
    if not hasattr(getattr(getattr(engine, "tokenizer", None), "tokenizer", None), "convert_ids_to_tokens"):
        return "the tokenizer cannot tell the text of its tokens"
    if not hasattr(dit, "blocks"):
        return "the DiT has no blocks"
    return None


def patch_h3_negpip(cls: "NegPiP", *, unpatch=False) -> bool:
    global _PATCHED_MODEL, _PATCHED_DIT

    if unpatch != cls._patched[4]:
        return True

    if unpatch:
        if _PATCHED_MODEL is not None and (model := _PATCHED_MODEL()) is not None:
            _hook_get_learned_conditioning(model, True)
        if _PATCHED_DIT is not None and (dit := _PATCHED_DIT()) is not None:
            _hook_dit_forward(dit, True)
        hook_compile_conditions(True)

        _PATCHED_MODEL = None
        _PATCHED_DIT = None
        cls._patched[4] = False
        return True

    model = shared.sd_model
    dit = model.forge_objects.unet.model.diffusion_model

    problem = _unsupported(model, dit)
    if problem is not None:
        print(f"NegPiP Disabled (MiniMax H3: {problem})")
        return False

    _hook_get_learned_conditioning(model, False)
    _hook_dit_forward(dit, False)
    hook_compile_conditions(False)

    _PATCHED_MODEL = weakref.ref(model)
    _PATCHED_DIT = weakref.ref(dit)
    cls._patched[4] = True
    return True


# ================================================================================ #


def _hook_get_learned_conditioning(model, remove: bool):
    if remove:
        if hasattr(model, "_negpip_orig_get_learned_conditioning"):
            if getattr(model.get_learned_conditioning, "_negpip", False):
                model.get_learned_conditioning = model._negpip_orig_get_learned_conditioning
            del model._negpip_orig_get_learned_conditioning
        return

    orig_get_learned_conditioning = model.get_learned_conditioning
    model._negpip_orig_get_learned_conditioning = orig_get_learned_conditioning

    @torch.inference_mode()
    @wraps(orig_get_learned_conditioning)
    def negpip_learned_conditioning(prompt: "SdConditioning"):
        v_scaling = v_scaling_strength()
        emphasis_name = emphasis.get_current_option(shared.opts.emphasis).name
        parsed = [_parse_line(line, emphasis_name) for line in prompt]
        if _drops_first_row(model):
            # give it a line break to drop, or the first word of "(red fruit:-1), an apple"
            # would be lost and only " fruit" subtracted
            parsed = [("\n" + text, [1.0, *weights]) if weights and weights[0] != 1.0 else (text, weights) for text, weights in parsed]

        # the extension encodes the prompt without the weights, with whatever it puts in
        # front of it (pictures, labels); a copy, to keep the attributes of SdConditioning
        plain = copy.copy(prompt)
        plain[:] = [text for text, _ in parsed]
        conds = orig_get_learned_conditioning(plain)

        negpip_mask = []
        _count = 0
        cache = {}

        for line, (text, char_weights), cond in zip(prompt, parsed, conds):
            if line not in cache:
                cache[line] = _build_mask(model, text, char_weights, cond.shape[0], v_scaling)
            mask = cache[line]
            _count += int((mask[:, 0] < 0).sum())
            negpip_mask.append(mask.to(cond))

        if any(emphasis.uses_emphasis(x) for x in prompt):
            dynamic_args.last_extra_generation_params["Emphasis"] = emphasis_name

        if _count > 0:
            key = "Negative" if getattr(prompt, "is_negative_prompt", False) else "Positive"
            print(f"NegPiP Enable ({key}: {_count})")

        return {
            "crossattn": list(conds),
            "c_negpip_mask": negpip_mask,
        }

    negpip_learned_conditioning._negpip = True
    model.get_learned_conditioning = negpip_learned_conditioning


def _drops_first_row(model) -> bool:
    """
    P-H3-Image's text encoder, and Molmo2 with a projection that has a sink, replace the
    first row by a fixed one that stands for no word
    """
    transformer = getattr(model.text_processing_engine_h3.text_encoder, "transformer", None)
    sink = getattr(getattr(transformer, "projection", None), "sink", None)
    return hasattr(transformer, "text_connector") or sink is not None


def _parse_line(line: str, emphasis_name: str) -> tuple[str, list[float]]:
    """the prompt without its weights, and the weight of each of its characters"""
    text = ""
    char_weights = []
    for segment, weight in parsing.parse_prompt_attention(line, emphasis_name):
        if segment == "BREAK" and weight == -1.0:
            # no chunking here; the parser ate the whitespace around the word
            segment, weight = " BREAK ", 1.0
        elif emphasis_name == "Ignore":
            weight = 1.0
        # as Qwen's tokenizer does, so that its tokens can be matched to the characters
        segment = unicodedata.normalize("NFC", segment)
        text += segment
        char_weights.extend([weight] * len(segment))
    return text, char_weights


@lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    """the characters a byte-level BPE (GPT-2, Qwen) writes the bytes of its tokens with"""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    decoder = {chr(b): b for b in printable}
    others = [b for b in range(256) if b not in printable]
    decoder.update({chr(256 + n): b for n, b in enumerate(others)})
    return decoder


def _token_spans(hf_tokenizer, text: str, tokens: list[int]) -> Optional[list[range]]:
    """
    the characters of the text each token covers, or None when the tokens do not spell it.
    Forge loads the Python tokenizer, which has no return_offsets_mapping
    """
    char_of_byte = [i for i, c in enumerate(text) for _ in c.encode("utf-8", "surrogatepass")]
    decoder = _byte_decoder()
    added = hf_tokenizer.get_added_vocab()

    spans = []
    spelled = b""
    for token in hf_tokenizer.convert_ids_to_tokens(tokens):
        start = len(spelled)
        spelled += token.encode("utf-8") if token in added else bytes(decoder[c] for c in token)
        chars = char_of_byte[start : len(spelled)]
        # a token may hold only some bytes of a character
        spans.append(range(chars[0], chars[-1] + 1) if chars else range(0))
    return spans if spelled == text.encode("utf-8", "surrogatepass") else None


def _token_weights(hf_tokenizer, text: str, char_weights: list[float]) -> tuple[list[int], Optional[list[float]]]:
    """
    tokens of the whole text, each with the weight of its first letter or digit, or else of
    its first visible character: the BPE merges a space or a comma into the start of a word
    (" red", ",d" + "og"), and that belongs to the segment before
    """
    tokens = list(hf_tokenizer(text, add_special_tokens=False)["input_ids"])
    spans = _token_spans(hf_tokenizer, text, tokens)
    if spans is None:
        return tokens, None

    weights = []
    for span in spans:
        visible = [i for i in span if not text[i].isspace()]
        position = next((i for i in visible if text[i].isalnum()), visible[0] if visible else None)
        weights.append(1.0 if position is None else char_weights[position])
    return tokens, weights


def _build_mask(model, text: str, char_weights: list[float], length: int, v_scaling: float) -> torch.Tensor:
    """[length, 2]: the factor of the values of each text row, for the generated rows and for the others"""
    mask = torch.ones(length, 2)
    if all(w == 1.0 for w in char_weights):
        return mask

    engine = model.text_processing_engine_h3
    hf_tokenizer = engine.tokenizer.tokenizer
    tokens, multipliers = _token_weights(hf_tokenizer, text, char_weights)

    # a blank reference for part of the denoising carries the prompt twice: after the picture, and alone
    pictures = bool(model.condition_images()) if hasattr(model, "condition_images") else False
    twice = pictures and getattr(model, "blank_window", None) is not None
    count = len(tokens)
    expected = count * (2 if twice else 1)

    if (
        multipliers is None
        or tokens != [token for token, _ in engine.tokens(text)[0]]
        or expected > length
        or (expected != length and not pictures)
    ):
        print("NegPiP: the tokens of the prompt do not match those of the text encoder; its weights are ignored")
        return mask

    multipliers = neutralize_whitespace(hf_tokenizer, tokens, multipliers)
    # nothing is left to the text encoder: H3 has no neutral encoding to fade a token towards. So without
    # V-Scaling, positive weights have no effect and negative ones stop at -1
    _, weights = split_weights(multipliers, v_scaling, weak_negatives_in_values=True)

    # the prompt comes last, behind the pictures and their labels
    mask[length - count :] = weights
    if twice:
        mask[length - 2 * count : length - count] = weights

    if _drops_first_row(model):
        mask[0] = 1.0
        if twice:
            mask[length - count] = 1.0

    return mask


# ================================================================================ #


def _hook_dit_forward(dit, remove: bool):
    if remove:
        if hasattr(dit, "_negpip_orig_forward"):
            if getattr(dit.forward, "_negpip", False):
                dit.forward = dit._negpip_orig_forward
            del dit._negpip_orig_forward
        return

    orig_forward = dit.forward
    dit._negpip_orig_forward = orig_forward

    @torch.inference_mode()
    @wraps(orig_forward)
    def negpip_forward(x, timestep, context, transformer_options=None, **kwargs):
        mask: Optional[torch.Tensor] = kwargs.pop("c_negpip_mask", None)
        options = transformer_options or {}

        if mask is None or bool((mask == 1.0).all()):
            return orig_forward(x, timestep, context, transformer_options=options, **kwargs)

        override = _AttentionOverride(mask, options.get(_OVERRIDE))
        generation = getattr(dit, "generation", None)
        # the sparse attention of eduardoabreu81's version projects and attends in one kernel
        # call, where the values cannot differ between the queries
        sparse = getattr(generation, "sparse", None)
        if sparse is not None:
            generation.sparse = None
        try:
            out = orig_forward(x, timestep, context, transformer_options={**options, _OVERRIDE: override}, **kwargs)
        finally:
            if sparse is not None:
                generation.sparse = sparse

        if not override.applied:
            print("NegPiP: the attention of MiniMax H3 did not go through Forge; the weights had no effect")
        return out

    negpip_forward._negpip = True
    dit.forward = negpip_forward


class _AttentionOverride:
    """
    Lets the rows being generated read the weighted values of the text, and every other row
    (the text itself, reference pictures, keyframes) the original ones.
    """

    def __init__(self, mask: torch.Tensor, previous=None):
        self.mask = mask  # [batch, text rows, 2]
        self.previous = previous
        self.weights: dict[tuple[int, int], Optional[torch.Tensor]] = {}
        self.applied = False

    def __call__(self, func, q, k, v, heads, *args, **kwargs):
        def attend(q, v):
            if self.previous is not None:
                return self.previous(func, q, k, v, heads, *args, **kwargs)
            return func(q, k, v, heads, *args, **kwargs)

        options = kwargs.get("transformer_options") or {}
        layout = options.get("minimax_h3_layout")
        # q, k, v: [1, heads, rows, head_dim]
        if layout is None or q.ndim != 4 or layout.seq_len != q.shape[2]:
            return attend(q, v)

        self.applied = True
        _, text_len, _ = layout.segments[0]
        weights = self._weights(options.get("minimax_h3_item", 0), text_len)
        if weights is None:
            return attend(q, v)

        start = next(a for a, _, kind in layout.segments if kind in ("audio", "video"))
        others = attend(q[:, :, :start], v)
        # v is a fresh projection and has been read: reuse it instead of holding a second copy
        v[:, :, :text_len] *= weights.to(v)
        generated = attend(q[:, :, start:], v)
        return torch.cat((others, generated), dim=1)

    def _weights(self, item: int, text_len: int) -> Optional[torch.Tensor]:
        """[1, 1, text_len, 1], or None when nothing is weighted; one lookup per forward instead of per block"""
        key = (item, text_len)
        if key not in self.weights:
            rows = self.mask[item, :, 0]
            if rows.shape[0] != text_len:
                # a blank reference: the part with the picture comes first and is the longer one
                rows = rows[:text_len] if 2 * text_len > rows.shape[0] else rows[-text_len:]
            self.weights[key] = None if bool((rows == 1.0).all()) else rows.reshape(1, 1, -1, 1)
        return self.weights[key]
