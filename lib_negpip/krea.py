# https://github.com/blue-pen5805/ComfyUI-krea2-negpip

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from scripts.negpip import NegPiP

    from backend.diffusion_engine.krea import Krea2 as Krea2Engine
    from backend.nn.krea import Attention, SingleStreamDiT
    from backend.text_processing.qwen3vl_engine import Qwen3VLTextProcessingEngine
    from modules.prompt_parser import SdConditioning

import torch
import torch.nn.functional as F
from einops import rearrange

from backend import memory_management
from backend.args import dynamic_args
from backend.attention import attention_function
from backend.quant_ops import ck
from backend.text_processing import emphasis, parsing
from lib_negpip.anima import _hook_compile_conditions
from modules import shared

_V_SCALING: ContextVar[float] = ContextVar("negpip_v_scaling", default=0.0)


_PATCHED_MODEL = None
_PATCHED_DIT = None

# Which queries read the sign-flipped values of a negative token. True: only the image
# queries, so that the text stream keeps the meaning of the prompt through all blocks.
# False: the text queries as well, the behavior before 2026-12.
_IMAGE_ONLY = True


def set_image_only(image_only: bool):
    global _IMAGE_ONLY
    _IMAGE_ONLY = bool(image_only)


# Experiment: scale the values around the mean of the unweighted tokens instead of around
# zero, so that a negative weight does not flip what all tokens have in common. Only with
# _IMAGE_ONLY; the older behavior stays as it was, to reproduce older images.
_CENTERED = False


def set_centered(centered: bool):
    global _CENTERED
    _CENTERED = bool(centered)


def build_mask(
    image_mask: torch.Tensor,
    sign_mask: torch.Tensor,
    split: bool,
    reference: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    [tokens, 1] shared by all queries, or [tokens, 2] for (image queries, text queries);
    a third channel marks the reference tokens of the centered values (split_reference)
    """
    # always two channels here, even without a negative token: the masks of all prompts
    # in a batch are stacked. collapse_mask() drops the second one when it is not needed
    if _IMAGE_ONLY:
        channels = [image_mask, torch.ones_like(sign_mask)]
        if _CENTERED and reference is not None:
            channels.append(reference.to(image_mask))
        return torch.stack(channels, dim=-1)
    if split:
        return torch.stack((image_mask, sign_mask), dim=-1)
    return sign_mask.unsqueeze(-1)


def neutralize_whitespace(hf_tokenizer, tokens: list[int], multipliers: list[float]) -> list[float]:
    """
    Never subtract a line break or other bare whitespace. It carries no concept of its
    own, and with only the image reading the flipped values the whole picture falls apart
    (seen on MOSS-Image, for a line break before as well as inside of the weighted text).
    """
    if not _IMAGE_ONLY:
        return multipliers

    return [1.0 if m < 0 and _is_whitespace(hf_tokenizer.decode([t])) else m for t, m in zip(tokens, multipliers)]


def _is_whitespace(text: str) -> bool:
    # a token such as ",\n" counts as well
    return not text.strip() or "\n" in text or "\r" in text


def reference_tokens(hf_tokenizer, tokens: list[int], multipliers: list[float]) -> Optional[torch.Tensor]:
    """
    1 for the tokens whose mean value the centered values are scaled around, else 0:
    unweighted, and neither special tokens nor whitespace, whose values are outliers
    """
    if not (_CENTERED and _IMAGE_ONLY):
        return None

    special = set(getattr(hf_tokenizer, "all_special_ids", ()))

    def is_reference(token: int, multiplier: float) -> bool:
        if multiplier != 1.0 or token in special:
            return False
        text = hf_tokenizer.decode([token])
        return not _is_whitespace(text) and not (text.startswith("<|") and text.endswith("|>"))

    return torch.tensor([float(is_reference(t, m)) for t, m in zip(tokens, multipliers)], dtype=torch.float32)


def pad_mask(mask: torch.Tensor, length: int) -> torch.Tensor:
    """extend [..., tokens, channels] with neutral tokens, which are no reference tokens"""
    padded = F.pad(mask, (0, 0, 0, length - mask.shape[-2]), value=1.0)
    if mask.shape[-1] > 2:
        padded[..., mask.shape[-2] :, 2] = 0.0
    return padded


def split_reference(mask: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(the mask as other extensions know it, the reference channel or None)"""
    if mask.size(-1) > 2:
        return mask[..., :2], mask[..., 2:]
    return mask, None


def with_mask(transformer_options: Optional[dict], mask: torch.Tensor) -> dict:
    """transformer_options with what the attention hooks read"""
    mask, reference = split_reference(mask)
    options = {**(transformer_options or {}), "negpip_mask": collapse_mask(mask)}
    if reference is not None:
        options["negpip_reference"] = reference
    return options


def text_reference(transformer_options: Optional[dict], batch: int, txtlen: int) -> Optional[torch.Tensor]:
    """the reference channel [batch, txtlen, 1], repeated like the mask, or None"""
    reference = (transformer_options or {}).get("negpip_reference", None)
    if reference is None:
        return None
    if (repeat := (batch // reference.size(0))) > 1:
        reference = reference.repeat(repeat, 1, 1)
    return reference[:, :txtlen]


def scale_values(v: torch.Tensor, weight: torch.Tensor, reference: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    the attention values of the text tokens [..., tokens, features] scaled by the weights
    [..., tokens, 1]: around zero, or around the mean of the reference tokens
    """
    if reference is None:
        return v * weight

    values = v.float()
    weight = weight.to(values)
    reference = reference.to(values)
    count = reference.sum(dim=-2, keepdim=True)
    mean = (values * reference).sum(dim=-2, keepdim=True) / count.clamp_min(1.0)
    # without any reference token (everything is weighted): the mean of all tokens
    mean = torch.where(count > 0, mean, values.mean(dim=-2, keepdim=True))
    # mean + 1 * (v - mean) is not exactly v
    return torch.where(weight == 1.0, values, mean + weight * (values - mean)).to(v.dtype)


def collapse_mask(mask: torch.Tensor) -> torch.Tensor:
    """avoid the split attention when the image and text queries read the same values"""
    if _IMAGE_ONLY and mask.size(-1) > 1 and torch.equal(mask[..., :1], mask[..., 1:]):
        return mask[..., :1]
    return mask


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


def patch_krea2_negpip(cls: "NegPiP", *, unpatch=False):
    global _PATCHED_MODEL, _PATCHED_DIT

    if unpatch != cls._patched[2]:
        return

    if unpatch:
        if _PATCHED_MODEL is not None:
            _hook_get_learned_conditioning(_PATCHED_MODEL, True)
        if _PATCHED_DIT is not None:
            _hook_dit_forward(_PATCHED_DIT, True)
            _hook_attn_forwards(_PATCHED_DIT, True)
        _hook_compile_conditions(True)

        _PATCHED_MODEL = None
        _PATCHED_DIT = None
        cls._patched[2] = False
        return

    model: "Krea2Engine" = shared.sd_model
    dit: "SingleStreamDiT" = model.forge_objects.unet.model.diffusion_model
    _hook_get_learned_conditioning(model, False)
    _hook_dit_forward(dit, False)
    _hook_attn_forwards(dit, False)
    _hook_compile_conditions(False)

    _PATCHED_MODEL = model
    _PATCHED_DIT = dit
    cls._patched[2] = True


# ================================================================================ #


def _hook_get_learned_conditioning(model: "Krea2Engine", remove: bool):
    if remove:
        if hasattr(model, "_negpip_orig_get_learned_conditioning"):
            if getattr(model.get_learned_conditioning, "_negpip", False):
                model.get_learned_conditioning = model._negpip_orig_get_learned_conditioning
            del model._negpip_orig_get_learned_conditioning
        return

    orig_get_learned_conditioning = model.get_learned_conditioning
    model._negpip_orig_get_learned_conditioning = orig_get_learned_conditioning

    engine: "Qwen3VLTextProcessingEngine" = model.text_processing_engine_qwen

    @torch.inference_mode()
    @wraps(orig_get_learned_conditioning)
    def negpip_learned_conditioning(prompt: "SdConditioning"):
        memory_management.load_model_gpu(model.forge_objects.clip.patcher)
        v_scaling = _V_SCALING.get()

        if not prompt.is_negative_prompt:
            references = [*getattr(model, "ref_latents", ())]
            if (ini_latent := getattr(model, "ini_latent", None)) is not None:
                references.insert(0, ini_latent)

            if getattr(shared.opts, "krea2_do_reference", False) and references:
                print("NegPiP Positive Disabled (Krea 2 Reference active)")
                return orig_get_learned_conditioning(prompt)

            # Mirror Forge Neo's no-reference path. In particular, consume a
            # pending img2img latent and prevent latents from a previous job
            # from leaking into the diffusion model.
            if hasattr(model, "ini_latent"):
                model.ini_latent = None
            dynamic_args.ref_latents.clear()

        # Forge Neo 2.29.2+ hard-wires Krea 2 to EmphasisNone (read-only
        # property), so follow the user setting here instead of the engine's
        emphasis_name = emphasis.get_current_option(shared.opts.emphasis).name
        if _is_legacy_engine(engine):
            engine.emphasis = emphasis.get_current_option(shared.opts.emphasis)()
        if any(emphasis.uses_emphasis(x) for x in prompt):
            dynamic_args.last_extra_generation_params["Emphasis"] = emphasis_name

        crossattn = []
        negpip_mask = []
        _count = 0
        cache = {}

        for line in prompt:
            if line not in cache:
                cache[line] = _encode_line(engine, line, emphasis_name, v_scaling)
            cond, mask = cache[line]

            _count += int((mask[..., 0] < 0).sum())

            crossattn.append(cond)
            negpip_mask.append(mask)

        if _count > 0:
            key = "Negative" if prompt.is_negative_prompt else "Positive"
            print(f"NegPiP Enable ({key}: {_count})")

        return {
            "crossattn": crossattn,
            "c_negpip_mask": negpip_mask,
        }

    negpip_learned_conditioning._negpip = True
    model.get_learned_conditioning = negpip_learned_conditioning


_ID_PAD = 151643
_ID_IM_START = 151644


def _is_legacy_engine(engine) -> bool:
    # Forge Neo through 2.29.1 ships Qwen3VLTextProcessingEngine; 2.29.2 replaced
    # it with the ComfyUI-based Qwen3VL4BEngine, which has no process_tokens
    return hasattr(engine, "process_tokens")


def _hf_tokenizer(engine):
    return engine.tokenizer if _is_legacy_engine(engine) else engine.tokenizer.tokenizer


def _encode_tokens(engine, batch_tokens: list[list[int]]) -> torch.Tensor:
    """encode without weights; returns [batch, layers, sequence, features]"""
    if _is_legacy_engine(engine):
        return engine.process_tokens(batch_tokens, [[1.0] * len(t) for t in batch_tokens])
    return engine.text_encoder(batch_tokens)[0]


def _strip_template(out: torch.Tensor, tokens: list[int]) -> torch.Tensor:
    """
    port of the template stripping in Forge Neo's Krea 2 text engine;
    [batch, layers, sequence, features] -> [batch, sequence, layers * features]
    """
    template_end = 0
    count_im_start = 0

    for i, token in enumerate(tokens):
        if token == _ID_IM_START and count_im_start < 2:
            template_end = i
            count_im_start += 1

    if out.shape[2] > (template_end + 3):
        if tokens[template_end + 1] == 872 and tokens[template_end + 2] == 198:
            template_end += 3

    out = out[:, :, template_end:]

    b, n, seq, h = out.shape
    return out.permute(0, 2, 1, 3).reshape(b, seq, n * h)


def _tokenize_line_negpip(
    engine: "Qwen3VLTextProcessingEngine", line: str, emphasis_name: str
) -> tuple[list, list[float]]:
    """
    tokenize like Qwen3VLTextProcessingEngine.tokenize_line, but apply the chat
    template once around the whole prompt instead of once per weighted segment,
    so that the weights only cover the user text
    """

    parsed = parsing.parse_prompt_attention(line, emphasis_name)
    if emphasis_name == "Ignore":
        parsed = [(text, 1.0) for text, _ in parsed]

    if all(weight == 1.0 for _, weight in parsed):
        if _is_legacy_engine(engine):
            chunk = engine.tokenize_line(line)[0]
            return chunk.tokens, chunk.multipliers

        text = "".join(text for text, _ in parsed).strip()
        tokens = _hf_tokenizer(engine)(engine.llama_template.format(text))["input_ids"]
        return tokens, [1.0] * len(tokens)

    prefix, suffix = engine.llama_template.split("{}")
    tokenized = _hf_tokenizer(engine)([prefix, *(text for text, _ in parsed), suffix])["input_ids"]

    tokens = list(tokenized[0])
    multipliers = [1.0] * len(tokens)

    for segment, (_, weight) in zip(tokenized[1:-1], parsed):
        tokens.extend(segment)
        multipliers.extend([weight] * len(segment))

    tokens.extend(tokenized[-1])
    multipliers.extend([1.0] * len(tokenized[-1]))

    return tokens, multipliers


def _encode_line(
    engine: "Qwen3VLTextProcessingEngine",
    line: str,
    emphasis_name: str,
    v_scaling: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, multipliers = _tokenize_line_negpip(engine, line, emphasis_name)
    multipliers = neutralize_whitespace(_hf_tokenizer(engine), tokens, multipliers)

    neutral = [1.0] * len(multipliers)
    encoder_fade = min(max(v_scaling, 0.0), 1.0)
    if encoder_fade >= 1.0:
        encoder_scales = [1.0] * len(multipliers)
    else:
        # Fade the ComfyUI-compatible encoder lerp out continuously as V-scaling
        # takes over, while retaining the exact endpoints at Strength 0 and 1.
        encoder_scales = [abs(m) + (1.0 - abs(m)) * encoder_fade for m in multipliers]
    magnitude_idx = [i for i, scale in enumerate(encoder_scales) if scale != 1.0]

    if magnitude_idx:
        # apply the weight magnitudes on the encoder output, by lerping between a
        # neutral (empty) encoding and the actual encoding; scaling the input
        # embeddings instead barely has any effect, as Qwen3-VL RMSNorms them away
        reference = [_ID_PAD] * len(tokens)
        z = _encode_tokens(engine, [tokens, reference])
        cond, ref = z[0:1], z[1:2]

        idx = torch.tensor(magnitude_idx, device=cond.device, dtype=torch.long)
        scale = torch.tensor(
            [encoder_scales[i] for i in magnitude_idx],
            device=cond.device,
            dtype=cond.dtype,
        ).reshape(1, 1, -1, 1)
        cond[:, :, idx, :] = torch.lerp(ref[:, :, idx, :], cond[:, :, idx, :], scale)
    else:
        cond = _encode_tokens(engine, [tokens])

    reference = reference_tokens(_hf_tokenizer(engine), tokens, multipliers)
    weights = torch.tensor(multipliers, dtype=torch.float32)
    ones = torch.ones_like(weights)
    sign_mask = torch.where(weights < 0, -ones, ones)
    if v_scaling > 0.0:
        # Strength is an exponent: 0 gives the sign-only mask, 1 gives the raw
        # weight, and values above 1 strengthen magnitude without crossing zero.
        # Floor |w| so a zero weight still fades continuously from the sign-only
        # mask at Strength 0 instead of snapping to 0 for any Strength above it.
        image_mask = sign_mask * weights.abs().clamp_min(1e-4).pow(v_scaling)
        mask = build_mask(image_mask, sign_mask, split=True, reference=reference)
    else:
        mask = build_mask(sign_mask, sign_mask, split=False, reference=reference)

    cond = _strip_template(cond, tokens)
    mask = _strip_template(mask.reshape(1, 1, mask.shape[0], mask.shape[1]), tokens)

    if mask.shape[1] < cond.shape[1]:
        mask = pad_mask(mask, cond.shape[1])
    elif mask.shape[1] > cond.shape[1]:
        mask = mask[:, : cond.shape[1]]

    cond, mask = _reshape_conditioning_for_dit(cond, mask, _PATCHED_DIT)

    return cond, mask.to(device=cond.device, dtype=cond.dtype)


def _reshape_conditioning_for_dit(
    cond: torch.Tensor,
    mask: torch.Tensor,
    dit: Optional["SingleStreamDiT"],
) -> tuple[torch.Tensor, torch.Tensor]:
    # Forge Neo through 2.27 keeps conditioning flattened here and unpacks it
    # inside SingleStreamDiT.forward(). Newer versions expect the text engine
    # to return the tapped encoder layers as a separate dimension.
    if dit is None:
        raise RuntimeError("Krea 2 DiT is not initialized for NegPiP conditioning")

    if hasattr(dit, "_unpack_context"):
        return cond, mask

    if cond.ndim != 3:
        raise RuntimeError(
            f"Unexpected Krea 2 conditioning shape: expected 3 dimensions, got {tuple(cond.shape)}"
        )

    batch, sequence, fused = cond.shape
    layers = dit.txtlayers
    features = dit.txtdim
    expected = layers * features
    if fused != expected:
        raise RuntimeError(
            f"Unexpected Krea 2 conditioning width: expected {layers}x{features}={expected}, got {fused}"
        )

    cond = cond.reshape(batch * sequence, layers, features)
    mask = mask.reshape(batch * sequence, mask.shape[-1])
    return cond, mask


def _hook_dit_forward(dit: "SingleStreamDiT", remove: bool):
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
    def negpip_forward(
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        transformer_options: dict = {},
        **kwargs,
    ):
        negpip_mask: Optional[torch.Tensor] = kwargs.pop("c_negpip_mask", None)

        if negpip_mask is not None:
            if negpip_mask.ndim == 4:
                negpip_mask = negpip_mask.squeeze(1)
            transformer_options = with_mask(transformer_options, negpip_mask)

        return orig_forward(
            x,
            timesteps,
            context,
            attention_mask=attention_mask,
            transformer_options=transformer_options,
            **kwargs,
        )

    negpip_forward._negpip = True
    dit.forward = negpip_forward


def _hook_attn_forwards(dit: "SingleStreamDiT", remove: bool):
    for block in getattr(dit, "blocks", ()):
        _hook_attn_forward(block.attn, remove)


def _hook_attn_forward(module: "Attention", remove: bool):
    if remove:
        if hasattr(module, "_negpip_orig_forward"):
            if getattr(module.forward, "_negpip", False):
                module.forward = module._negpip_orig_forward
            del module._negpip_orig_forward
        return

    orig_forward = module.forward
    module._negpip_orig_forward = orig_forward

    @torch.inference_mode()
    @wraps(orig_forward)
    def negpip_forward(
        x: torch.Tensor,
        freqs: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        transformer_options: dict = {},
    ):
        negpip_mask: torch.Tensor = transformer_options.get("negpip_mask", None)
        if negpip_mask is None:
            return orig_forward(x, freqs, mask, transformer_options)

        q, k, v, gate = module.wq(x), module.wk(x), module.wv(x), module.gate(x)

        m = negpip_mask.to(v)
        if (batch := (x.size(0) // m.size(0))) > 1:
            m = m.repeat(batch, 1, 1)
        txtlen = min(m.size(1), v.size(1))
        split_queries = m.size(-1) > 1
        image_mask = m[..., :1]
        sign_mask = m[..., -1:]

        # The last channel is what the text queries read. When image queries need
        # different values, reuse this V tensor after text attention instead
        # of retaining a second head-expanded copy.
        v[:, :txtlen] = v[:, :txtlen] * sign_mask[:, :txtlen]

        q = rearrange(q, "B L (H D) -> B H L D", H=module.heads)
        k = rearrange(k, "B L (H D) -> B H L D", H=module.kvheads)
        v = rearrange(v, "B L (H D) -> B H L D", H=module.kvheads)
        q, k = module.qknorm(q, k)
        if freqs is not None:
            q, k = ck.apply_rope(q, k, freqs)
        if module.kvheads != module.heads:
            rep = module.heads // module.kvheads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if not split_queries:
            out = attention_function(q, k, v, module.heads, mask=mask, skip_reshape=True, transformer_options=transformer_options)
        else:
            txt_mask = _slice_query_mask(mask, 0, txtlen, q.size(2))
            img_mask = _slice_query_mask(mask, txtlen, q.size(2), q.size(2))
            out_txt = attention_function(q[:, :, :txtlen], k, v, module.heads, mask=txt_mask, skip_reshape=True, transformer_options=transformer_options)

            image_ratio = (image_mask * sign_mask).unsqueeze(1)
            reference = text_reference(transformer_options, x.size(0), txtlen)
            if reference is not None:
                reference = reference.unsqueeze(1)
            v[:, :, :txtlen] = scale_values(v[:, :, :txtlen], image_ratio[:, :, :txtlen], reference)
            out_img = attention_function(q[:, :, txtlen:], k, v, module.heads, mask=img_mask, skip_reshape=True, transformer_options=transformer_options)
            out = torch.cat((out_txt, out_img), dim=1)
        return module.wo(out * F.sigmoid(gate))

    negpip_forward._negpip = True
    module.forward = negpip_forward


def _slice_query_mask(mask: Optional[torch.Tensor], start: int, end: int, query_len: int):
    if mask is not None and mask.ndim >= 3 and mask.shape[-2] == query_len:
        return mask[..., start:end, :]
    return mask
