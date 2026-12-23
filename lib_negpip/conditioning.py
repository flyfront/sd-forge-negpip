# The hook that carries the per-token mask from the conditioning dict of the text encoder
# hooks to the DiT (Anima, Krea 2, MOSS-Image, MiniMax H3).

from functools import wraps

from backend.sampling import condition, sampling_function


def hook_compile_conditions(remove: bool):
    if remove:
        for module in (condition, sampling_function):
            if getattr(module.compile_conditions, "_negpip", False):
                module.compile_conditions = module.compile_conditions._negpip_orig
        return

    if getattr(condition.compile_conditions, "_negpip", False):
        return

    # keep the original in the closure rather than on the module, so that hooking
    # twice cannot make the wrapper call itself
    orig_compile_conditions = condition.compile_conditions

    @wraps(orig_compile_conditions)
    def compile_conditions(cond):
        if cond is None:
            return None

        if isinstance(cond, dict) and "crossattn" in cond and "vector" not in cond:
            cross_attn = cond["crossattn"]
            model_conds = {"c_crossattn": condition.ConditionCrossAttn(cross_attn)}
            if "c_negpip_mask" in cond:
                model_conds["c_negpip_mask"] = condition.Condition(
                    cond["c_negpip_mask"]
                )
            return [dict(cross_attn=cross_attn, model_conds=model_conds)]

        return orig_compile_conditions(cond)

    compile_conditions._negpip = True
    compile_conditions._negpip_orig = orig_compile_conditions
    condition.compile_conditions = compile_conditions
    sampling_function.compile_conditions = compile_conditions
