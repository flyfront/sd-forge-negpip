# The hook that carries the per-token mask from the conditioning dict of the text encoder
# hooks to the DiT (Anima, Krea 2, MOSS-Image).

from functools import wraps

from backend.sampling import condition, sampling_function


def hook_compile_conditions(remove: bool):
    if remove:
        if hasattr(condition, "orig_forward"):
            condition.compile_conditions = condition.orig_forward
            sampling_function.compile_conditions = condition.orig_forward
            del condition.orig_forward
        return

    condition.orig_forward = condition.compile_conditions

    @wraps(condition.orig_forward)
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

        return condition.orig_forward(cond)

    condition.compile_conditions = compile_conditions
    sampling_function.compile_conditions = compile_conditions
