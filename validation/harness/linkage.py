"""Realized contiguity evaluator comparing static predictions against full-bufferization memref layouts.

Composes each operand's realized memref strides (BuiltinTypes.cpp:779-792) with its
indexing map to compute the innermost-dimension coefficient and verdict. Dynamic strides
affecting the innermost dim yield indeterminate (not scored).

Non-contiguous resolutions (checked in order):
  folded-away    op missing or indexing map changed
  inserted-copy  both outcome runs allocate a new buffer
  indeterminate  dynamic innermost coefficient or non-strided layout
  model-error    realized coefficient is 0 or 1
  map-carried    in place with static innermost coefficient outside {0, 1}
"""

from __future__ import annotations

from dataclasses import dataclass

from . import ir, join

SCORED_VERDICTS = ("contiguous", "invariant", "non-contiguous")


def verdict_of(coeff: int) -> str:
    if coeff == 1:
        return "contiguous"
    if coeff == 0:
        return "invariant"
    return "non-contiguous"


@dataclass(frozen=True)
class RealizedContiguity:
    status: str                  # "ok", "unsupported-layout", "unsupported-map", "not-a-memref"
    strides: tuple | None
    iteration_coeffs: tuple | None   # per dim: int, or None when it depends on a dynamic stride
    innermost_coeff: int | None

    @property
    def verdict(self) -> str:
        if self.status != "ok":
            return self.status
        return "indeterminate" if self.innermost_coeff is None else verdict_of(self.innermost_coeff)


def realized_contiguity(type_text: str, indexing_map: str, innermost_dim: int) -> RealizedContiguity:
    shaped_type = ir.parse_shaped(type_text)
    if shaped_type is None or shaped_type.kind != "memref":
        return RealizedContiguity("not-a-memref", None, None, None)
    if shaped_type.strides is None:
        return RealizedContiguity("unsupported-layout", None, None, None)
    affine_map = ir.parse_affine_map(indexing_map)
    if affine_map is None or len(affine_map.results) != len(shaped_type.strides):
        return RealizedContiguity("unsupported-map", shaped_type.strides, None, None)
    coeffs = [0] * affine_map.num_dims
    dynamic = [False] * affine_map.num_dims
    for result_idx, result_dim in enumerate(affine_map.results):
        if isinstance(result_dim, int):
            if shaped_type.strides[result_idx] is None:
                dynamic[result_dim] = True
            else:
                coeffs[result_dim] += shaped_type.strides[result_idx]
    per_dim = tuple(None if dynamic[dim_idx] else coeffs[dim_idx] for dim_idx in range(affine_map.num_dims))
    innermost = per_dim[innermost_dim] if per_dim and innermost_dim < len(per_dim) else 0
    return RealizedContiguity("ok", shaped_type.strides, per_dim, innermost)


def depends_on_dynamic_stride(type_text: str, indexing_map: str, innermost_dim: int) -> bool:
    """Whether the innermost coefficient reads a dynamic stride. Written separately from
    realized_contiguity() so the routing check does not grade realized_contiguity() with itself."""
    shaped_type = ir.parse_shaped(type_text)
    affine_map = ir.parse_affine_map(indexing_map)
    if shaped_type is None or shaped_type.strides is None or affine_map is None:
        return True
    return any(
        result_dim == innermost_dim and shaped_type.strides[result_idx] is None
        for result_idx, result_dim in enumerate(affine_map.results)
    )


def records(snapshot: dict, pairs: list[join.Pair]) -> list[dict]:
    """One record per joined operand."""
    out = []
    for pair in pairs:
        snap_op = snapshot["ops"][pair.op_index]
        snap_operand = next(
            operand for operand in snap_op["operands"] if operand["operand_number"] == pair.operand_number
        )
        rec = {
            "op_loc": snap_op["loc"],
            "operand_number": pair.operand_number,
            "tag": pair.tag,
            "role": snap_operand["role"],
            "indexing_map": snap_operand["indexing_map"],
            "innermost_dim": snap_op["innermost_dim"],
            "prediction_verdict": snap_operand["verdict"],
            "prediction_coeff": snap_operand["innermost_coeff"],
            "prediction_assumed_strides": snap_operand["assumed_strides"],
            "prediction_iteration_coeffs": snap_operand["iteration_coeffs"],
        }
        analysis_only = pair.targets.get("analysis_only")
        full = pair.targets.get("full")
        rec["analysis_only_found"] = analysis_only is not None
        rec["full_found"] = full is not None
        rec["analysis_only_inplace"] = (
            join._inplace(analysis_only[0].op, analysis_only[1]) if analysis_only else None
        )
        rec["analysis_only_root"] = (
            join.analysis_only_root(analysis_only[0].func, analysis_only[0].op, analysis_only[1]).to_json()
            if analysis_only else None
        )
        rec["full_root"] = (
            join.full_root(full[0].func, full[0].op, full[1]).to_json()
            if full else None
        )
        folded = full is None or full[0].operands[full[1]].indexing_map != snap_operand["indexing_map"]
        if full is not None:
            ir_operand = full[0].operands[full[1]]
            realized = realized_contiguity(ir_operand.type, ir_operand.indexing_map, snap_op["innermost_dim"])
            rec["outcome_type"] = ir_operand.type
            rec["outcome_strides"] = list(realized.strides) if realized.strides is not None else None
            rec["realized_iteration_coeffs"] = (
                list(realized.iteration_coeffs) if realized.iteration_coeffs is not None else None
            )
            rec["realized_coeff"] = realized.innermost_coeff
            rec["realized_verdict"] = realized.verdict
            has_dynamic_stride = realized.strides is not None and any(
                stride is None for stride in realized.strides
            )
            # When the indexing map is invariant in the innermost dim, coefficient 0 holds
            # regardless of dynamic strides; dynamic/unscored operands are also not layout-informative.
            rec["layout_informative"] = (
                realized.innermost_coeff is not None
                and not (has_dynamic_stride and realized.innermost_coeff == 0)
            )
        else:
            rec.update(outcome_type=None, outcome_strides=None, realized_iteration_coeffs=None,
                       realized_coeff=None, realized_verdict="missing", layout_informative=False)
        scored = (not folded and rec["realized_coeff"] is not None
                  and snap_operand["verdict"] in SCORED_VERDICTS)
        rec["scoring_status"] = "scored" if scored else "not-scored"
        rec["coeff_agrees"] = rec["prediction_coeff"] == rec["realized_coeff"] if scored else None
        rec["verdict_agrees"] = rec["prediction_verdict"] == rec["realized_verdict"] if scored else None
        rec["resolution"] = resolution(rec, folded) if snap_operand["verdict"] == "non-contiguous" else None
        out.append(rec)
    return out


def resolution(rec: dict, folded: bool) -> str:
    if folded:
        return "folded-away"
    analysis_only, full = rec["analysis_only_root"], rec["full_root"]
    if analysis_only and full and analysis_only["kind"] == "new-buffer" and full["kind"] == "new-buffer":
        return "inserted-copy"
    if rec["realized_coeff"] is None:
        return "indeterminate"
    if rec["realized_coeff"] in (0, 1):
        return "model-error"
    return "map-carried"
