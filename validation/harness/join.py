"""Operand-identity join and buffer-root tracing between prediction snapshots and IR.

Joins snapshot operands to IR operands via the operand_tags attribute, checks the join
against structural matching (role, shape, indexing map) as an independent witness, and
traces operand buffer roots across analysis-only and full bufferization outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import ir

TAG_ATTR = "operand_tags"
# At the pin: OneShotAnalysis.cpp:81. One entry per op operand: "none" for a non-tensor
# operand, "true"/"false" for a tensor operand (:89-104). Written on every op only when
# test-analysis-only is set (:1252-1260, :1344-1345); a module run then returns before
# rewriting anything (OneShotModuleBufferize.cpp:632-633). A bufferized linalg op keeps
# its location and attributes (Linalg/Transforms/BufferizableOpInterfaceImpl.cpp:77-78).
INPLACE_ATTR = "__inplace_operands_attr__"

# Ops whose result is a view of operand 0, on each side of bufferization.
TENSOR_VIEWS = ("tensor.extract_slice", "tensor.cast", "tensor.expand_shape", "tensor.collapse_shape")
MEMREF_VIEWS = ("memref.subview", "memref.cast", "memref.expand_shape", "memref.collapse_shape",
                "memref.reinterpret_cast")
TENSOR_ALLOCS = ("bufferization.alloc_tensor", "tensor.empty")
MEMREF_ALLOCS = ("memref.alloc", "memref.alloca")
# scf.for operands are (lower bound, upper bound, step, inits...); its body's block
# arguments are (induction variable, iter_args...).
FOR_INIT_BASE = 3


class JoinError(ValueError):
    pass


@dataclass(frozen=True)
class IROperand:
    index: int
    role: str            # "ins" or "outs"
    type: str
    shape: tuple | None
    indexing_map: str


@dataclass(frozen=True)
class IROp:
    func: ir.Op
    op: ir.Op
    tags: tuple
    loc: str | None
    operands: tuple      # of IROperand


def read_op(func: ir.Op, op: ir.Op, tags: list[str]) -> IROp:
    seg = op.prop("operandSegmentSizes")
    maps = op.prop("indexing_maps")
    if seg is None or maps is None:
        raise JoinError(f"{op.name} at {op.loc}: no operandSegmentSizes/indexing_maps property")
    ins, outs = ir.i32_array(seg)
    maps = ir.affine_maps(maps)
    if ins + outs != len(op.operands) or len(maps) != len(op.operands) or len(tags) != len(op.operands):
        raise JoinError(f"{op.name} at {op.loc}: {len(op.operands)} operands, segments {ins}+{outs}, "
                        f"{len(maps)} maps, {len(tags)} tags")
    operands = []
    for operand_idx, operand_type in enumerate(op.operand_types):
        shaped = ir.parse_shaped(operand_type)
        operands.append(IROperand(index=operand_idx, role="ins" if operand_idx < ins else "outs",
                                  type=operand_type,
                                  shape=shaped.shape if shaped else None,
                                  indexing_map=maps[operand_idx]))
    return IROp(func=func, op=op, tags=tuple(tags), loc=op.loc, operands=tuple(operands))


def tagged(module: ir.Op) -> list[IROp]:
    return [read_op(func, op, tags) for func, op, tags in ir.tagged_ops(module, TAG_ATTR)]


@dataclass(frozen=True)
class Pair:
    """Snapshot operand (op index, operand index) -> IR operand index, per IR file."""
    op_index: int
    operand_number: int
    tag: str
    targets: dict        # IR name -> (IROp, operand index) or None when the op was not found


def find_by_tags(ops: list[IROp], tags: tuple) -> list[IROp]:
    return [ir_op for ir_op in ops if ir_op.tags == tags]


def tag_join(snapshot: dict, modules: dict[str, ir.Op]) -> tuple[list[Pair], list[str]]:
    """Join every snapshot operand to its op operand in each module. Returns the pairs
    and the problems found while joining (an op missing, found twice, or untagged)."""
    problems, pairs = [], []
    tagged_by = {name: tagged(module) for name, module in modules.items() if module is not None}
    for op_idx, snap_op in enumerate(snapshot["ops"]):
        tags = tuple(operand["tag"] for operand in snap_op["operands"])
        if not all(tags):
            problems.append(f"snapshot op {snap_op['loc']} has operands without a tag: {list(tags)}")
        if len(set(tags)) != len(tags):
            problems.append(f"snapshot op {snap_op['loc']} repeats a tag: {list(tags)}")
        found = {}
        for name in modules:
            hits = find_by_tags(tagged_by.get(name, []), tags)
            if len(hits) != 1:
                problems.append(f"{name}: {len(hits)} ops carry {TAG_ATTR} = {list(tags)} (want 1)")
            found[name] = hits[0] if len(hits) == 1 else None
        for operand in snap_op["operands"]:
            operand_num = operand["operand_number"]
            pairs.append(Pair(
                op_index=op_idx,
                operand_number=operand_num,
                tag=operand["tag"],
                targets={name: (hit, operand_num) if hit else None for name, hit in found.items()},
            ))
    return pairs, problems


def pair_problems(pair: Pair, snapshot: dict) -> list[str]:
    """Consistency of one joined pair in every module: tag, role, shape, indexing map,
    and the op's location all agree with the snapshot."""
    snap_op = snapshot["ops"][pair.op_index]
    snap_operand = next(
        operand for operand in snap_op["operands"] if operand["operand_number"] == pair.operand_number
    )
    out = []
    for name, target in pair.targets.items():
        if target is None:
            continue
        ir_op, operand_idx = target
        if operand_idx >= len(ir_op.operands):
            out.append(f"{name}: operand {operand_idx} does not exist on {ir_op.loc}")
            continue
        ir_operand = ir_op.operands[operand_idx]
        where = f"{name} {snap_op['loc']} operand {pair.operand_number} -> {operand_idx}"
        if ir_op.tags[operand_idx] != snap_operand["tag"]:
            out.append(f"{where}: tag {ir_op.tags[operand_idx]!r} != snapshot {snap_operand['tag']!r}")
        if ir_operand.role != snap_operand["role"]:
            out.append(f"{where}: role {ir_operand.role} != snapshot {snap_operand['role']}")
        if ir_operand.shape is None or list(ir_operand.shape) != snap_operand["shape"]:
            out.append(f"{where}: shape {ir_operand.shape} != snapshot {snap_operand['shape']}")
        if ir_operand.indexing_map != snap_operand["indexing_map"]:
            out.append(f"{where}: map {ir_operand.indexing_map} != snapshot {snap_operand['indexing_map']}")
        if ir_op.loc != snap_op["loc"]:
            out.append(f"{where}: loc {ir_op.loc} != snapshot {snap_op['loc']}")
    return out


def ops_at(module: ir.Op, loc: str, name: str) -> list[tuple[ir.Op, ir.Op]]:
    """(function, op) for every op with this location and op name. The name matters:
    bufferization gives the allocations and copies it inserts the location of the op
    it inserted them for."""
    matches = []
    for func in ir.functions(module):
        for op in func.walk():
            if op is not func and op.loc == loc and op.name == name:
                matches.append((func, op))
    return matches


def structural_mapping(snapshot_op: dict, module: ir.Op) -> dict[int, int] | str:
    """Mechanism (b): find the op by location and name, match operands on (role, shape,
    map). Returns {snapshot operand -> IR operand index}, or a reason it is undecidable."""
    hits = ops_at(module, snapshot_op["loc"], snapshot_op["op_name"])
    if len(hits) != 1:
        return f"{len(hits)} {snapshot_op['op_name']} ops at {snapshot_op['loc']}"
    func, op = hits[0]
    try:
        ir_op = read_op(func, op, [""] * len(op.operands))
    except (JoinError, ir.IRError) as exc:
        return str(exc)
    shapes = [tuple(operand["shape"]) for operand in snapshot_op["operands"]]
    if len(set(shapes)) != len(shapes):
        return "operand shapes are not pairwise distinct"
    mapping = {}
    for operand in snapshot_op["operands"]:
        cands = [
            ir_operand.index for ir_operand in ir_op.operands
            if (ir_operand.role == operand["role"]
                and ir_operand.shape == tuple(operand["shape"])
                and ir_operand.indexing_map == operand["indexing_map"])
        ]
        if len(cands) != 1:
            return f"operand {operand['operand_number']}: {len(cands)} structural candidates"
        mapping[operand["operand_number"]] = cands[0]
    return mapping


# Buffer roots

@dataclass(frozen=True)
class Root:
    kind: str            # "argument", "new-buffer" or "unknown"
    detail: str          # argument number, or what made the buffer, or why unknown
    chain: tuple         # the steps followed, for evidence

    def key(self) -> tuple:
        """What two runs must agree on: the argument number for in-place data; only the
        kind for a new buffer (the two runs name the allocation differently)."""
        return (self.kind, self.detail) if self.kind == "argument" else (self.kind,)

    def to_json(self) -> dict:
        return {"kind": self.kind, "detail": self.detail, "chain": list(self.chain)}


def _inplace(op: ir.Op, operand_idx: int) -> str | None:
    raw = op.attr(INPLACE_ATTR)
    if raw is None:
        return None
    vals = ir.string_array(raw)
    return vals[operand_idx] if operand_idx < len(vals) else None


def _entry_arg(func: ir.Op, def_node) -> bool:
    return (
        isinstance(def_node, ir.BlockArg)
        and def_node.block.parent is func
        and func.regions[0][0] is def_node.block
    )


def analysis_only_root(func: ir.Op, op: ir.Op, operand_idx: int) -> Root:
    """Follow the decisions the analysis-only run annotated, from operand operand_idx of op."""
    table = ir.values(func)
    chain = []
    decision = _inplace(op, operand_idx)
    chain.append(f"{op.name}#{operand_idx}={decision}")
    if decision != "true":
        return Root("new-buffer" if decision == "false" else "unknown",
                    f"{op.name} operand {operand_idx} is {decision}", tuple(chain))
    value = op.operands[operand_idx]
    for _ in range(64):
        def_node = table.get(value)
        if def_node is None:
            return Root("unknown", f"{value} is not defined in {func.name}", tuple(chain))
        if _entry_arg(func, def_node):
            return Root("argument", str(def_node.index), tuple(chain + [f"argument {def_node.index}"]))
        if isinstance(def_node, ir.BlockArg):
            owner = def_node.block.parent
            if owner.name == "scf.for" and def_node.index >= 1:
                init_idx = FOR_INIT_BASE + def_node.index - 1
                decision = _inplace(owner, init_idx)
                chain.append(f"scf.for#{init_idx}={decision}")
                if decision != "true":
                    return Root("new-buffer" if decision == "false" else "unknown",
                                f"scf.for init {init_idx} is {decision}", tuple(chain))
                value = owner.operands[init_idx]
                continue
            if owner.name == "scf.forall":
                # scf.forall block args are (iv_0..iv_{k-1}, shared_out_0..shared_out_{m-1});
                # shared_outs sit at the tail of owner.operands matching the trailing block args.
                n_res = len(owner.results)
                n_ivs = len(def_node.block.args) - n_res
                if def_node.index >= n_ivs and n_res > 0:
                    out_pos = def_node.index - n_ivs
                    init_idx = len(owner.operands) - n_res + out_pos
                    decision = _inplace(owner, init_idx)
                    chain.append(f"scf.forall#{init_idx}={decision}")
                    if decision != "true":
                        return Root("new-buffer" if decision == "false" else "unknown",
                                    f"scf.forall shared_out {init_idx} is {decision}", tuple(chain))
                    value = owner.operands[init_idx]
                    continue
            return Root("unknown", f"block argument of {owner.name}", tuple(chain))
        if def_node.name in TENSOR_VIEWS:
            decision = _inplace(def_node, 0)
            chain.append(f"{def_node.name}#0={decision}")
            if decision != "true":
                return Root("new-buffer" if decision == "false" else "unknown",
                            f"{def_node.name} source is {decision}", tuple(chain))
            value = def_node.operands[0]
            continue
        if def_node.name in TENSOR_ALLOCS:
            return Root("new-buffer", def_node.name, tuple(chain + [def_node.name]))
        return Root("unknown", f"defined by {def_node.name}", tuple(chain + [def_node.name]))
    return Root("unknown", "def-chain longer than 64 steps", tuple(chain))


def full_root(func: ir.Op, op: ir.Op, operand_idx: int) -> Root:
    """Follow operand operand_idx of op in the fully bufferized IR to the buffer it uses."""
    table = ir.values(func)
    chain = [f"{op.name}#{operand_idx}"]
    value = op.operands[operand_idx]
    for _ in range(64):
        def_node = table.get(value)
        if def_node is None:
            return Root("unknown", f"{value} is not defined in {func.name}", tuple(chain))
        if _entry_arg(func, def_node):
            return Root("argument", str(def_node.index), tuple(chain + [f"argument {def_node.index}"]))
        if isinstance(def_node, ir.BlockArg):
            owner = def_node.block.parent
            if owner.name == "scf.for" and def_node.index >= 1:
                init_idx = FOR_INIT_BASE + def_node.index - 1
                chain.append(f"scf.for init {init_idx}")
                value = owner.operands[init_idx]
                continue
            if owner.name == "scf.forall":
                n_res = len(owner.results)
                n_ivs = len(def_node.block.args) - n_res
                if def_node.index >= n_ivs and n_res > 0:
                    out_pos = def_node.index - n_ivs
                    init_idx = len(owner.operands) - n_res + out_pos
                    chain.append(f"scf.forall shared_out {init_idx}")
                    value = owner.operands[init_idx]
                    continue
            return Root("unknown", f"block argument of {owner.name}", tuple(chain))
        if def_node.name in MEMREF_VIEWS:
            chain.append(def_node.name)
            value = def_node.operands[0]
            continue
        if def_node.name in MEMREF_ALLOCS:
            return Root("new-buffer", def_node.name, tuple(chain + [def_node.name]))
        return Root("unknown", f"defined by {def_node.name}", tuple(chain + [def_node.name]))
    return Root("unknown", "def-chain longer than 64 steps", tuple(chain))


def sliced_operands(module: ir.Op) -> list[tuple[str, int]]:
    """(op loc, operand index) for every tagged op operand whose value comes from a
    tensor.extract_slice, directly or through tensor casts, reshapes, and loop iter_args."""
    out = []
    for ir_op in tagged(module):
        table = ir.values(ir_op.func)
        for operand_idx, value in enumerate(ir_op.op.operands):
            for _ in range(64):
                def_node = table.get(value)
                if isinstance(def_node, ir.BlockArg):
                    owner = def_node.block.parent
                    if owner.name == "scf.for" and def_node.index >= 1:
                        value = owner.operands[FOR_INIT_BASE + def_node.index - 1]
                        continue
                    if owner.name == "scf.forall":
                        n_res = len(owner.results)
                        n_ivs = len(def_node.block.args) - n_res
                        if def_node.index >= n_ivs and n_res > 0:
                            value = owner.operands[len(owner.operands) - n_res + (def_node.index - n_ivs)]
                            continue
                    break
                if not isinstance(def_node, ir.Op):
                    break
                if def_node.name == "tensor.extract_slice":
                    out.append((ir_op.loc, operand_idx))
                    break
                if def_node.name in TENSOR_VIEWS:
                    value = def_node.operands[0]
                    continue
                break
    return out
