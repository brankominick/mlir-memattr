"""Parser for MLIR printed in generic form (using PRINT_FLAGS).

Parses op names, operands, results, types, properties/attributes text, locations,
regions, and block arguments. Raises IRError on unrecognized syntax.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

# Every IR file the harness reads is printed with these flags: generic form, locations
# kept, attribute/type/location aliases inlined.
PRINT_FLAGS = ("--mlir-print-op-generic", "--mlir-print-debuginfo", "--mlir-print-local-scope")


class IRError(ValueError):
    pass


@dataclass(eq=False)
class BlockArg:
    name: str
    type: str
    loc: str | None
    block: "Block"
    index: int


@dataclass(eq=False)
class Block:
    label: str | None
    args: list[BlockArg]
    ops: list["Op"]
    parent: "Op | None"


@dataclass(eq=False)
class Op:
    name: str
    results: list[str]
    operands: list[str]
    properties: str | None
    attributes: str | None
    operand_types: list[str]
    result_types: list[str]
    loc: str | None
    regions: list[list[Block]] = field(default_factory=list)
    parent: Block | None = None

    def walk(self):
        yield self
        for region in self.regions:
            for block in region:
                for op in block.ops:
                    yield from op.walk()

    def attr(self, key: str) -> str | None:
        return parse_dict(self.attributes).get(key) if self.attributes else None

    def prop(self, key: str) -> str | None:
        return parse_dict(self.properties[1:-1]).get(key) if self.properties else None


# Scanning

_OPEN = {"(": ")", "[": "]", "{": "}", "<": ">"}
_CLOSE = {closing: opening for opening, closing in _OPEN.items()}


def _string_end(text: str, start_pos: int) -> int:
    """Index just past the string literal that starts at text[start_pos] == '"'."""
    pos = start_pos + 1
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if char == '"':
            return pos + 1
        pos += 1
    raise IRError(f"unterminated string at offset {start_pos}")


def _balanced_end(text: str, start_pos: int) -> int:
    """Index just past the bracket group that opens at text[start_pos]. Handles all four
    bracket kinds and string literals; '->' and '>=' are not closers."""
    if text[start_pos] not in _OPEN:
        raise IRError(f"expected an opening bracket at offset {start_pos}, got {text[start_pos]!r}")
    stack = [_OPEN[text[start_pos]]]
    pos = start_pos + 1
    while pos < len(text):
        char = text[pos]
        if char == '"':
            pos = _string_end(text, pos)
            continue
        if char == ">" and (text[pos - 1] == "-" or text[pos + 1:pos + 2] == "="):
            pos += 1
            continue
        if char in _OPEN:
            stack.append(_OPEN[char])
        elif char in _CLOSE:
            if char != stack[-1]:
                raise IRError(f"mismatched {char!r} at offset {pos}; expected {stack[-1]!r}")
            stack.pop()
            if not stack:
                return pos + 1
        pos += 1
    raise IRError(f"unbalanced group starting at offset {start_pos}")


def split_top(text: str, sep: str = ",") -> list[str]:
    """Split on `sep` outside brackets and strings; strip each part; drop empties."""
    parts = []
    depth = 0
    start = 0
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char == '"':
            pos = _string_end(text, pos)
            continue
        if char == ">" and ((pos > 0 and text[pos - 1] == "-") or text[pos + 1:pos + 2] == "="):
            pos += 1
            continue
        if char in _OPEN:
            depth += 1
        elif char in _CLOSE:
            depth -= 1
        elif char == sep and depth == 0:
            parts.append(text[start:pos])
            start = pos + 1
        pos += 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def decode_string(literal: str) -> str:
    """Decode an MLIR string literal (quotes included)."""
    if len(literal) < 2 or literal[0] != '"' or literal[-1] != '"':
        raise IRError(f"not a string literal: {literal!r}")
    body = literal[1:-1]
    out = []
    pos = 0
    while pos < len(body):
        char = body[pos]
        if char == "\\":
            nxt = body[pos + 1:pos + 2]
            if nxt in ('"', "\\"):
                out.append(nxt)
                pos += 2
            elif nxt == "n":
                out.append("\n")
                pos += 2
            elif re.fullmatch(r"[0-9A-Fa-f]{2}", body[pos + 1:pos + 3]):
                out.append(chr(int(body[pos + 1:pos + 3], 16)))
                pos += 3
            else:
                raise IRError(f"unknown escape in {literal!r}")
        else:
            out.append(char)
            pos += 1
    return "".join(out)


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def at(self, prefix: str) -> bool:
        return self.text.startswith(prefix, self.pos)

    def expect(self, token: str) -> None:
        if not self.at(token):
            where = self.text[self.pos:self.pos + 40]
            raise IRError(f"expected {token!r} at offset {self.pos}: {where!r}")
        self.pos += len(token)

    def group(self) -> str:
        end = _balanced_end(self.text, self.pos)
        group_text = self.text[self.pos:end]
        self.pos = end
        return group_text

    def type(self) -> str:
        match = re.compile(r"!?[A-Za-z_][A-Za-z0-9_.$]*").match(self.text, self.pos)
        if not match:
            raise IRError(f"expected a type at offset {self.pos}: {self.text[self.pos:self.pos + 40]!r}")
        self.pos = match.end()
        if self.at("<"):
            return match.group() + self.group()
        return match.group()

    def results(self) -> list[str]:
        names = []
        match = re.compile(r"(%[A-Za-z0-9_.$#-]+)(?::(\d+))?").match(self.text, self.pos)
        while match:
            name, count = match.group(1), match.group(2)
            names += [f"{name}#{res_idx}" for res_idx in range(int(count))] if count else [name]
            self.pos = match.end()
            self.ws()
            if not self.at(","):
                break
            self.pos += 1
            self.ws()
            match = re.compile(r"(%[A-Za-z0-9_.$#-]+)(?::(\d+))?").match(self.text, self.pos)
        self.ws()
        self.expect("=")
        return names

    def op(self, parent: Block | None) -> Op:
        self.ws()
        results = self.results() if self.at("%") else []
        self.ws()
        if not self.at('"'):
            raise IRError(f"expected a quoted op name at offset {self.pos}: {self.text[self.pos:self.pos + 40]!r}")
        end = _string_end(self.text, self.pos)
        name = decode_string(self.text[self.pos:end])
        self.pos = end
        operands = split_top(self.group()[1:-1])
        self.ws()
        if self.at("["):
            raise IRError(f"{name}: successor lists are not supported")
        properties = self.group() if self.at("<") else None
        self.ws()
        op = Op(name=name, results=results, operands=operands, properties=properties,
                attributes=None, operand_types=[], result_types=[], loc=None, parent=parent)
        if self.at("("):
            self.regions(op)
            self.ws()
        if self.at("{"):
            op.attributes = self.group()
            self.ws()
        self.expect(":")
        self.ws()
        if not self.at("("):
            raise IRError(f"{name}: expected a function type at offset {self.pos}")
        op.operand_types = split_top(self.group()[1:-1])
        self.ws()
        self.expect("->")
        self.ws()
        op.result_types = split_top(self.group()[1:-1]) if self.at("(") else [self.type()]
        self.ws()
        if self.at("loc("):
            self.pos += 3
            op.loc = "loc" + self.group()
        if len(op.operand_types) != len(op.operands):
            raise IRError(f"{name}: {len(op.operands)} operands but {len(op.operand_types)} operand types")
        if len(op.result_types) != len(op.results):
            raise IRError(f"{name}: {len(op.results)} results but {len(op.result_types)} result types")
        return op

    def regions(self, op: Op) -> None:
        self.expect("(")
        while True:
            self.ws()
            op.regions.append(self.region(op))
            self.ws()
            if self.at(","):
                self.pos += 1
                continue
            self.expect(")")
            return

    def region(self, owner: Op) -> list[Block]:
        self.expect("{")
        blocks: list[Block] = []
        self.ws()
        while not self.at("}"):
            block = Block(label=None, args=[], ops=[], parent=owner)
            if self.at("^"):
                match = re.compile(r"\^[A-Za-z0-9_]+").match(self.text, self.pos)
                block.label = match.group()
                self.pos = match.end()
                if self.at("("):
                    for arg_idx, arg in enumerate(split_top(self.group()[1:-1])):
                        block.args.append(_block_arg(arg, block, arg_idx))
                self.expect(":")
            elif blocks:
                raise IRError(f"block without a label at offset {self.pos}")
            blocks.append(block)
            self.ws()
            while not self.at("}") and not self.at("^"):
                block.ops.append(self.op(block))
                self.ws()
        self.expect("}")
        return blocks


def _block_arg(text: str, block: Block, index: int) -> BlockArg:
    match = re.fullmatch(r"(%[A-Za-z0-9_.$-]+)\s*:\s*(.*)", text, re.S)
    if not match:
        raise IRError(f"cannot read block argument {text!r}")
    name, rest = match.group(1), match.group(2).strip()
    loc = None
    loc_pos = rest.rfind(" loc(")
    if loc_pos >= 0 and rest.endswith(")") and _balanced_end(rest, loc_pos + 4) == len(rest):
        loc = rest[loc_pos + 1:]
        rest = rest[:loc_pos].strip()
    return BlockArg(name=name, type=rest, loc=loc, block=block, index=index)


def parse(text: str) -> Op:
    """Parse a whole printed module; return its top-level op."""
    parser = _Parser(text)
    top = parser.op(None)
    parser.ws()
    if parser.pos != len(parser.text):
        raise IRError(f"trailing text at offset {parser.pos}: {parser.text[parser.pos:parser.pos + 40]!r}")
    return top


# Attribute and type decoding

def parse_dict(text: str) -> dict[str, str]:
    """{k = v, unit} -> {k: raw v text}; a unit attribute maps to ''."""
    text = text.strip()
    if not (text.startswith("{") and text.endswith("}")):
        raise IRError(f"not a dictionary: {text[:40]!r}")
    out = {}
    for item in split_top(text[1:-1]):
        key, eq_sep, value = item.partition("=")
        key = key.strip()
        if key.startswith('"'):
            key = decode_string(key)
        if key in out:
            raise IRError(f"duplicate key {key!r}")
        out[key] = value.strip() if eq_sep else ""
    return out


def string_array(text: str) -> list[str]:
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise IRError(f"not an array: {text!r}")
    return [decode_string(item) for item in split_top(text[1:-1])]


def affine_maps(text: str) -> list[str]:
    """[affine_map<(d0, d1) -> (d1, d0)>, ...] -> ['(d0, d1) -> (d1, d0)', ...]"""
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise IRError(f"not an array: {text!r}")
    maps = []
    for item in split_top(text[1:-1]):
        if not (item.startswith("affine_map<") and item.endswith(">")):
            raise IRError(f"not an affine map: {item!r}")
        maps.append(item[len("affine_map<"):-1])
    return maps


def i32_array(text: str) -> list[int]:
    match = re.fullmatch(r"array<i32(?::\s*(.*))?>", text.strip())
    if not match:
        raise IRError(f"not an i32 array: {text!r}")
    return [int(item) for item in split_top(match.group(1) or "")]


@dataclass(frozen=True)
class AffineMap:
    num_dims: int
    results: tuple  # each an int dim position, or ('const', value)


def parse_affine_map(text: str) -> AffineMap | None:
    """Parse '(d0, d1, d2) -> (d2, d0)'. Results that are neither a dim nor a constant
    return None: realized-contiguity evaluation composes only projected-permutation-like maps."""
    match = re.fullmatch(r"\(([^()]*)\)\s*->\s*\((.*)\)", text.strip())
    if not match or "[" in text:
        raise IRError(f"cannot read affine map {text!r}")
    dims = split_top(match.group(1))
    for dim_idx, dim_name in enumerate(dims):
        if dim_name != f"d{dim_idx}":
            raise IRError(f"unexpected dim list in {text!r}")
    results = []
    for expr in split_top(match.group(2)):
        if re.fullmatch(r"d\d+", expr):
            results.append(int(expr[1:]))
        elif re.fullmatch(r"-?\d+", expr):
            results.append(("const", int(expr)))
        else:
            return None
    return AffineMap(num_dims=len(dims), results=tuple(results))


@dataclass(frozen=True)
class ShapedType:
    kind: str                    # "tensor" or "memref"
    shape: tuple                 # int, or None for a dynamic extent
    element: str
    layout: str | None           # None (identity), "strided", or the raw layout text
    strides: tuple | None        # per dim: int or None (dynamic); None if the layout is not strided/identity
    offset: int | None           # None when dynamic or unknown


def parse_shaped(text: str) -> ShapedType | None:
    """tensor<..> / memref<..> -> ShapedType; any other type -> None."""
    match = re.fullmatch(r"(tensor|memref)<(.*)>", text.strip(), re.S)
    if not match:
        return None
    kind, parts = match.group(1), split_top(match.group(2))
    if parts[0].startswith("*x"):
        raise IRError(f"unranked shaped type is not supported: {text!r}")
    dim_match = re.fullmatch(r"((?:(?:\d+|\?)x)*)(.+)", parts[0])
    if not dim_match:
        raise IRError(f"cannot read shape of {text!r}")
    shape = tuple(None if dim == "?" else int(dim) for dim in dim_match.group(1).split("x")[:-1])
    element = dim_match.group(2)
    layout_text = parts[1] if kind == "memref" and len(parts) > 1 else None
    if kind == "tensor" and len(parts) > 1:
        raise IRError(f"tensor with encoding is not supported: {text!r}")
    # Only integer memory spaces or known non-layout memory-space attributes imply an identity
    # layout; unknown #dialect.layout<...> attributes must not be silently treated as identity.
    _MEMSPACE_ATTR = r"(?:\d+|#(?:gpu\.address_space|spirv\.storage_class|nvvm\.memory_space|amdgpu\.address_space)<[^>]*>)"
    if layout_text is None or re.fullmatch(_MEMSPACE_ATTR, layout_text):
        strides = []
        for dim_idx in range(len(shape)):
            tail = shape[dim_idx + 1:]
            strides.append(None if any(dim is None for dim in tail) else _prod(tail))
        return ShapedType(kind, shape, element, None, tuple(strides), 0)
    stride_match = re.fullmatch(r"strided<\[([^\]]*)\](?:,\s*offset:\s*(\?|-?\d+))?>", layout_text)
    if not stride_match:
        return ShapedType(kind, shape, element, layout_text, None, None)
    strides = tuple(None if stride == "?" else int(stride) for stride in split_top(stride_match.group(1)))
    if len(strides) != len(shape):
        raise IRError(f"stride count does not match rank in {text!r}")
    off = stride_match.group(2)
    if off is None:
        offset = 0
    elif off == "?":
        offset = None
    else:
        offset = int(off)
    return ShapedType(kind, shape, element, "strided", strides, offset)


def _prod(items) -> int:
    product = 1
    for item in items:
        product *= item
    return product


# Lookups

def functions(module: Op) -> list[Op]:
    return [op for op in module.walk() if op.name == "func.func"]


def values(func: Op) -> dict[str, Op | BlockArg]:
    """Name -> defining op or block argument, within one function. Names restart in
    every function (it is isolated from above), so lookups are per function."""
    table: dict[str, Op | BlockArg] = {}
    for op in func.walk():
        if op is not func:
            for res_name in op.results:
                table[res_name] = op
        for region in op.regions:
            for block in region:
                for arg in block.args:
                    table[arg.name] = arg
    return table


def tagged_ops(module: Op, tag_attr: str) -> list[tuple[Op, Op, list[str]]]:
    """Every op carrying `tag_attr`, as (function, op, decoded tags)."""
    out = []
    for func in functions(module):
        for op in func.walk():
            raw = op.attr(tag_attr)
            if raw is not None:
                out.append((func, op, string_array(raw)))
    return out
