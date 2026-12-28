"""Bounded Boolean skill language -> reduced ordered decision graph -> Martin."""

import argparse
import ast
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NAME = r"[a-z][a-z0-9_]{0,39}"
WIDTH = 8
LIMIT = 256
HEADER = re.compile(rf"({NAME})\s*\(([^()]*)\)\s*=\s*(.+)")
BINARY = {
    ast.BitAnd: np.logical_and,
    ast.BitOr: np.logical_or,
    ast.BitXor: np.logical_xor,
}


@dataclass(frozen=True)
class Rule:
    arguments: tuple
    outputs: np.ndarray
    operations: int


def arguments(width):
    return ((np.arange(1 << width)[:, None] >> np.arange(width)) & 1).astype(bool)


def parse(source):
    """Evaluate each expression over its complete input space. No host code runs."""
    if not isinstance(source, str) or len(source) > 65536 or not source.isascii():
        raise ValueError("Expected at most 64 KiB of ASCII source")
    library = {}
    for i, raw in enumerate(source.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        match = HEADER.fullmatch(line)
        if len(library) >= LIMIT or len(line) > 2048 or not match:
            raise ValueError(f"Invalid or oversized definition on line {i}")
        name, params, expression = match.groups()
        params = tuple(x.strip() for x in params.split(","))
        if (
            name in library
            or len(params) > WIDTH
            or len(set(params)) != len(params)
            or not all(re.fullmatch(NAME, p) for p in params)
        ):
            raise ValueError(f"Duplicate name or invalid signature on line {i}")
        if not re.fullmatch(r"[a-z0-9_&^|~(), \t]+", expression):
            raise ValueError(f"Unexpected syntax on line {i}")
        try:
            tree = ast.parse(expression, mode="eval").body
        except (RecursionError, SyntaxError) as exc:
            raise ValueError(f"Invalid expression on line {i}") from exc
        if sum(1 for _ in ast.walk(tree)) > 512:
            raise ValueError("Expression too complex")
        n = 1 << len(params)
        variables = dict(zip(params, arguments(len(params)).T, strict=True))
        ops = 0

        def visit(node, depth=0, variables=variables, n=n, i=i):
            nonlocal ops
            if depth > 40:
                raise ValueError("Depth limit exceeded")
            if isinstance(node, ast.Name) and node.id in variables:
                return variables[node.id]
            if (
                isinstance(node, ast.Constant)
                and type(node.value) is int
                and node.value in (0, 1)
            ):
                return np.full(n, bool(node.value))
            ops += 1
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
                return ~visit(node.operand, depth + 1)
            if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
                return BINARY[type(node.op)](
                    visit(node.left, depth + 1), visit(node.right, depth + 1)
                )
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in library
            ):
                callee = library[node.func.id]
                if node.keywords or len(node.args) != len(callee.arguments):
                    raise ValueError(f"Call to {node.func.id} has the wrong arity")
                index = sum(
                    visit(a, depth + 1).astype(int) << j
                    for j, a in enumerate(node.args)
                )
                return callee.outputs[index]
            raise ValueError(f"Unsupported expression or unknown name on line {i}")

        outputs = visit(tree)
        library[name] = Rule(params, outputs, ops)
    if not library:
        raise ValueError("Empty program")
    return library


def run_graph(graph, name, keys):
    """Portable interpreter. Bit 0 is the first formal parameter."""
    width, root = graph["exports"][name]
    keys = np.asarray(keys)
    if (
        not np.issubdtype(keys.dtype, np.integer)
        or (keys < 0).any()
        or (keys >= 1 << width).any()
    ):
        raise ValueError(f"Expected integer keys in [0,{1 << width})")
    keys = keys.astype(np.int64, copy=False)
    current = np.full(keys.shape, root, dtype=np.int32)
    nodes = np.array([[0, 0, 0], [0, 1, 1], *graph["nodes"]], dtype=np.int32)
    for _ in range(width):
        if np.all(current < 2):
            break
        bit = nodes[current, 0]
        current = nodes[current, 1 + ((keys >> bit) & 1)]
    if (current > 1).any():
        raise ValueError("Incomplete graph")
    return current.astype(bool)


def compile_rules(library, names=None):
    """Merge isomorphic suffixes and remove any test with identical successors."""
    names = list(library) if names is None else list(names)
    if not names or len(set(names)) != len(names) or not set(names) <= set(library):
        raise ValueError("Invalid export list")
    nodes = []
    unique = {}
    graph = {"version": 1, "nodes": nodes, "exports": {}}
    audit = {}

    def reduce(values, index):
        if (values == values[0]).all():
            return int(values[0])
        low = reduce(values[::2], index + 1)
        high = reduce(values[1::2], index + 1)
        if low == high:
            return low
        key = (index, low, high)
        if key not in unique:
            unique[key] = 2 + len(nodes)
            nodes.append(list(key))
        return unique[key]

    for name in names:
        rule = library[name]
        root = reduce(rule.outputs, 0)
        width = len(rule.arguments)
        graph["exports"][name] = [width, root]
        seen = set()

        def mark(node, seen=seen):
            if node > 1 and node not in seen:
                seen.add(node)
                _, left, right = nodes[node - 2]
                mark(left)
                mark(right)

        mark(root)
        live = {nodes[item - 2][0] for item in seen}
        audit[name] = {
            "dead": [p for i, p in enumerate(rule.arguments) if i not in live],
            "source_operations": rule.operations,
            "nodes": len(seen),
            "inputs_checked": 1 << width,
        }
        np.testing.assert_array_equal(
            run_graph(graph, name, np.arange(1 << width)), rule.outputs
        )
    return graph, audit


def martin_source(graph):
    """Lower each choice to a vector select on exact binary inputs."""
    lines = [
        "// Generated Boolean library. x0 is the least significant bit.",
        "fn main() {",
    ]
    # The input column supplies the batch length even for a constant program.
    used = sorted({row[0] for row in graph["nodes"]} or {0})
    for i in used:
        lines.append(f'    let x{i}: Vector[n] = read("x{i}.f64")')
    lines += ["    let b0 = zeros(n)", "    let b1 = ones(n)"]
    for i, (bit, left, right) in enumerate(graph["nodes"], 2):
        lines.append(f"    let b{i} = b{left} + x{bit} .* (b{right} - b{left})")
    for name, (_, root) in graph["exports"].items():
        lines.append(f'    print("{name}", b{root})')
    return "\n".join([*lines, "}", ""])


def locate_martin():
    return Path(
        os.getenv("MARTIN_BIN") or shutil.which("martin") or Path("martin")
    ).resolve()


def run_native(binary, raw):
    raw = np.asarray(raw)
    if raw.ndim != 2 or len(raw) == 0 or not np.isin(raw, [0, 1]).all():
        raise ValueError("Expected a nonempty matrix of bits")
    with tempfile.TemporaryDirectory() as tmp:
        for i, col in enumerate(raw.T):
            (Path(tmp) / f"x{i}.f64").write_bytes(
                struct.pack("<QQ", len(col), 1) + col.astype("<f8").tobytes()
            )
        result = subprocess.run(
            [str(binary.resolve())],
            cwd=tmp,
            text=True,
            capture_output=True,
            check=True,
            timeout=60,
        )
        return {
            name: np.asarray(json.loads(row))
            for name, row in (line.split(" ", 1) for line in result.stdout.splitlines())
        }


def build(source, base, names=None, martin=None):
    if not martin and base.with_suffix(".bin").exists():
        raise ValueError(
            "This base has a native executable. Rebuild with --native or use another base."
        )
    library = parse(source)
    graph, audit = compile_rules(library, names)
    base.parent.mkdir(exist_ok=True, parents=True)
    text = martin_source(graph)
    if martin:
        with tempfile.TemporaryDirectory(dir=base.parent) as tmp:
            tmp = Path(tmp).resolve()
            file = tmp / "library.martin"
            file.write_text(text)
            exe = tmp / "library"
            build_result = subprocess.run(
                [str(martin), "build", str(file), "-o", str(exe)],
                check=False,
                capture_output=True,
                text=True,
                timeout=180,
                env={**os.environ, "MARTIN_CACHE": str(tmp)},
            )
            if build_result.returncode:
                raise RuntimeError(build_result.stderr[-2000:])
            raw = arguments(max(spec[0] for spec in graph["exports"].values()))
            native = run_native(exe, raw)
            if native.keys() != graph["exports"].keys():
                raise ValueError("Native output names changed")
            for name, (width, _) in graph["exports"].items():
                np.testing.assert_array_equal(
                    native[name],
                    np.tile(library[name].outputs, len(raw) // (1 << width)),
                )
            exe.replace(base.with_suffix(".bin"))
    base.with_suffix(".rules").write_text(source.rstrip() + "\n")
    base.with_suffix(".graph.json").write_text(
        json.dumps(graph, separators=(",", ":")) + "\n"
    )
    base.with_suffix(".martin").write_text(text)
    summary = {
        "native_verified": bool(martin),
        "nodes": len(graph["nodes"]),
        "rules": audit,
        "shared_nodes_saved": sum(a["nodes"] for a in audit.values())
        - len(graph["nodes"]),
    }
    base.with_suffix(".audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    return graph, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path, help="Base name of the generated artifacts")
    p.add_argument("--native", action="store_true", help="Build and verify with Martin")
    p.add_argument("--export", nargs="+")
    p.add_argument(
        "--bits",
        nargs="+",
        help="Evaluate input words, first formal argument on the left",
    )
    args = p.parse_args()
    graph, summary = build(
        args.source.read_text(),
        args.out,
        args.export,
        locate_martin() if args.native else None,
    )
    if args.bits:
        width = max(spec[0] for spec in graph["exports"].values())
        if any(len(s) != width or set(s) - {"0", "1"} for s in args.bits):
            p.error(f"Each word must have {width} bits")
        raw = np.array([[int(x) for x in word] for word in args.bits])
        if args.native:
            outputs = run_native(args.out.with_suffix(".bin"), raw)
        else:
            outputs = {
                name: run_graph(graph, name, raw[:, :n] @ (1 << np.arange(n)))
                for name, (n, _) in graph["exports"].items()
            }
        for i, word in enumerate(args.bits):
            print(
                word, *(f"{name}={int(values[i])}" for name, values in outputs.items())
            )
    else:
        print(json.dumps(summary, indent=2))
