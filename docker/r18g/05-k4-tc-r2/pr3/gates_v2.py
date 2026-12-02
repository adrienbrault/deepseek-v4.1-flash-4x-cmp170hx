"""Read the TC-v2 (intermediate, bits_x2) sets out of the hook and `moe_v2.cu` (PR 3 + 3b).

PR 2's `gates.agreement` checks that the hook, `layers.py` and both prefill libraries
admit one bits set. This module adds the TC-v2 widths: the pairs for which the hook
sets `layer_v2`, the `moe_out_v2` dispatch arms and their error string, the pairs the
`LaneShape` static_asserts admit, and the widths `moe_workspace_size_v2` accepts. A
mismatch is the failure the warmup would otherwise hide: `try_build` swallows the
exception and the layer loses TC prefill and 7b as well. Pure text/AST parsing: no torch.
"""
import ast
import re

import gates  # PR 2 (round directory)

WIDTHS = (384, 512, 640)
SERVED_V2 = ((640, 6), (512, 6), (640, 4), (512, 4))


def _try_build(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == "try_build":
            return node
    raise ValueError("no function try_build")


def _layer_v2_assignments(fn):
    return [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "layer_v2"]


def _evaluate(node, env):
    """A tiny evaluator for the layer_v2 expression; refuses anything else."""
    if isinstance(node, ast.BoolOp):
        values = [_evaluate(v, env) for v in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _evaluate(node.operand, env)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = _evaluate(node.left, env), _evaluate(node.comparators[0], env)
        ops = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
               ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
        for op, fn in ops.items():
            if isinstance(node.ops[0], op):
                return fn(left, right)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_evaluate(e, env) for e in node.elts)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_trellis_bits"
            and len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id == "inners"
            and not node.keywords):
        return env["bits"]
    raise ValueError(f"unexpected layer_v2 term {ast.dump(node)}")


def hook_v2_pairs(source):
    """(I, bits) for which try_build keeps TC-v2 with VLLM_EXL3_TC_MOE_V2 on.

    One assignment `layer_v2 = <expr>`; no PR 2 style `if bits == B: layer_v2 = False`.
    The expression is evaluated for every width and every bits value `reject` admits,
    and must be false whenever the global v2 switch is off.
    """
    fn = _try_build(source)
    assignments = _layer_v2_assignments(fn)
    if len(assignments) != 1:
        raise ValueError(f"expected one layer_v2 assignment in try_build, found {len(assignments)}")
    if gates.hook_v2_excluded_bits(source):
        raise ValueError(f"try_build still forces layer_v2 off for bits {sorted(gates.hook_v2_excluded_bits(source))}")
    expr = assignments[0].value
    pairs = set()
    for inter in WIDTHS:
        for bits in sorted(gates.hook_bits(source)):
            if _evaluate(expr, dict(v2=False, inter=inter, bits=bits)):
                raise ValueError(f"layer_v2 is true with the v2 switch off at ({inter}, {bits})")
            if _evaluate(expr, dict(v2=True, inter=inter, bits=bits)):
                pairs.add((inter, bits))
    return pairs


def _moe_out_v2(source):
    body = source.split("void moe_out_v2(", 1)
    if len(body) != 2:
        raise ValueError("moe_out_v2 not found")
    return body[1]


def v2_dispatch(source):
    """([(condition pair, launched pair)], final else kind, pairs named by its message)."""
    body = _moe_out_v2(source)
    start = body.index("  if (intermediate_size == ")
    ladder = body[start:body.index("\n}\n", start)]
    arm = re.compile(r"  (?:if|\} else if) \(intermediate_size == (\d+) && bits_x2 == (\d+)\) \{\n"
                     r"    moe_out_v2_shaped<(\d+), (\d+)>\(x, topk_ids, topk_weights, packed_ptrs, "
                     r"packed_meta, expert_map,\n\s+limit, out, workspace\);\n")
    arms, pos = [], 0
    while True:
        m = arm.match(ladder, pos)
        if not m:
            break
        a, b, c, d = map(int, m.groups())
        arms.append(((a, b), (c, d)))
        pos = m.end()
    rest = ladder[pos:]
    final = re.fullmatch(r"  \} else \{\n    TORCH_CHECK\(false,\n\s+\"EXL3 TC MoE v2 supports \(intermediate, "
                         r"bits_x2\) in \"\n\s+\"\{([^}]*)\} only\"\);\n  \}", rest)
    if not final:
        raise ValueError(f"unexpected TC-v2 dispatch tail {rest!r}")
    named = [tuple(map(int, p)) for p in re.findall(r"\((\d+),(\d+)\)", final[1])]
    if len(named) != len(set(named)):
        raise ValueError("duplicate pair in the TC-v2 dispatch message")
    return arms, "torch_check", named


def _c_bool(expr, **values):
    """Evaluate a C++ boolean expression of kInter / kBits literals (static_assert text)."""
    tokens = re.findall(r"kInter|kBits|==|\|\||&&|\(|\)|\d+|\S", expr)
    if any(t not in ("kInter", "kBits", "==", "||", "&&", "(", ")") and not t.isdigit() for t in tokens):
        raise ValueError(f"unexpected static_assert expression {expr!r}")
    python = " ".join({"||": "or", "&&": "and", "kInter": str(values["kInter"]),
                       "kBits": str(values["kBits"])}.get(t, t) for t in tokens)
    return bool(eval(python, {"__builtins__": {}}, {}))  # noqa: S307 (tokens whitelisted above)


def lane_shape_pairs(source, bits=(4, 6, 8)):
    """(I, bits) the LaneShape bits and intermediate static_asserts admit."""
    bits_admitted = gates.tc_v2_bits(source)
    m = re.search(r"static_assert\(([^;]*?),\s*\"intermediate instance\"\);", source)
    if not m:
        raise ValueError("TC-v2 intermediate assert not found")
    expr = " ".join(m[1].split())
    return {(i, b) for i in WIDTHS for b in bits
            if b in bits_admitted and _c_bool(expr, kInter=i, kBits=b)}


def workspace_widths(source):
    """Widths moe_workspace_size_v2 accepts: `hpad == 5120 && (ipad == ... || ...)`."""
    body = source.split("int64_t moe_workspace_size_v2(", 1)
    if len(body) != 2:
        raise ValueError("moe_workspace_size_v2 not found")
    m = re.search(r"TORCH_CHECK\(hpad == 5120 && \(([^()]*)\),", body[1])
    if not m:
        raise ValueError("TC-v2 workspace width check not found")
    widths = set()
    for term in (t.strip() for t in m[1].split("||")):
        t = re.fullmatch(r"ipad == (\d+)", term)
        if not t:
            raise ValueError(f"unexpected workspace check term {term!r}")
        widths.add(int(t[1]))
    return widths


def agreement_v2(hook, tc_v2):
    """Raise unless the hook and moe_v2.cu admit one TC-v2 set; return a summary."""
    hook_pairs = hook_v2_pairs(hook)
    arms, final, named = v2_dispatch(tc_v2)
    kernel = lane_shape_pairs(tc_v2)
    widths = workspace_widths(tc_v2)
    dispatched = [cond for cond, _ in arms]
    problems = []
    if any(cond != launched for cond, launched in arms):
        problems.append("a TC-v2 arm launches a pair other than its condition")
    if len(set(dispatched)) != len(dispatched):
        problems.append("duplicate TC-v2 arm")
    if tuple(dispatched[:len(SERVED_V2)]) != SERVED_V2:
        problems.append(f"the served TC-v2 arms are not first and in order: {dispatched}")
    if set(named) != set(dispatched):
        problems.append(f"TC-v2 dispatch message names {sorted(named)}, arms {sorted(dispatched)}")
    if final != "torch_check":
        problems.append("TC-v2 dispatch has no TORCH_CHECK final else")
    if hook_pairs != set(dispatched):
        problems.append(f"hook keeps TC-v2 for {sorted(hook_pairs)}, moe_v2.cu dispatches {sorted(dispatched)}")
    if kernel != set(dispatched):
        problems.append(f"LaneShape admits {sorted(kernel)}, dispatch {sorted(dispatched)}")
    if widths != {i for i, _ in dispatched}:
        problems.append(f"moe_workspace_size_v2 accepts {sorted(widths)}")
    if {p for p in hook_pairs if p[1] in (4, 6)} != set(SERVED_V2):
        problems.append(f"K2/K3 TC-v2 pairs changed: {sorted(p for p in hook_pairs if p[1] in (4, 6))}")
    if problems:
        raise ValueError("TC-v2 sets disagree: " + "; ".join(problems))
    return dict(v2_pairs=sorted(hook_pairs), v2_arms=[list(c) for c in dispatched],
                v2_workspace_widths=sorted(widths))
