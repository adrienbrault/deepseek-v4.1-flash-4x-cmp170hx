"""Read the admitted (intermediate, bits_x2) sets out of the five served sources.

The boot identity gate (`/opt/qv/borrowed_workspace.py`) verifies one key per
`(intermediate, bits_x2)` of every layer that has `_exl3_tc`, by running 7b against
the incumbent TC prefill on the profile input. A K4 key is therefore verified like a
K2/K3 key, but only if the hook, `layers.py`, the TC prefill library and the 7b
library all admit it. A partial set (the hook admits 8, 7b does not) kills the boot.
`agreement()` refuses that before an image is tagged. Pure text/AST parsing: no torch.
"""
import ast
import re

WIDTHS = {384, 512, 640}


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise ValueError(f"no function {name}")


def _constant_tuple(node):
    if not isinstance(node, ast.Tuple) or not all(isinstance(e, ast.Constant) for e in node.elts):
        raise ValueError("expected a literal tuple")
    return {e.value for e in node.elts}


def hook_bits(source):
    """bits_x2 values `reject` admits: `if bits not in (...)`."""
    found = []
    for node in ast.walk(_function(ast.parse(source), "reject")):
        if (isinstance(node, ast.Compare) and isinstance(node.left, ast.Name)
                and node.left.id == "bits" and len(node.ops) == 1
                and isinstance(node.ops[0], ast.NotIn)):
            found.append(_constant_tuple(node.comparators[0]))
    if len(found) != 1:
        raise ValueError(f"expected one bits whitelist in reject, found {len(found)}")
    return found[0]


def hook_v2_excluded_bits(source):
    """bits_x2 values for which try_build forces `layer_v2 = False` (`if bits == B:`)."""
    excluded = set()
    for node in ast.walk(_function(ast.parse(source), "try_build")):
        if not (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name) and node.test.left.id == "bits"
                and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
                and isinstance(node.test.comparators[0], ast.Constant)):
            continue
        for stmt in node.body:
            if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == "layer_v2"
                    and isinstance(stmt.value, ast.Constant) and stmt.value.value is False):
                excluded.add(node.test.comparators[0].value)
    return excluded


def layers_bits(source):
    """bits_x2 values MoeSchedule admits: `tc['bits_x2'] in (...)`."""
    found = []
    for node in ast.walk(_function(ast.parse(source), "__call__")):
        if (isinstance(node, ast.Compare) and isinstance(node.left, ast.Subscript)
                and isinstance(node.left.value, ast.Name) and node.left.value.id == "tc"
                and isinstance(node.left.slice, ast.Constant) and node.left.slice.value == "bits_x2"
                and len(node.ops) == 1 and isinstance(node.ops[0], ast.In)):
            found.append(_constant_tuple(node.comparators[0]))
    if len(found) != 1:
        raise ValueError(f"expected one bits_x2 whitelist in MoeSchedule, found {len(found)}")
    return found[0]


def _moe_out_prefill(source):
    body = source.split("void moe_out_prefill(", 1)
    if len(body) != 2:
        raise ValueError("moe_out_prefill not found")
    return body[1]


def tc_prefill_check(source):
    """(bits admitted by the host check, pairs named by its message string)."""
    body = _moe_out_prefill(source)
    m = re.search(r"served_shape\(hidden, intermediate_size\) &&\s*\(([^()]*)\),\s*"
                  r"\"EXL3 TC MoE prefill supports hidden 5120 and \(intermediate, bits_x2\) in \"\s*"
                  r"\"\{([^}]*)\} only\"\);", body)
    if not m:
        raise ValueError("TC prefill host check not found")
    terms = [t.strip() for t in m[1].split("||")]
    bits = set()
    for term in terms:
        t = re.fullmatch(r"bits_x2 == (\d+)", term)
        if not t:
            raise ValueError(f"unexpected host check term {term!r}")
        bits.add(int(t[1]))
    pairs = [tuple(map(int, p)) for p in re.findall(r"\((\d+),(\d+)\)", m[2])]
    if len(pairs) != len(set(pairs)):
        raise ValueError("duplicate pair in the host check string")
    return bits, set(pairs)


def tc_prefill_ladder(source):
    """([(condition pair, launched pair)], final else body: 'torch_check' or a launched pair)."""
    body = _moe_out_prefill(source)
    start = body.index("  if (intermediate_size == ")
    ladder = body[start:body.index("\n}\n", start)]
    arm = re.compile(r"  (?:if|\} else if) \(intermediate_size == (\d+) && bits_x2 == (\d+)\) \{\n"
                     r"    launch\(std::integral_constant<int, (\d+)>\{\}, "
                     r"std::integral_constant<int, (\d+)>\{\}\);\n")
    arms, pos = [], 0
    while True:
        m = arm.match(ladder, pos)
        if not m:
            break
        a, b, c, d = map(int, m.groups())
        arms.append(((a, b), (c, d)))
        pos = m.end()
    rest = ladder[pos:]
    if not rest.startswith("  } else {\n"):
        raise ValueError("TC prefill ladder has no final else")
    tail = rest[len("  } else {\n"):]
    launch = re.fullmatch(r"    launch\(std::integral_constant<int, (\d+)>\{\}, "
                          r"std::integral_constant<int, (\d+)>\{\}\);\n  \}", tail)
    if launch:
        return arms, tuple(map(int, launch.groups()))
    if re.fullmatch(r"(?:    //[^\n]*\n)*    TORCH_CHECK\(false, [^;]*\);\n  \}", tail, re.S):
        return arms, "torch_check"
    raise ValueError(f"unexpected final else body {tail!r}")


def prefill_7b_configs(source):
    """Ordered (intermediate, bits_x2) of EXL3_MOE_PREFILL_CONFIGS."""
    body = source.split("#define EXL3_MOE_PREFILL_CONFIGS(X)", 1)
    if len(body) != 2:
        raise ValueError("EXL3_MOE_PREFILL_CONFIGS not found")
    macro = body[1].split("\n\n", 1)[0]
    configs = []
    for h, i, b in re.findall(r"X\((\d+), (\d+), (\d+)\)", macro):
        if int(h) != 5120:
            raise ValueError("hidden must be 5120")
        configs.append((int(i), int(b)))
    if len(configs) != len(set(configs)):
        raise ValueError("duplicate 7b configuration")
    return configs


def tc_v2_bits(source):
    """bits_x2 of the TC-v2 LaneShape static assert (moe_v2.cu)."""
    m = re.search(r'static_assert\(((?:kBits == \d+(?: \|\| )?)+), "bits_x2 instance"\);', source)
    if not m:
        raise ValueError("TC-v2 bits assert not found")
    return {int(b) for b in re.findall(r"kBits == (\d+)", m[1])}


def agreement(hook, layers, tc_prefill, prefill_7b, tc_v2):
    """Raise unless the five sources admit one consistent set; return a summary."""
    bits = hook_bits(hook)
    v2_off = hook_v2_excluded_bits(hook)
    check_bits, check_pairs = tc_prefill_check(tc_prefill)
    arms, final = tc_prefill_ladder(tc_prefill)
    configs = prefill_7b_configs(prefill_7b)
    v2_kernel = tc_v2_bits(tc_v2)
    expected = {(i, b) for i in WIDTHS for b in bits}
    problems = []
    if layers_bits(layers) != bits:
        problems.append(f"layers.py admits {sorted(layers_bits(layers))}, hook {sorted(bits)}")
    if check_bits != bits:
        problems.append(f"TC prefill host check admits {sorted(check_bits)}, hook {sorted(bits)}")
    if check_pairs != expected:
        problems.append(f"TC prefill check string names {sorted(check_pairs)}")
    if any(cond != launched for cond, launched in arms):
        problems.append("a TC prefill arm launches a pair other than its condition")
    if {cond for cond, _ in arms} != expected or len(arms) != len(expected):
        problems.append(f"TC prefill arms {[c for c, _ in arms]} differ from {sorted(expected)}")
    if final != "torch_check":
        problems.append(f"TC prefill final else launches {final}")
    if set(configs) != expected:
        problems.append(f"7b configs {configs} differ from {sorted(expected)}")
    if not (bits - v2_off) <= v2_kernel:
        problems.append(f"hook keeps TC-v2 for bits {sorted(bits - v2_off)}, "
                        f"moe_v2.cu has {sorted(v2_kernel)}")
    if problems:
        raise ValueError("admitted sets disagree: " + "; ".join(problems))
    return dict(bits=sorted(bits), pairs=sorted(expected), tc_v2_bits=sorted(bits - v2_off),
                tc_prefill_arms=[list(c) for c, _ in arms], prefill_7b_configs=[list(c) for c in configs])
