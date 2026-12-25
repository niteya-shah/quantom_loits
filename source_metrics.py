import ast
import subprocess
import tempfile
import tokenize
from collections import defaultdict
from io import StringIO
from pathlib import Path


GROUPS = ("core", "interface", "support")
FILES = {
    "PyTorch": {
        "pytorch/loits.py": ("python", {
            "TorchLOITS": "interface",
        }),
    },
    "JAX": {
        "jax_backend/loits.py": ("python", {}),
        "jax_backend/__init__.py": "support",
    },
    "C++": {
        "cpp/loits_core.cpp": "core", "cpp/loits_core.hpp": "core",
        "cpp/bindings.cpp": "interface", "cpp/backend.py": "interface",
        "rng/philox.hpp": "support",
    },
    "OpenMP": {
        "openmp/loits_core.cpp": "core", "openmp/loits_core.hpp": "core",
        "openmp/bindings.cpp": "interface", "openmp/backend.py": "interface",
        "rng/philox.hpp": "support",
    },
    "SYCL": {
        "sycl/loits_core.cpp": "core", "sycl/loits_core.hpp": "core",
        "sycl/bindings.cpp": "interface", "sycl/backend.py": "interface",
        "sycl/runtime.cpp": "support", "sycl/runtime.hpp": "support",
        "rng/philox.hpp": "support",
    },
    "Triton": {
        "triton_backend/kernels.py": ("python", {
            "_synchronize_current_device": "support", "_profile_region": "support",
            "_region": "support",
        }),
        "triton_backend/backend.py": ("python", {
            "availability": "support", "_cpu_device_guard": "support",
            "_device_guard": "support", "_TritonLOITSFunction": "interface", "TritonLOITS": "interface",
        }),
    },
}


def python_tokens(source):
    ignored = {tokenize.ENCODING, tokenize.ENDMARKER, tokenize.INDENT,
               tokenize.DEDENT, tokenize.NEWLINE, tokenize.NL, tokenize.COMMENT}
    for token in tokenize.generate_tokens(StringIO(source).readline):
        if token.type not in ignored:
            yield token.start[0], token.end[0] - int(token.end[1] == 0 and token.end[0] > token.start[0])


def cpp_tokens(path):
    from clang import cindex

    index = cindex.Index.create()
    unit = index.parse(str(path), args=["-x", "c++", "-std=c++17"],
                       options=cindex.TranslationUnit.PARSE_INCOMPLETE)
    extent = unit.get_extent(str(path), (0, len(path.read_bytes())))
    # clang_tokenize lexes the raw source range, not an expanded translation unit.
    for token in unit.get_tokens(extent=extent):
        if token.kind != cindex.TokenKind.COMMENT:
            start = token.extent.start
            end = token.extent.end
            yield start.line, end.line - int(end.column == 1 and end.line > start.line)


def classifications(path, rule):
    if isinstance(rule, str):
        return defaultdict(lambda: rule)
    result = defaultdict(lambda: "support")
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            for lineno in range(start, node.end_lineno + 1):
                result[lineno] = rule[1].get(node.name, "core")
    return result


def measure(path, rule):
    groups = classifications(path, rule)
    tokens = defaultdict(int)
    lines = defaultdict(set)
    spans = python_tokens(path.read_text()) if path.suffix == ".py" else cpp_tokens(path)
    for first, last in spans:
        tokens[groups[first]] += 1
        for lineno in range(first, last + 1):
            lines[groups[lineno]].add(lineno)
    return {group: len(lines[group]) for group in GROUPS}, dict(tokens)


def formatted_copy(source, destination):
    destination.write_bytes(source.read_bytes())
    if source.suffix == ".py":
        subprocess.run(["black", "--quiet", "--line-length", "88", "--target-version", "py312", str(destination)], check=True)
    else:
        subprocess.run(["clang-format", "--style={BasedOnStyle: LLVM, ColumnLimit: 88}", "-i", str(destination)], check=True)


def sloc_rows(repo):
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        for implementation, files in FILES.items():
            sloc = defaultdict(int)
            tokens = defaultdict(int)
            for relative, rule in files.items():
                path = repo / relative
                formatted = Path(temp) / path.name
                formatted_copy(path, formatted)
                line_counts, _ = measure(formatted, rule)
                _, token_counts = measure(path, rule)
                for group in GROUPS:
                    sloc[group] += line_counts.get(group, 0)
                    tokens[group] += token_counts.get(group, 0)
            total = sum(sloc.values())
            rows.append(dict(
                implementation=implementation,
                **{f"{g}_sloc": sloc[g] for g in GROUPS},
                total_sloc=total,
                **{f"{g}_tokens": tokens[g] for g in GROUPS},
                total_tokens=sum(tokens.values()),
            ))
    base = rows[0]
    for row in rows:
        row["total_sloc_ratio_vs_pytorch"] = row["total_sloc"] / base["total_sloc"]
        row["core_sloc_ratio_vs_pytorch"] = row["core_sloc"] / base["core_sloc"]
        row["total_token_ratio_vs_pytorch"] = row["total_tokens"] / base["total_tokens"]
        row["interface_fraction_pct"] = 100 * row["interface_sloc"] / row["total_sloc"]
    return rows
