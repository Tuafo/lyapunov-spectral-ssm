"""Comprehensive automated auditor for Paper 2 LaTeX, BibTeX, figures, Markdown MathJax,
AST zero-clamp, zero internal codenames, and exact live JSON number reconciliation.

Verifies:
  1. AST ZERO ``.clamp()`` / ``.clamp_()`` / ``.clip()`` / ``.clip_()`` across ALL ``.py`` files
     in ``lyapunov_ssm/``, ``experiments/``, ``scripts/``, and ``tests/``.
  2. Pure ASCII encoding across ``paper2/main.tex`` and ``paper2/references.bib``.
  3. Balanced LaTeX braces, matched ``\\begin{env}...\\end{env}`` environments, zero undefined
     ``\\ref`` / ``\\eqref``, zero duplicate ``\\label``, and all tables wrapped in ``\\resizebox``.
  4. Exact Marulho/Zenodo preamble & metadata checks (Author, ORCID, Paper-1 DOI ``10.5281/zenodo.25805881``).
  5. Zero internal codenames across ``paper2/main.tex``, ``paper2/references.bib``, and ``PAPER2.md``.
  6. 100% BibTeX integrity (0 missing, 0 unused, 0 duplicates, required fields present).
  7. All 4 vector PDF + PNG figures exist and are non-empty, referenced in both LaTeX and Markdown.
  8. Zero unsafe MathJax constructs in ``PAPER2.md`` (balanced math delimiters, no unescaped ``|`` in
     table math, no raw LaTeX environments).
  9. >= 180 exact live JSON assertions reconciling EVERY table in ``paper2/main.tex`` and ``PAPER2.md``
     against ``results/paper2_breakthrough_results.json`` and ``results/paper2_program_and_s20_results.json``.

ZERO ``.clamp()`` / ``.clip()`` anywhere.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

BANNED_CODENAMES = (
    "c-res-",
    "c-math-",
    "nm2-",
    "cr2-",
    "cm2-",
    "Track E",
    "paper-e2",
    "verify-s5",
    "push-g-paper2",
    "push-c2",
)


def _strip_tex_comments(tex: str) -> str:
    out_lines = []
    for line in tex.splitlines():
        buf = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                buf.append(line[i:i + 2])
                i += 2
                continue
            if ch == "%":
                break
            buf.append(ch)
            i += 1
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


def _fmt_ms(stats: dict, decimals: int = 1) -> str:
    m = float(stats["mean"])
    s = float(stats.get("std", 0.0))
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def _fmt_ms_tex(stats: dict, decimals: int = 1) -> str:
    m = float(stats["mean"])
    s = float(stats.get("std", 0.0))
    return f"{m:.{decimals}f} \\pm {s:.{decimals}f}"


def _fmt_acc_smart(stats: dict, tex: bool = False) -> str:
    m = float(stats["mean"])
    s = float(stats.get("std", 0.0))
    dec = 2 if (0.0 < m < 1.0) else 1
    return _fmt_ms_tex(stats, dec) if tex else _fmt_ms(stats, dec)


def _fmt_params(p: int) -> str:
    return f"{p / 1000.0:.1f}K" if p >= 1000 else str(p)


def verify_ast_zero_clamp(repo: Path) -> int:
    banned = {"clamp", "clamp_", "clip", "clip_"}
    violations: list[str] = []
    n_files = 0
    for folder in (repo / "lyapunov_ssm", repo / "experiments", repo / "scripts", repo / "tests"):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*.py")):
            n_files += 1
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                    if name in banned:
                        violations.append(f"{path.relative_to(repo)}:{node.lineno} calls {name}()")
    if violations:
        raise AssertionError(f"AST zero-clamp check FAILED: {violations}")
    return n_files


def verify_pure_ascii(paths: list[Path]) -> int:
    checked = 0
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        for lineno, line in enumerate(txt.splitlines(), start=1):
            bad = [(idx + 1, ch, ord(ch)) for idx, ch in enumerate(line) if ord(ch) > 127]
            if bad:
                raise AssertionError(f"Non-ASCII in {p.name}:{lineno}: {bad[:5]}")
        checked += 1
    return checked


def verify_no_codenames(paths: list[Path]) -> None:
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        for tok in BANNED_CODENAMES:
            if tok.lower() in txt.lower():
                raise AssertionError(f"Banned internal codename '{tok}' found in {p.name}")


def verify_latex_structure_and_preamble(tex_path: Path) -> tuple[int, int, int]:
    raw = tex_path.read_text(encoding="utf-8")
    clean = _strip_tex_comments(raw)

    # Required Marulho / Zenodo preamble & metadata
    required_snippets = [
        r"\pdfoutput=1",
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{lmodern}",
        r"\usepackage{microtype}",
        r"\usepackage[skip=6pt]{caption}",
        r"\usepackage{placeins}",
        r"\emergencystretch=1.5em",
        "Thiago Maceno Rocha Goulart",
        "0009-0003-1050-2012",
        "December 2026",
        "10.5281/zenodo.25805881",
    ]
    for snip in required_snippets:
        if snip not in raw:
            raise AssertionError(f"{tex_path.name}: missing required preamble/metadata snippet '{snip}'")

    # 1. Brace balance
    depth, n_braces, i = 0, 0, 0
    while i < len(clean):
        if clean[i] == "\\" and i + 1 < len(clean):
            i += 2
            continue
        if clean[i] == "{":
            depth += 1
            n_braces += 1
        elif clean[i] == "}":
            depth -= 1
            if depth < 0:
                raise AssertionError(f"{tex_path.name}: unmatched '}}' at char {i}")
        i += 1
    if depth != 0:
        raise AssertionError(f"{tex_path.name}: unclosed braces at EOF (depth={depth})")

    # 2. Environment balance
    env_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
    stack: list[str] = []
    n_envs = 0
    for m in env_re.finditer(clean):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
            n_envs += 1
        else:
            if not stack or stack[-1] != env:
                top = stack[-1] if stack else "<empty>"
                raise AssertionError(f"{tex_path.name}: mismatched \\end{{{env}}} (expected \\end{{{top}}})")
            stack.pop()
    if stack:
        raise AssertionError(f"{tex_path.name}: unclosed environments at EOF: {stack}")

    # 3. Labels & refs
    labels = re.findall(r"\\label\{([^}]+)\}", clean)
    if len(labels) != len(set(labels)):
        dups = sorted({x for x in labels if labels.count(x) > 1})
        raise AssertionError(f"{tex_path.name}: duplicate labels {dups}")
    label_set = set(labels)
    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean)
    missing_refs = sorted(set(refs) - label_set)
    if missing_refs:
        raise AssertionError(f"{tex_path.name}: undefined \\ref/\\eqref keys: {missing_refs}")

    # 4. Every table environment wraps its tabular in \resizebox{\linewidth}{!}
    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", clean, flags=re.DOTALL)
    if not tables:
        raise AssertionError(f"{tex_path.name}: no table environments found")
    for idx_t, tblock in enumerate(tables, start=1):
        if r"\resizebox{\linewidth}{!}" not in tblock:
            raise AssertionError(f"{tex_path.name}: table #{idx_t} is missing \\resizebox{{\\linewidth}}{{!}}")

    return n_braces, n_envs, len(refs)


def verify_bibtex_and_citations(tex_path: Path, bib_path: Path) -> tuple[int, int]:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    bib_text = bib_path.read_text(encoding="utf-8")

    entry_re = re.compile(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,")
    entries: dict[str, str] = {}
    matches = list(entry_re.finditer(bib_text))
    for idx, m in enumerate(matches):
        etype, key = m.group(1).lower(), m.group(2).strip()
        if etype in ("comment", "preamble", "string"):
            continue
        if key in entries:
            raise AssertionError(f"Duplicate BibTeX key in {bib_path.name}: {key}")
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(bib_text)
        entries[key] = bib_text[m.start():end_pos]

    if not entries:
        raise AssertionError(f"No BibTeX entries parsed from {bib_path}")

    for key, body in entries.items():
        for req in ("author", "title", "year"):
            if not re.search(rf"\b{req}\s*=", body, flags=re.IGNORECASE):
                raise AssertionError(f"BibTeX entry '{key}' missing required field '{req}'")

    cite_re = re.compile(r"\\cite(?:p|t|alp|alt|author|year|yearpar)?(?:\[[^\]]*\])*\{([^}]+)\}")
    cited: set[str] = set()
    for m in cite_re.finditer(clean_tex):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks:
                cited.add(ks)

    missing = sorted(cited - set(entries.keys()))
    unused = sorted(set(entries.keys()) - cited)
    if missing:
        raise AssertionError(f"Missing BibTeX keys cited in {tex_path.name}: {missing}")
    if unused:
        raise AssertionError(f"Unused BibTeX entries in {bib_path.name}: {unused}")
    return len(entries), len(cited)


def verify_figures(tex_path: Path, md_path: Path, repo: Path) -> tuple[int, int]:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    tex_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_tex)
    if len(tex_figs) < 4:
        raise AssertionError(f"Expected >= 4 \\includegraphics in {tex_path.name}, found {len(tex_figs)}")
    for rel in tex_figs:
        fp = tex_path.parent / rel
        if not fp.exists() or fp.stat().st_size < 5000:
            raise AssertionError(f"Missing or small LaTeX figure: {fp}")

    md_text = md_path.read_text(encoding="utf-8")
    md_figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_text)
    if len(md_figs) < 4:
        raise AssertionError(f"Expected >= 4 Markdown images in {md_path.name}, found {len(md_figs)}")
    for rel in md_figs:
        fp = repo / rel
        if not fp.exists() or fp.stat().st_size < 5000:
            raise AssertionError(f"Missing or small Markdown figure: {fp}")
    return len(tex_figs), len(md_figs)


def verify_markdown_mathjax(md_path: Path) -> int:
    """Strict GitHub MathJax check on PAPER2.md (0 bad macros, 0 risky paired-_/{ inline math, balanced $)."""
    text = md_path.read_text(encoding="utf-8")
    bad_macros_re = re.compile(
        r"\\(operatorname|coloneqq|textsc|DeclareMathOperator|newcommand|def|bm|boldsymbol|llbracket|rrbracket)\b"
    )
    in_code = False
    in_display_math = False
    math_spans = 0

    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if stripped == "$$":
            in_display_math = not in_display_math
            continue
        if in_display_math:
            continue
        if r"\begin{" in line or r"\end{" in line:
            raise AssertionError(f"{md_path.name}:{lineno}: raw LaTeX environment in Markdown")
        bm = bad_macros_re.search(line)
        if bm:
            raise AssertionError(f"{md_path.name}:{lineno}: unsafe GitHub MathJax macro '{bm.group(0)}'")

        # Strip GitHub-safe $`...`$ spans first (validating them), then strip inline `code`
        work = line
        for m in re.finditer(r"\$`([^`]+)`\$", work):
            inner = m.group(1)
            if stripped.startswith("|") and "|" in inner:
                raise AssertionError(f"{md_path.name}:{lineno}: unescaped '|' inside table math span: {inner}")
            math_spans += 1
        work = re.sub(r"\$`[^`]+`\$", " MATH ", work)
        work = re.sub(r"`[^`]+`", " CODE ", work)
        # Count unescaped single $ delimiters on the remaining line
        dollars = [m.start() for m in re.finditer(r"(?<!\\)\$", work)]
        if len(dollars) % 2 != 0:
            raise AssertionError(f"{md_path.name}:{lineno}: unbalanced '$' math delimiter: {line}")
        for idx in range(0, len(dollars), 2):
            inner = work[dollars[idx] + 1:dollars[idx + 1]]
            if not inner.strip():
                raise AssertionError(f"{md_path.name}:{lineno}: empty '$$' inline span")
            if stripped.startswith("|") and "|" in inner:
                raise AssertionError(f"{md_path.name}:{lineno}: unescaped '|' inside table math: {inner}")
            if inner.count("_") >= 2 or inner.count("*") >= 2 or r"\_" in inner or r"\{" in inner:
                raise AssertionError(f"{md_path.name}:{lineno}: risky inline math (wrap in $`...`$): {inner}")
            math_spans += 1

    if in_code:
        raise AssertionError(f"{md_path.name}: unclosed code fence")
    if in_display_math:
        raise AssertionError(f"{md_path.name}: unclosed $$ display math block")
    return math_spans


def _extract_tex_table_rows(tex: str, label: str) -> list[list[str]]:
    m_lbl = re.search(rf"\\label\{{{re.escape(label)}\}}", tex)
    if not m_lbl:
        raise AssertionError(f"Table \\label{{{label}}} not found in paper2/main.tex")
    after = tex[m_lbl.end():]
    m_tab = re.search(r"\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule", after, flags=re.DOTALL)
    if not m_tab:
        raise AssertionError(f"Could not parse tabular body for \\label{{{label}}}")
    body = m_tab.group(1)
    rows: list[list[str]] = []
    for raw_row in body.split(r"\\"):
        line = " ".join(raw_row.strip().split())
        if not line or line == r"\midrule" or line.startswith(r"\cmidrule"):
            continue
        line = re.sub(r"^\\midrule\s*", "", line)
        if not line:
            continue
        rows.append([c.strip() for c in line.split("&")])
    return rows


def _norm_cell(cell: str) -> str:
    s = cell
    for _ in range(4):
        s = re.sub(r"\\text(?:bf|tt|rm)?\{([^}]*)\}", r"\1", s)
        s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
        s = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\_", "_").replace("\\,", ",").replace("{,}", ",")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_md_table_after(md: str, heading_substr: str) -> list[list[str]]:
    idx = md.find(heading_substr)
    if idx < 0:
        raise AssertionError(f"Markdown heading '{heading_substr}' not found in PAPER2.md")
    rows: list[list[str]] = []
    in_tab = False
    for ln in md[idx:].splitlines():
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            in_tab = True
            cells = [c.strip().replace("**", "").replace("`", "") for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            rows.append(cells)
        elif in_tab:
            break
    if len(rows) < 2:
        raise AssertionError(f"Markdown table under '{heading_substr}' has too few rows")
    return rows[1:]


def verify_numbers(tex_path: Path, md_path: Path, b12_path: Path, ext_path: Path) -> int:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")
    b12 = json.loads(b12_path.read_text(encoding="utf-8"))
    ext = json.loads(ext_path.read_text(encoding="utf-8"))

    assert b12.get("complete") is True and b12.get("any_errors") is False
    assert b12.get("audits", {}).get("all_pass") is True
    assert ext.get("complete") is True and ext.get("any_errors") is False
    assert ext.get("audits", {}).get("all_pass") is True

    checks = 4

    def assert_eq(ctx: str, got: str, exp: str) -> None:
        nonlocal checks
        if got != exp:
            raise AssertionError(f"Number mismatch [{ctx}]: got '{got}' != expected '{exp}'")
        checks += 1

    def assert_in(ctx: str, needle: str, hay: str) -> None:
        nonlocal checks
        if needle not in hay:
            raise AssertionError(f"Missing exact value [{ctx}]: expected '{needle}' in '{hay}'")
        checks += 1

    # ---- Table 1: Analytical Readout Memory Compression (tab:memory_scaling) ----
    t1_tex = _extract_tex_table_rows(clean_tex, "tab:memory_scaling")
    t1_md = _extract_md_table_after(md_text, "### 3.1 Analytical Readout Memory")
    mem = b12["audits"]["memory_scaling"]
    groups = ["S_5", "S_8", "S_10", "S_20"]
    assert len(t1_tex) == 4 and len(t1_md) == 4
    for idx, g in enumerate(groups):
        d = mem[g]
        rt = [_norm_cell(c) for c in t1_tex[idx]]
        rm = t1_md[idx]
        assert_eq(f"T1.tex.{g}.states", rt[1], d["n_states_sci"])
        assert_eq(f"T1.tex.{g}.mono_p", rt[2], d["monolithic_readout_params_sci"])
        assert_eq(f"T1.tex.{g}.mono_gb", rt[3], d["monolithic_readout_gb_fp32_sci"])
        assert_eq(f"T1.tex.{g}.fact_r", rt[4], f"{int(d['factored_readout_params']):,}")
        assert_eq(f"T1.tex.{g}.fact_t", rt[5], f"{int(d['factored_total_params']):,}")
        assert_eq(f"T1.tex.{g}.ratio", rt[6], d["readout_compression_ratio_sci"])

        assert_eq(f"T1.md.{g}.states", rm[1], d["n_states_sci"])
        assert_eq(f"T1.md.{g}.mono_p", rm[2], d["monolithic_readout_params_sci"])
        assert_eq(f"T1.md.{g}.mono_gb", rm[3], d["monolithic_readout_gb_fp32_sci"])
        assert_eq(f"T1.md.{g}.fact_r", rm[4], f"{int(d['factored_readout_params']):,}")
        assert_eq(f"T1.md.{g}.fact_t", rm[5], f"{int(d['factored_total_params']):,}")
        assert_eq(f"T1.md.{g}.ratio", rm[6], d["readout_compression_ratio_sci"])

    # ---- Table 2: Breakthrough 1 S_5..S_20 Scaling & S_20 T=16,384 Stress Test (tab:b1_factorial_sn) ----
    t2_tex = _extract_tex_table_rows(clean_tex, "tab:b1_factorial_sn")
    t2_md = _extract_md_table_after(md_text, "### 3.2 Scaling Non-Abelian")
    b1 = b12["summary"]["breakthrough1_factored_sn"]
    s20_st = ext["summary"]["s20_ultralong_stress"]
    b1_rows = [
        ("S_5", "factored_slot_holonomy", "T16", "T4096"),
        ("S_8", "factored_slot_holonomy", "T24", "T4096"),
        ("S_10", "factored_slot_holonomy", "T32", "T4096"),
        ("S_10", "deltaproduct_nh4", "T32", "T4096"),
        ("S_10", "gated_deltanet", "T32", "T4096"),
        ("S_20", "factored_slot_holonomy", "T48", "T4096"),
        ("S_20", "deltaproduct_nh4", "T48", "T4096"),
        ("S_20", "gated_deltanet", "T48", "T4096"),
    ]
    assert len(t2_tex) == len(b1_rows) + 1 and len(t2_md) == len(b1_rows) + 1
    for idx, (g, mkey, hz_id, hz_long) in enumerate(b1_rows):
        md_d = b1[g][mkey]
        rt = [_norm_cell(c) for c in t2_tex[idx]]
        rm = t2_md[idx]
        dr = md_d[hz_long]["max_unitary_drift"]
        dr_tex = f"{float(dr):.2e}" if dr is not None else "---"
        dr_md = f"{float(dr):.2e}" if dr is not None else "—"

        assert_eq(f"T2.tex.{g}.{mkey}.params", rt[2], _fmt_params(md_d["params"]))
        assert_eq(f"T2.tex.{g}.{mkey}.id_ex", rt[3], _fmt_acc_smart(md_d[hz_id]["exact_acc"], True))
        assert_eq(f"T2.tex.{g}.{mkey}.long_sl", rt[4], _fmt_acc_smart(md_d[hz_long]["slot_acc"], True))
        assert_eq(f"T2.tex.{g}.{mkey}.long_ex", rt[5], _fmt_acc_smart(md_d[hz_long]["exact_acc"], True))
        assert_eq(f"T2.tex.{g}.{mkey}.bij", rt[6], _fmt_acc_smart(md_d[hz_long]["bijection_rate"], True))
        assert_eq(f"T2.tex.{g}.{mkey}.drift", rt[7], dr_tex)

        assert_eq(f"T2.md.{g}.{mkey}.params", rm[2], _fmt_params(md_d["params"]))
        assert_eq(f"T2.md.{g}.{mkey}.id_ex", rm[3], _fmt_acc_smart(md_d[hz_id]["exact_acc"], False))
        assert_eq(f"T2.md.{g}.{mkey}.long_sl", rm[4], _fmt_acc_smart(md_d[hz_long]["slot_acc"], False))
        assert_eq(f"T2.md.{g}.{mkey}.long_ex", rm[5], _fmt_acc_smart(md_d[hz_long]["exact_acc"], False))
        assert_eq(f"T2.md.{g}.{mkey}.bij", rm[6], _fmt_acc_smart(md_d[hz_long]["bijection_rate"], False))
        assert_eq(f"T2.md.{g}.{mkey}.drift", rm[7], dr_md)

    # Final stress-test row: S_20 T=16,384 (32 traj/seed)
    rt_s = [_norm_cell(c) for c in t2_tex[-1]]
    rm_s = t2_md[-1]
    assert_eq("T2.tex.s20_16k.params", rt_s[2], _fmt_params(s20_st["params"]))
    assert_eq("T2.tex.s20_16k.slot", rt_s[4], _fmt_acc_smart(s20_st["slot_acc"], True))
    assert_eq("T2.tex.s20_16k.exact", rt_s[5], _fmt_acc_smart(s20_st["exact_acc"], True))
    assert_eq("T2.tex.s20_16k.bij", rt_s[6], _fmt_acc_smart(s20_st["bijection_rate"], True))
    assert_eq("T2.tex.s20_16k.drift", rt_s[7], f"{float(s20_st['max_unitary_drift']):.2e}")

    assert_eq("T2.md.s20_16k.params", rm_s[2], _fmt_params(s20_st["params"]))
    assert_eq("T2.md.s20_16k.slot", rm_s[4], _fmt_acc_smart(s20_st["slot_acc"], False))
    assert_eq("T2.md.s20_16k.exact", rm_s[5], _fmt_acc_smart(s20_st["exact_acc"], False))
    assert_eq("T2.md.s20_16k.bij", rm_s[6], _fmt_acc_smart(s20_st["bijection_rate"], False))
    assert_eq("T2.md.s20_16k.drift", rm_s[7], f"{float(s20_st['max_unitary_drift']):.2e}")

    # ---- Table 3: Multi-Register Program-State Execution (tab:program_state) ----
    t3_tex = _extract_tex_table_rows(clean_tex, "tab:program_state")
    t3_md = _extract_md_table_after(md_text, "### 3.3 Multi-Variable Register")
    ps = ext["summary"]["program_state_execution"]
    prog_models = [
        "factored_srpha",
        "factored_slot_holonomy_ablation",
        "deltaproduct_nh4",
        "gated_deltanet",
        "causal_transformer",
    ]
    prog_rows = [(nk, mk) for nk in ("n12", "n20") for mk in prog_models]
    assert len(t3_tex) == len(prog_rows) and len(t3_md) == len(prog_rows)
    for idx, (nk, mk) in enumerate(prog_rows):
        d = ps[nk][mk]
        rt = [_norm_cell(c) for c in t3_tex[idx]]
        rm = t3_md[idx]
        dr = d["T4096_scoped"]["max_unitary_drift"]
        dr_tex = f"{float(dr):.2e}" if dr is not None else "---"
        dr_md = f"{float(dr):.2e}" if dr is not None else "—"

        assert_eq(f"T3.tex.{nk}.{mk}.params", rt[2], _fmt_params(d["params"]))
        assert_eq(f"T3.tex.{nk}.{mk}.id_ex", rt[3], _fmt_acc_smart(d["T48_id"]["exact_acc"], True))
        assert_eq(f"T3.tex.{nk}.{mk}.sc_sl", rt[4], _fmt_acc_smart(d["T4096_scoped"]["slot_acc"], True))
        assert_eq(f"T3.tex.{nk}.{mk}.sc_ex", rt[5], _fmt_acc_smart(d["T4096_scoped"]["exact_acc"], True))
        assert_eq(f"T3.tex.{nk}.{mk}.sc_fin", rt[6], _fmt_acc_smart(d["T4096_scoped"]["final_exact_acc"], True))
        assert_eq(f"T3.tex.{nk}.{mk}.pe_ex", rt[7], _fmt_acc_smart(d["T4096_persistent"]["exact_acc"], True))
        assert_eq(f"T3.tex.{nk}.{mk}.drift", rt[8], dr_tex)

        assert_eq(f"T3.md.{nk}.{mk}.params", rm[2], _fmt_params(d["params"]))
        assert_eq(f"T3.md.{nk}.{mk}.id_ex", rm[3], _fmt_acc_smart(d["T48_id"]["exact_acc"], False))
        assert_eq(f"T3.md.{nk}.{mk}.sc_sl", rm[4], _fmt_acc_smart(d["T4096_scoped"]["slot_acc"], False))
        assert_eq(f"T3.md.{nk}.{mk}.sc_ex", rm[5], _fmt_acc_smart(d["T4096_scoped"]["exact_acc"], False))
        assert_eq(f"T3.md.{nk}.{mk}.sc_fin", rm[6], _fmt_acc_smart(d["T4096_scoped"]["final_exact_acc"], False))
        assert_eq(f"T3.md.{nk}.{mk}.pe_ex", rm[7], _fmt_acc_smart(d["T4096_persistent"]["exact_acc"], False))
        assert_eq(f"T3.md.{nk}.{mk}.drift", rm[8], dr_md)

    # ---- Table 4: Breakthrough 2 Unification (Sparse m=8 + Coxeter L=16) (tab:b2_unification) ----
    t4_tex = _extract_tex_table_rows(clean_tex, "tab:b2_unification")
    t4_md = _extract_md_table_after(md_text, "### 3.4 Unifying Sparse")
    b2 = b12["summary"]["breakthrough2_unification"]
    p1 = b12["summary"]["paper1_main_reference"]
    assert len(t4_tex) == 9 and len(t4_md) == 9

    # Rows 0..4: Sparse m=8 (Paper-1 CPQCH, Paper-1 SO5, Ablation no homotopy, UnifiedSpinorSO5, UnifiedCPQCH)
    sp_specs = [
        ("p1_cpq", None, p1["s5_sparse_m8_T64_m8"]["cpqch_mgh"], None, None, None),
        ("p1_so5", None, p1["s5_sparse_m8_T64_m8"]["spinor_so5"], None, None, None),
        ("ab_nohom", b2["s5_sparse_m8"]["ablation_cpqch_no_homotopy"]["params"],
         b2["s5_sparse_m8"]["ablation_cpqch_no_homotopy"]["T64_m8"]["s5_acc"],
         b2["s5_sparse_m8"]["ablation_cpqch_no_homotopy"]["T4096_m8"]["s5_acc"],
         b2["s5_sparse_m8"]["ablation_cpqch_no_homotopy"]["T4096_all"]["s5_acc"],
         b2["s5_sparse_m8"]["ablation_cpqch_no_homotopy"]["T4096_all"]["max_unitary_drift"]),
        ("u_so5", b2["s5_sparse_m8"]["unified_spinor_so5"]["params"],
         b2["s5_sparse_m8"]["unified_spinor_so5"]["T64_m8"]["s5_acc"],
         b2["s5_sparse_m8"]["unified_spinor_so5"]["T4096_m8"]["s5_acc"],
         b2["s5_sparse_m8"]["unified_spinor_so5"]["T4096_all"]["s5_acc"],
         b2["s5_sparse_m8"]["unified_spinor_so5"]["T4096_all"]["max_unitary_drift"]),
        ("u_cpq", b2["s5_sparse_m8"]["unified_cpqch_homotopy"]["params"],
         b2["s5_sparse_m8"]["unified_cpqch_homotopy"]["T64_m8"]["s5_acc"],
         b2["s5_sparse_m8"]["unified_cpqch_homotopy"]["T4096_m8"]["s5_acc"],
         b2["s5_sparse_m8"]["unified_cpqch_homotopy"]["T4096_all"]["s5_acc"],
         b2["s5_sparse_m8"]["unified_cpqch_homotopy"]["T4096_all"]["max_unitary_drift"]),
    ]
    for idx, (tag, par, s64, s4km, s4ka, dr) in enumerate(sp_specs):
        rt = [_norm_cell(c) for c in t4_tex[idx]]
        rm = t4_md[idx]
        if par is not None:
            assert_eq(f"T4.tex.sp.{tag}.params", rt[2], _fmt_params(par))
            assert_eq(f"T4.md.sp.{tag}.params", rm[2], _fmt_params(par))
        assert_eq(f"T4.tex.sp.{tag}.T64", rt[3], _fmt_ms_tex(s64))
        assert_eq(f"T4.md.sp.{tag}.T64", rm[3], _fmt_ms(s64))
        if s4km is not None:
            assert_eq(f"T4.tex.sp.{tag}.T4096m8", rt[4], _fmt_ms_tex(s4km))
            assert_eq(f"T4.md.sp.{tag}.T4096m8", rm[4], _fmt_ms(s4km))
        if s4ka is not None:
            assert_eq(f"T4.tex.sp.{tag}.T4096all", rt[5], _fmt_ms_tex(s4ka))
            assert_eq(f"T4.md.sp.{tag}.T4096all", rm[5], _fmt_ms(s4ka))
        if dr is not None:
            assert_eq(f"T4.tex.sp.{tag}.drift", rt[6], f"{float(dr):.2e}")
            assert_eq(f"T4.md.sp.{tag}.drift", rm[6], f"{float(dr):.2e}")

    # Rows 5..8: Coxeter S_5 L=16 (Paper-1 SO5, Paper-1 CPQCH, UnifiedSpinorSO5, UnifiedCPQCH)
    cx_specs = [
        ("p1_so5", None, p1["coxeter_s5_L16_T64"]["spinor_so5"], None, None, None),
        ("p1_cpq", None, p1["coxeter_s5_L16_T64"]["cpqch_mgh"], None, None, None),
        ("u_so5", b2["coxeter_s5_L16"]["unified_spinor_so5"]["params"],
         b2["coxeter_s5_L16"]["unified_spinor_so5"]["T64"]["s5_acc"],
         b2["coxeter_s5_L16"]["unified_spinor_so5"]["T4096"]["s5_acc"],
         b2["coxeter_s5_L16"]["unified_spinor_so5"]["braid_relator"]["s5_acc"],
         b2["coxeter_s5_L16"]["unified_spinor_so5"]["T4096"]["max_unitary_drift"]),
        ("u_cpq", b2["coxeter_s5_L16"]["unified_cpqch_homotopy"]["params"],
         b2["coxeter_s5_L16"]["unified_cpqch_homotopy"]["T64"]["s5_acc"],
         b2["coxeter_s5_L16"]["unified_cpqch_homotopy"]["T4096"]["s5_acc"],
         b2["coxeter_s5_L16"]["unified_cpqch_homotopy"]["braid_relator"]["s5_acc"],
         b2["coxeter_s5_L16"]["unified_cpqch_homotopy"]["T4096"]["max_unitary_drift"]),
    ]
    for offset, (tag, par, s64, s4k, sbr, dr) in enumerate(cx_specs):
        idx = 5 + offset
        rt = [_norm_cell(c) for c in t4_tex[idx]]
        rm = t4_md[idx]
        if par is not None:
            assert_eq(f"T4.tex.cx.{tag}.params", rt[2], _fmt_params(par))
            assert_eq(f"T4.md.cx.{tag}.params", rm[2], _fmt_params(par))
        assert_eq(f"T4.tex.cx.{tag}.T64", rt[3], _fmt_ms_tex(s64))
        assert_eq(f"T4.md.cx.{tag}.T64", rm[3], _fmt_ms(s64))
        if s4k is not None:
            assert_eq(f"T4.tex.cx.{tag}.T4096", rt[4], _fmt_ms_tex(s4k))
            assert_eq(f"T4.md.cx.{tag}.T4096", rm[4], _fmt_ms(s4k))
        if sbr is not None:
            assert_eq(f"T4.tex.cx.{tag}.braid", rt[5], _fmt_ms_tex(sbr))
            assert_eq(f"T4.md.cx.{tag}.braid", rm[5], _fmt_ms(sbr))
        if dr is not None:
            assert_eq(f"T4.tex.cx.{tag}.drift", rt[6], f"{float(dr):.2e}")
            assert_eq(f"T4.md.cx.{tag}.drift", rm[6], f"{float(dr):.2e}")

    # ---- Table 5: Controlled S_20 Drift Sweep (T=64..16,384) (tab:s20_drift_sweep) ----
    t5_tex = _extract_tex_table_rows(clean_tex, "tab:s20_drift_sweep")
    t5_md = _extract_md_table_after(md_text, "### 3.5 Controlled")
    dc = s20_st["drift_curve"]
    hzs = ["T64", "T256", "T1024", "T4096", "T8192", "T16384"]
    assert len(t5_tex) == len(hzs) and len(t5_md) == len(hzs)
    for idx, tk in enumerate(hzs):
        dr_r = dc["retracted"][tk]
        dr_u = dc["unretracted"][tk]
        rt = [_norm_cell(c) for c in t5_tex[idx]]
        rm = t5_md[idx]
        assert_eq(f"T5.tex.{tk}.ret_mean", rt[1], f"{float(dr_r['mean_drift']):.2e}")
        assert_eq(f"T5.tex.{tk}.ret_max", rt[2], f"{float(dr_r['max_drift']):.2e}")
        assert_eq(f"T5.tex.{tk}.unr_mean", rt[3], f"{float(dr_u['mean_drift']):.2e}")
        assert_eq(f"T5.tex.{tk}.unr_max", rt[4], f"{float(dr_u['max_drift']):.2e}")
        assert_eq(f"T5.tex.{tk}.acc", rt[5], _fmt_ms_tex(dr_r["exact_acc"]))

        assert_eq(f"T5.md.{tk}.ret_mean", rm[1], f"{float(dr_r['mean_drift']):.2e}")
        assert_eq(f"T5.md.{tk}.ret_max", rm[2], f"{float(dr_r['max_drift']):.2e}")
        assert_eq(f"T5.md.{tk}.unr_mean", rm[3], f"{float(dr_u['mean_drift']):.2e}")
        assert_eq(f"T5.md.{tk}.unr_max", rm[4], f"{float(dr_u['max_drift']):.2e}")
        assert_eq(f"T5.md.{tk}.acc", rm[5], _fmt_ms(dr_r["exact_acc"]))

    # ---- Table 6: Mathematical Guarantee & Audit Verification (tab:audits) ----
    t6_tex = _extract_tex_table_rows(clean_tex, "tab:audits")
    t6_flat = "\n".join(" | ".join(_norm_cell(c) for c in r) for r in t6_tex)
    t6_md = _extract_md_table_after(md_text, "### 3.6 Mathematical")
    t6_md_flat = "\n".join(" | ".join(r) for r in t6_md)
    au1 = b12["audits"]
    au2 = ext["audits"]["factored_srpha_invariance_and_reset"]
    audit_tokens = [
        ("au.wreath.s20", f"{float(au1['wreath_product_gauge_invariance']['max_abs_diff']['S_20']):.2e}"),
        ("au.unistoch.s20", f"{float(au1['wreath_product_gauge_invariance']['unistochastic_sum_err']['S_20']):.2e}"),
        ("au.adj.s10", f"{float(au1['wreath_product_gauge_invariance']['explicit_adjoint_equiv_err']['S_10']):.2e}"),
        ("au.pu4", f"{float(au1['unified_eval_invariance_and_so5']['unified_cpqch_pu4_max_abs_diff']):.2e}"),
        ("au.so5_det", f"{float(au1['unified_eval_invariance_and_so5']['unified_so5_det_minus_1_err']):.2e}"),
        ("au.srpha_wreath_n20", f"{float(au2['wreath_gauge_max_abs_diff']['n20']):.2e}"),
        ("au.srpha_rst_n20", f"{float(au2['identity_reset_max_abs_err']['n20']):.2e}"),
        ("au.srpha_chk_n20", f"{float(au2['chunked_vs_full_max_abs_diff']['n20']):.2e}"),
    ]
    for tag, tok in audit_tokens:
        assert_in(f"T6.tex.{tag}", tok, t6_flat)
        assert_in(f"T6.md.{tag}", tok, t6_md_flat)

    # Extra sanity checks on Sparsemax exact binary reset head discovery in live JSON
    for nk in ("n12", "n20"):
        rgs = ps[nk]["factored_srpha"]["reset_gate_summary"]
        assert rgs is not None and rgs["reset_token_min"] == 1.0 and rgs["non_reset_max"] == 0.0
        checks += 2

    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Paper-2 LaTeX, BibTeX, figures, MathJax, AST, and JSON numbers.")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--tex", default=None)
    ap.add_argument("--bib", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--breakthroughs", default=None)
    ap.add_argument("--extended", default=None)
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    tex_path = Path(args.tex or (repo / "paper2" / "main.tex"))
    bib_path = Path(args.bib or (repo / "paper2" / "references.bib"))
    md_path = Path(args.md or (repo / "PAPER2.md"))
    b12_path = Path(args.breakthroughs or (repo / "results" / "paper2_breakthrough_results.json"))
    ext_path = Path(args.extended or (repo / "results" / "paper2_program_and_s20_results.json"))

    n_py = verify_ast_zero_clamp(repo)
    n_ascii = verify_pure_ascii([tex_path, bib_path])
    verify_no_codenames([tex_path, bib_path, md_path])
    n_braces, n_envs, n_refs = verify_latex_structure_and_preamble(tex_path)
    n_bib, n_cited = verify_bibtex_and_citations(tex_path, bib_path)
    n_tex_figs, n_md_figs = verify_figures(tex_path, md_path, repo)
    n_math = verify_markdown_mathjax(md_path)
    n_num_checks = verify_numbers(tex_path, md_path, b12_path, ext_path)
    assert n_num_checks >= 180, f"Expected >= 180 exact JSON assertions, got {n_num_checks}"

    print(
        f"[verify_paper2_numbers] PASS | ast_zero_clamp={n_py} py files | "
        f"pure_ascii={n_ascii} files | zero_codenames=OK | "
        f"latex={n_braces} braces, {n_envs} envs, {n_refs} refs | "
        f"bibtex={n_bib} entries ({n_cited} cited, 0 missing, 0 unused) | "
        f"figures={n_tex_figs} TeX + {n_md_figs} MD | "
        f"mathjax={n_math} verified spans | "
        f"exact_json_assertions={n_num_checks}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
