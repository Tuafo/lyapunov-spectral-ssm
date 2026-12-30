"""Programmatic verification of manuscript LaTeX, BibTeX, figures, AST zero-clamp, and JSON numbers.

Verifies:
  1. AST ZERO ``.clamp()`` / ``.clamp_()`` / ``.clip()`` / ``.clip_()`` across ALL ``.py`` files in
     ``lyapunov_ssm/``, ``experiments/``, ``scripts/``, and ``tests/``.
  2. Balanced LaTeX braces ``{`` / ``}`` and matched ``\\begin{env}...\\end{env}`` environments in
     ``paper/main.tex`` (ignoring comments and escaped braces).
  3. BibTeX integrity: every citation key in ``paper/main.tex`` exists in ``paper/references.bib``,
     zero duplicate BibTeX keys, zero unused orphan entries, and required fields (author, title, year)
     present on every entry.
  4. Figure integrity: every ``\\includegraphics{...}`` in ``paper/main.tex`` exists in ``paper/``
     (non-empty) and every ``![...](...)`` image in ``PAPER.md`` exists in the repository (non-empty).
  5. Exact numerical reconciliation of ALL tables in ``paper/main.tex`` (Tables 1--5 + Appendix
     ``tab:param_budgets``) and key tables in ``PAPER.md`` against ground-truth JSON files
     (``results/literature_benchmark_results.json``, ``results/kill_test_v5_results.json``, and
     optional ``results/coxeter_ablation_results.json`` when present).

Zero ``.clamp()`` / ``.clip()`` anywhere.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _fmt_ms(stats: dict) -> str:
    m = float(stats["mean"])
    s = float(stats.get("std", 0.0))
    return f"{m:.1f} ± {s:.1f}"


def _fmt_ms_tex(stats: dict) -> str:
    m = float(stats["mean"])
    s = float(stats.get("std", 0.0))
    return f"{m:.1f} \\pm {s:.1f}"


def _fmt_params(p: int) -> str:
    return f"{p / 1000.0:.1f}K" if p >= 1000 else str(p)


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


def verify_latex_balance(tex_path: Path) -> tuple[int, int]:
    clean = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    # 1. Brace balance (ignoring escaped \{ and \})
    depth = 0
    n_braces = 0
    i = 0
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
                raise AssertionError(f"{tex_path.name}: unmatched closing brace '}}' at char {i}")
        i += 1
    if depth != 0:
        raise AssertionError(f"{tex_path.name}: unclosed braces at EOF (remaining depth={depth})")

    # 2. Environment balance \begin{...} / \end{...}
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
        raise AssertionError(f"{tex_path.name}: unclosed LaTeX environments at EOF: {stack}")
    return n_braces, n_envs


def verify_bibtex_and_citations(tex_path: Path, bib_path: Path) -> tuple[int, int]:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    bib_text = bib_path.read_text(encoding="utf-8")

    # Parse @entry{key, ...} blocks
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

    # Validate required fields on every entry
    for key, body in entries.items():
        for req in ("author", "title", "year"):
            if not re.search(rf"\b{req}\s*=", body, flags=re.IGNORECASE):
                raise AssertionError(f"BibTeX entry '{key}' missing required field '{req}'")

    # Extract all citation keys from paper/main.tex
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
        raise AssertionError(f"Unused BibTeX entries in {bib_path.name} (cite or remove): {unused}")
    return len(entries), len(cited)


def verify_figures(tex_path: Path, md_path: Path, repo: Path) -> tuple[int, int]:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    inc_re = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
    tex_figs = inc_re.findall(clean_tex)
    if not tex_figs:
        raise AssertionError(f"No \\includegraphics found in {tex_path.name}")
    for rel in tex_figs:
        fp = tex_path.parent / rel
        if not fp.exists() or fp.stat().st_size < 1000:
            raise AssertionError(f"Missing or empty LaTeX figure: {fp} (referenced as '{rel}')")

    md_text = md_path.read_text(encoding="utf-8")
    md_figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_text)
    if not md_figs:
        raise AssertionError(f"No Markdown image links found in {md_path.name}")
    for rel in md_figs:
        fp = repo / rel
        if not fp.exists() or fp.stat().st_size < 1000:
            raise AssertionError(f"Missing or empty Markdown figure: {fp} (referenced as '{rel}')")
    return len(tex_figs), len(md_figs)


def _extract_tex_table_rows(tex: str, label: str) -> list[list[str]]:
    """Extract tabular data rows (between \\midrule and \\bottomrule) for a table with \\label{label}."""
    m_lbl = re.search(rf"\\label\{{{re.escape(label)}\}}", tex)
    if not m_lbl:
        raise AssertionError(f"Table \\label{{{label}}} not found in paper/main.tex")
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
        cells = [c.strip() for c in line.split("&")]
        rows.append(cells)
    return rows


def _norm_cell(cell: str) -> str:
    """Normalize LaTeX formatting (\\textbf, \\mathbf, \\text, $, \\_, spaces) for exact string comparison."""
    s = cell
    for _ in range(3):
        s = re.sub(r"\\text(?:bf|tt|rm)?\{([^}]*)\}", r"\1", s)
        s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\_", "_").replace("\\,", ",").replace("{,}", ",")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_md_table_after(md: str, heading_substr: str) -> list[list[str]]:
    idx = md.find(heading_substr)
    if idx < 0:
        raise AssertionError(f"Markdown heading '{heading_substr}' not found in PAPER.md")
    lines = md[idx:].splitlines()
    rows: list[list[str]] = []
    in_tab = False
    for ln in lines:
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
    return rows[1:]  # skip header row


def verify_numbers(tex_path: Path, md_path: Path, lit_path: Path, v5_path: Path,
                   cox_ab_path: Path | None = None) -> int:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")
    lit = json.loads(lit_path.read_text(encoding="utf-8"))
    v5 = json.loads(v5_path.read_text(encoding="utf-8"))
    lsum = lit["summary"]
    vsum = v5["summary"]
    checks = 0

    def assert_eq(ctx: str, got: str, exp: str) -> None:
        nonlocal checks
        if got != exp:
            raise AssertionError(f"Number mismatch [{ctx}]: got '{got}' != expected '{exp}'")
        checks += 1

    # ---- Table 1: Canonical Group Extrapolation (tab:lit_groups) ----
    t1_tex = _extract_tex_table_rows(clean_tex, "tab:lit_groups")
    t1_md = _extract_md_table_after(md_text, "### 3.1 Canonical Non-Solvable")
    model_order = [
        ("cpqch_mgh", "CPQCH-MGH (Ours)"),
        ("spinor_so5", "Spinor-SO(5) (Ours)"),
        ("deltaproduct_nh8", "DeltaProduct"),
        ("deltaproduct_nh4", "DeltaProduct"),
        ("deltaproduct_nh2", "DeltaProduct"),
        ("deltaproduct_nh1", "DeltaProduct"),
        ("gated_deltanet", "Gated DeltaNet"),
        ("mamba_diag_ssm", "Mamba Diag SSM"),
        ("causal_transformer", "Causal Transformer"),
    ]
    assert len(t1_tex) == len(model_order) + 1, f"Table 1 TeX row count {len(t1_tex)}"
    assert len(t1_md) == len(model_order) + 1, f"Table 1 MD row count {len(t1_md)}"
    for idx, (mkey, _) in enumerate(model_order):
        r_tex = [_norm_cell(c) for c in t1_tex[idx]]
        r_md = t1_md[idx]
        a5_d = lsum["a5_extrapolation"][mkey]
        s5_d = lsum["s5_extrapolation"][mkey]
        s6_d = lsum["s6_scaling"][mkey]
        assert_eq(f"T1.tex.{mkey}.a5_p", r_tex[1], _fmt_params(a5_d["params"]))
        assert_eq(f"T1.tex.{mkey}.a5_acc", r_tex[2], _fmt_ms_tex(a5_d["T16384"]["acc"]))
        assert_eq(f"T1.tex.{mkey}.s5_p", r_tex[3], _fmt_params(s5_d["params"]))
        assert_eq(f"T1.tex.{mkey}.s5_acc", r_tex[4], _fmt_ms_tex(s5_d["T16384"]["acc"]))
        assert_eq(f"T1.tex.{mkey}.s6_p", r_tex[5], _fmt_params(s6_d["params"]))
        assert_eq(f"T1.tex.{mkey}.s6_acc", r_tex[6], _fmt_ms_tex(s6_d["T4096"]["acc"]))

        assert_eq(f"T1.md.{mkey}.a5_p", r_md[1], _fmt_params(a5_d["params"]))
        assert_eq(f"T1.md.{mkey}.a5_acc", r_md[2], _fmt_ms(a5_d["T16384"]["acc"]))
        assert_eq(f"T1.md.{mkey}.s5_p", r_md[3], _fmt_params(s5_d["params"]))
        assert_eq(f"T1.md.{mkey}.s5_acc", r_md[4], _fmt_ms(s5_d["T16384"]["acc"]))
        assert_eq(f"T1.md.{mkey}.s6_p", r_md[5], _fmt_params(s6_d["params"]))
        assert_eq(f"T1.md.{mkey}.s6_acc", r_md[6], _fmt_ms(s6_d["T4096"]["acc"]))

    # 0-ULP int64 row
    c5_exp = _fmt_ms_tex(lsum["s5_crystal_int64"]["cpqch_mgh"]["T100000"])
    c6_exp = _fmt_ms_tex(lsum["s6_crystal_int64"]["cpqch_mgh"]["T4096"])
    assert c5_exp in _norm_cell(t1_tex[-1][4]) and c6_exp in _norm_cell(t1_tex[-1][6])
    checks += 2

    # ---- Table 2: Coxeter Poincare Sweep (tab:coxeter_poincare) ----
    t2_tex = _extract_tex_table_rows(clean_tex, "tab:coxeter_poincare")
    t2_md = _extract_md_table_after(md_text, "### 3.2 Coxeter")
    by_L = lit["coxeter_poincare_theory"]["by_L"]
    cox_s = lsum["coxeter_sweep"]
    Ls = sorted(by_L.keys(), key=int)
    assert len(t2_tex) == len(Ls) and len(t2_md) == len(Ls)
    for idx, L_str in enumerate(Ls):
        info = by_L[L_str]
        lk = f"L{L_str}"
        cpq = cox_s["cpqch_mgh"][lk]
        dp4 = cox_s["deltaproduct_nh4"][lk]
        r_tex = [_norm_cell(c) for c in t2_tex[idx]]
        r_md = t2_md[idx]
        assert_eq(f"T2.tex.L{L_str}.L", r_tex[0], L_str)
        assert_eq(f"T2.tex.L{L_str}.ball", r_tex[1], f"{info['ball_size']}/120 ({info['coverage_pct']:.2f}\\%)")
        assert_eq(f"T2.tex.L{L_str}.inball", r_tex[2], f"{info['exact_T64_in_ball_pct']:.2f}\\%")
        assert_eq(f"T2.tex.L{L_str}.cpq64", r_tex[3], _fmt_ms_tex(cpq["T64"]))
        assert_eq(f"T2.tex.L{L_str}.cpq512", r_tex[4], _fmt_ms_tex(cpq["T512"]))
        assert_eq(f"T2.tex.L{L_str}.dp64", r_tex[5], _fmt_ms_tex(dp4["T64"]))
        assert_eq(f"T2.tex.L{L_str}.dp512", r_tex[6], _fmt_ms_tex(dp4["T512"]))

        assert_eq(f"T2.md.L{L_str}.cpq64", r_md[3], _fmt_ms(cpq["T64"]))
        assert_eq(f"T2.md.L{L_str}.cpq512", r_md[4], _fmt_ms(cpq["T512"]))
        assert_eq(f"T2.md.L{L_str}.dp64", r_md[5], _fmt_ms(dp4["T64"]))
        assert_eq(f"T2.md.L{L_str}.dp512", r_md[6], _fmt_ms(dp4["T512"]))

    # ---- Table 3: Systematic Component Ablation (tab:ablations) ----
    t3_tex = _extract_tex_table_rows(clean_tex, "tab:ablations")
    t3_md = _extract_md_table_after(md_text, "### 3.3 Systematic Component")
    ab_order = ["full_cpqch_mgh", "minus_diverse_init", "minus_per_head_CE", "minus_L_MGH", "minus_Halley_polar"]
    assert len(t3_tex) == len(ab_order) and len(t3_md) == len(ab_order)
    for idx, var in enumerate(ab_order):
        s5v = lsum["ablations"]["s5"][var]
        s6v = lsum["ablations"]["s6"][var]
        r_tex = [_norm_cell(c) for c in t3_tex[idx]]
        r_md = t3_md[idx]
        dr5 = f"{float(s5v['max_unitary_drift_long']):.2e}"
        dr6 = f"{float(s6v['max_unitary_drift_long']):.2e}"
        assert_eq(f"T3.tex.{var}.s5_acc", r_tex[1], _fmt_ms_tex(s5v["T16384"]["acc"]))
        assert_eq(f"T3.tex.{var}.s5_dr", r_tex[2], dr5)
        assert_eq(f"T3.tex.{var}.s6_acc", r_tex[3], _fmt_ms_tex(s6v["T4096"]["acc"]))
        assert_eq(f"T3.tex.{var}.s6_dr", r_tex[4], dr6)

        assert_eq(f"T3.md.{var}.s5_acc", r_md[1], _fmt_ms(s5v["T16384"]["acc"]))
        assert_eq(f"T3.md.{var}.s5_dr", r_md[2], dr5)
        assert_eq(f"T3.md.{var}.s6_acc", r_md[3], _fmt_ms(s6v["T4096"]["acc"]))
        assert_eq(f"T3.md.{var}.s6_dr", r_md[4], dr6)

    # ---- Table 4: Formal Languages (tab:formal_languages) ----
    t4_tex = _extract_tex_table_rows(clean_tex, "tab:formal_languages")
    t4_md = _extract_md_table_after(md_text, "### 3.4 Formal Language")
    fl_order = [
        "cpqch_mgh", "spinor_so5", "lyap_scan",
        "deltaproduct_nh8", "deltaproduct_nh4", "deltaproduct_nh2", "deltaproduct_nh1",
        "gated_deltanet", "mamba_diag_ssm", "causal_transformer",
    ]
    assert len(t4_tex) == len(fl_order) and len(t4_md) == len(fl_order)
    fl = lsum["formal_languages"]
    for idx, mkey in enumerate(fl_order):
        r_tex = [_norm_cell(c) for c in t4_tex[idx]]
        r_md = t4_md[idx]
        for col_i, (tkey, skey) in enumerate([("parity", "T512"), ("mod5", "T512"), ("dyck2", "ood_d5")], start=1):
            st = (fl[tkey].get(mkey) or {}).get(skey)
            if st is None:
                assert_eq(f"T4.tex.{mkey}.{tkey}", r_tex[col_i], "---")
                assert_eq(f"T4.md.{mkey}.{tkey}", r_md[col_i], "—")
            else:
                assert_eq(f"T4.tex.{mkey}.{tkey}", r_tex[col_i], _fmt_ms_tex(st))
                assert_eq(f"T4.md.{mkey}.{tkey}", r_md[col_i], _fmt_ms(st))

    # ---- Table 5: Gauge-Invariance, Sparse Supervision, SR-PHA & Frozen-LLM Verification Gates (tab:v5_gates) ----
    t5_tex = _extract_tex_table_rows(clean_tex, "tab:v5_gates")
    t5_flat = "\n".join(" | ".join(_norm_cell(c) for c in r) for r in t5_tex)
    su4 = vsum["s5_extrapolation"]["spinor_u4"]["T16384"]
    cpq5 = vsum["s5_extrapolation"]["cpqch_mgh"]["T16384"]
    sp8 = vsum["s5_sparse_m8"]
    sr16 = vsum["sr_pha_and_na_ratti"]["sr_pha_kv"]["T16384"]
    llm = vsum["sr_pha_and_na_ratti"]["frozen_llm_na_ratti"]
    na10k = v5["audits"]["na_ratti_exact_generator_10k"]

    v5_required_tokens = [
        ("v5.spinor_u4.acc", _fmt_ms_tex(su4["s5_acc"])),
        ("v5.spinor_u4.drift", f"{float(su4['max_unitary_drift']):.2e}"),
        ("v5.cpqch.acc", _fmt_ms_tex(cpq5["s5_acc"])),
        ("v5.cpqch.drift", f"{float(cpq5['max_unitary_drift']):.2e}"),
        ("v5.m8.so5", _fmt_ms_tex(sp8["spinor_so5_crit"]["s5_acc"])),
        ("v5.m8.cpq", _fmt_ms_tex(sp8["cpqch_mgh_crit"]["s5_acc"])),
        ("v5.m8.sub", _fmt_ms_tex(sp8["sub_critical_cayley"]["s5_acc"])),
        ("v5.m8.haar", _fmt_ms_tex(sp8["haar_barren_cayley"]["s5_acc"])),
        ("v5.m8.abel", _fmt_ms_tex(sp8["abelian_o1_ssm"]["s5_acc"])),
        ("v5.srpha.16k", _fmt_ms_tex(sr16)),
        ("v5.llm.backend", str(llm["backend"])),
        ("v5.llm.surg", f"{float(llm['na_ratti_prose_surgery']['na_ratti_acc']):.1f}"),
        ("v5.llm.neu_trig", f"{float(llm['neutral_prose_trigger_audit']['max_neutral_trigger_mass']):.1f}"),
        ("v5.na10k.ms", f"{float(na10k['surgery_ms']):.4f}"),
        ("v5.na10k.drift", f"{float(na10k['post_surgery_drift']):.2e}"),
    ]
    for tag, tok in v5_required_tokens:
        if tok not in t5_flat:
            raise AssertionError(f"v5 Table 5 (TeX) missing exact token [{tag}] = '{tok}'")
        checks += 1
    t5_md = _extract_md_table_after(md_text, "### 3.5 Gauge-Invariance Controls")
    t5_md_flat = "\n".join(" | ".join(r) for r in t5_md)
    for tag, tok in v5_required_tokens:
        tok_md = tok.replace("\\pm", "±")
        if tok_md not in t5_md_flat:
            raise AssertionError(f"v5 Table 5 (MD) missing exact token [{tag}] = '{tok_md}'")
        checks += 1
    # Verify frozen LLM backend & 100.0% across all 5 horizons in JSON itself
    assert llm["backend"] == "Qwen/Qwen2.5-0.5B"
    for hz in ("T16", "T32", "T64", "T128", "T256"):
        assert float(llm["horizons"][hz]["state_acc"]) == 100.0
        assert float(llm["horizons"][hz]["clause_acc"]) == 100.0
        assert float(llm["horizons"][hz]["filler_exact_zero_rate"]) == 100.0
        checks += 3

    # ---- Appendix Table: Exact Integer Parameter Budgets (tab:param_budgets) ----
    tp_tex = _extract_tex_table_rows(clean_tex, "tab:param_budgets")
    pb = lit["param_budgets"]
    task_cols = ["a5", "s5", "s6", "coxeter", "parity", "mod5", "dyck2"]
    assert len(tp_tex) == len(fl_order)
    for idx, mkey in enumerate(fl_order):
        r_tex = [_norm_cell(c) for c in tp_tex[idx]]
        for col_i, tkey in enumerate(task_cols, start=1):
            meta = pb[tkey].get(mkey)
            if meta is None:
                assert_eq(f"AppParams.{mkey}.{tkey}", r_tex[col_i], "---")
            else:
                assert_eq(f"AppParams.{mkey}.{tkey}", r_tex[col_i], f"{int(meta['params']):,}")

    # ---- Extended Coxeter S_5 (L=16) & Long-S_6 Ablation Verification (tab:ablations_coxeter) ----
    if cox_ab_path is not None and cox_ab_path.exists():
        ca = json.loads(cox_ab_path.read_text(encoding="utf-8"))
        assert ca.get("complete") is True and ca.get("any_errors") is False, (
            f"coxeter_ablation_results.json is incomplete or has errors: {ca.get('meta')}"
        )
        checks += 1
        csum = ca.get("summary") or {}
        cox_ab = csum.get("coxeter_s5_L16") or {}
        s6l_ab = csum.get("s6_long") or {}
        tc_tex = _extract_tex_table_rows(clean_tex, "tab:ablations_coxeter")
        tc_md = _extract_md_table_after(md_text, "#### Table 3b: Extended Coxeter")
        assert len(tc_tex) == len(ab_order) and len(tc_md) == len(ab_order)
        for idx, var in enumerate(ab_order):
            r_tex = [_norm_cell(c) for c in tc_tex[idx]]
            r_md = tc_md[idx]
            cv = cox_ab[var]
            sv = s6l_ab[var]
            drc = f"{float(cv['max_unitary_drift_long']):.2e}"
            drs = f"{float(sv['max_unitary_drift_long']):.2e}"
            mgh_c = "---" if var == "minus_L_MGH" else f"{float(cv['final_mgh']['mean']):.4f}"
            mgh_s = "---" if var == "minus_L_MGH" else f"{float(sv['final_mgh']['mean']):.4f}"
            mgh_c_md = "—" if var == "minus_L_MGH" else mgh_c
            mgh_s_md = "—" if var == "minus_L_MGH" else mgh_s

            assert_eq(f"T3b.tex.{var}.cox_acc", r_tex[1], _fmt_ms_tex(cv["T4096"]["acc"]))
            assert_eq(f"T3b.tex.{var}.cox_dr", r_tex[2], drc)
            assert_eq(f"T3b.tex.{var}.cox_mgh", r_tex[3], mgh_c)
            assert_eq(f"T3b.tex.{var}.s6_acc", r_tex[4], _fmt_ms_tex(sv["T16384"]["acc"]))
            assert_eq(f"T3b.tex.{var}.s6_dr", r_tex[5], drs)
            assert_eq(f"T3b.tex.{var}.s6_mgh", r_tex[6], mgh_s)

            assert_eq(f"T3b.md.{var}.cox_acc", r_md[1], _fmt_ms(cv["T4096"]["acc"]))
            assert_eq(f"T3b.md.{var}.cox_dr", r_md[2], drc)
            assert_eq(f"T3b.md.{var}.cox_mgh", r_md[3], mgh_c_md)
            assert_eq(f"T3b.md.{var}.s6_acc", r_md[4], _fmt_ms(sv["T16384"]["acc"]))
            assert_eq(f"T3b.md.{var}.s6_dr", r_md[5], drs)
            assert_eq(f"T3b.md.{var}.s6_mgh", r_md[6], mgh_s_md)

    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify manuscript LaTeX, BibTeX, figures, AST, and JSON numbers.")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--tex", default=None)
    ap.add_argument("--bib", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--lit", default=None)
    ap.add_argument("--v5", default=None)
    ap.add_argument("--coxeter-ablation", default=None)
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    tex_path = Path(args.tex or (repo / "paper" / "main.tex"))
    bib_path = Path(args.bib or (repo / "paper" / "references.bib"))
    md_path = Path(args.md or (repo / "PAPER.md"))
    lit_path = Path(args.lit or (repo / "results" / "literature_benchmark_results.json"))
    v5_path = Path(args.v5 or (repo / "results" / "kill_test_v5_results.json"))
    cox_path = Path(args.coxeter_ablation) if args.coxeter_ablation else (repo / "results" / "coxeter_ablation_results.json")

    n_py = verify_ast_zero_clamp(repo)
    n_braces, n_envs = verify_latex_balance(tex_path)
    n_bib, n_cited = verify_bibtex_and_citations(tex_path, bib_path)
    n_tex_figs, n_md_figs = verify_figures(tex_path, md_path, repo)
    n_num_checks = verify_numbers(tex_path, md_path, lit_path, v5_path, cox_ab_path=cox_path)

    print(
        f"[verify_paper_numbers] PASS | ast_zero_clamp={n_py} py files | "
        f"latex_balance={n_braces} braces, {n_envs} envs | "
        f"bibtex={n_bib} entries ({n_cited} cited, 0 missing, 0 unused) | "
        f"figures={n_tex_figs} TeX + {n_md_figs} MD | "
        f"exact_number_checks={n_num_checks} | "
        f"coxeter_ablation_present={cox_path.exists()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
