"""Deterministic integrity & LaTeX hygiene tests for the HARP-Q S6 academic paper package."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"
TEX_PATH = PAPER_DIR / "harpq_arxiv.tex"
BIB_PATH = PAPER_DIR / "references.bib"
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_paper_assets.py"


class TestPaperAssets(unittest.TestCase):
    def test_build_paper_assets_rebuilds_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "paper_out"
            res = subprocess.run(
                [
                    sys.executable,
                    "-W",
                    "error",
                    str(SCRIPT_PATH),
                    "--repo-root",
                    str(REPO_ROOT),
                    "--paper-dir",
                    str(out_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            summary = json.loads(res.stdout)
            self.assertEqual(summary["sealed_ledgers_verified"], 7)
            expected_stems = [
                "fig1_small_pc_memory_pareto",
                "fig2_deepseek70b_ssd_wall",
                "fig3_mistral_context_and_compact_rht32",
                "fig4_granite_zerostall_moe",
            ]
            for stem in expected_stems:
                pdf_path = out_dir / "figures" / f"{stem}.pdf"
                svg_path = out_dir / "figures" / f"{stem}.svg"
                self.assertTrue(pdf_path.is_file() and pdf_path.stat().st_size > 1000)
                self.assertTrue(svg_path.is_file() and svg_path.stat().st_size > 1000)
                pdf_bytes = pdf_path.read_bytes()
                self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4\n"))
                self.assertIn(b"%%EOF", pdf_bytes[-32:])
                svg_text = svg_path.read_text(encoding="utf-8")
                self.assertTrue(svg_text.startswith("<svg ") and svg_text.strip().endswith("</svg>"))

            expected_tables = [
                "tab_portfolio.tex",
                "tab_gptoss120b.tex",
                "tab_g72_spec.tex",
                "tab_mistral.tex",
                "tab_glm53_744b.tex",
            ]
            for tab in expected_tables:
                tpath = out_dir / "tables" / tab
                self.assertTrue(tpath.is_file())
                content = tpath.read_text(encoding="utf-8")
                self.assertIn("\\begin{table*}", content)
                self.assertIn("\\end{table*}", content)
                self.assertIn("\\toprule", content)
                self.assertIn("\\bottomrule", content)

    def test_paper_references_figures_tables_and_citations_resolve(self) -> None:
        tex = TEX_PATH.read_text(encoding="utf-8")
        bib = BIB_PATH.read_text(encoding="utf-8")

        # 1. Every \includegraphics target exists in paper/
        figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
        self.assertEqual(len(figs), 4)
        for rel in figs:
            p = PAPER_DIR / rel
            self.assertTrue(p.is_file(), f"Missing included figure: {rel}")
            self.assertTrue(p.read_bytes().startswith(b"%PDF-1.4\n"))

        # 2. Every \input table exists in paper/
        inputs = re.findall(r"\\input\{([^}]+)\}", tex)
        self.assertEqual(len(inputs), 5)
        full_tex = tex
        for rel in inputs:
            p = PAPER_DIR / rel
            self.assertTrue(p.is_file(), f"Missing input table: {rel}")
            full_tex += "\n" + p.read_text(encoding="utf-8")

        # 3. Every \cite{...} key exists in references.bib (and all bib keys are used)
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
        self.assertGreaterEqual(len(bib_keys), 20)
        cited_keys = set()
        for grp in re.findall(r"\\cite\{([^}]+)\}", full_tex):
            for k in grp.split(","):
                cited_keys.add(k.strip())
        self.assertEqual(cited_keys - bib_keys, set(), "Citations missing from references.bib")
        self.assertEqual(bib_keys - cited_keys, set(), "Unused BibTeX entries")

        # 4. Every \ref{...} and \eqref{...} resolves to a defined \label{...}
        labels = set(re.findall(r"\\label\{([^}]+)\}", full_tex))
        refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", full_tex))
        self.assertEqual(refs - labels, set(), "Unresolved LaTeX refs")

    def test_paper_latex_syntax_and_environments_hygiene(self) -> None:
        tex = TEX_PATH.read_text(encoding="utf-8")

        # Balanced \begin{env} / \end{env} stack
        stack: list[str] = []
        for kind, env in re.findall(r"\\(begin|end)\{([^}]+)\}", tex):
            if kind == "begin":
                stack.append(env)
            else:
                self.assertTrue(stack and stack[-1] == env, f"Mismatched LaTeX env: end{{{env}}} with stack {stack}")
                stack.pop()
        self.assertEqual(stack, [], f"Unclosed LaTeX environments: {stack}")

        # No unescaped '&' outside tabular/align environments; no unescaped '_' outside math/path commands
        in_tabular = False
        in_eq = False
        for lineno, raw in enumerate(tex.splitlines(), start=1):
            line = re.sub(r"(?<!\\)%.*$", "", raw)
            if "\\begin{tabular" in line or "\\begin{align" in line:
                in_tabular = True
            if "\\end{tabular" in line or "\\end{align" in line:
                in_tabular = False
            if "\\begin{equation" in line:
                in_eq = True
            if "\\end{equation" in line:
                in_eq = False
            if not in_tabular:
                self.assertIsNone(
                    re.search(r"(?<!\\)&", line),
                    f"Unescaped '&' in prose at line {lineno}: {raw}",
                )
            if not in_eq:
                # Strip inline $...$ math and commands taking raw identifiers/paths
                stripped = re.sub(r"\$[^$]+\$", "", line)
                stripped = re.sub(r"\\(?:label|(?:eq)?ref|cite|includegraphics(?:\[[^\]]*\])?|input|bibliography|url)\{[^}]*\}", "", stripped)
                self.assertIsNone(
                    re.search(r"(?<!\\)_", stripped),
                    f"Unescaped '_' outside math/commands at line {lineno}: {raw}",
                )

        # Every sealed ledger mentioned in appendix exists in repo
        ledgers = re.findall(r"docs/evidence/[a-z0-9_\\]+\.sha256", tex)
        self.assertEqual(len(ledgers), 7)
        for l in ledgers:
            clean = l.replace("\\_", "_")
            self.assertTrue((REPO_ROOT / clean).is_file(), f"Missing sealed ledger: {clean}")


if __name__ == "__main__":
    unittest.main()
