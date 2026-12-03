"""Exports: CSV files, LaTeX tables (article layout), standalone HTML report."""

from __future__ import annotations

import base64
import html
import io
import json
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------- helpers
def _fmt(x, digits: int = 4) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def _write(path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _latex_escape(value) -> str:
    """Escape user-provided text for a LaTeX text context."""
    return "".join(_LATEX_ESCAPES.get(character, character) for character in str(value))


def _latex_caption(value, default: str) -> str:
    return _latex_escape(value) if value else default


# ------------------------------------------------------------------------- CSV
def to_csv(result, directory, prefix: str = "results") -> list[Path]:
    """Write the study outputs as CSV files; returns the written paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []

    main = directory / f"{prefix}_main.csv"
    result.table().to_csv(main, index=False)
    written.append(main)

    if result.sobol.S2 is not None:
        s2 = directory / f"{prefix}_s2.csv"
        result.s2_table().to_csv(s2, index=False)
        written.append(s2)

        names = result.criteria_names
        matrix = np.asarray(result.sobol.S2, dtype=float).copy()
        lower = np.tril_indices_from(matrix, k=-1)
        matrix[lower] = matrix.T[lower]
        s2_matrix = directory / f"{prefix}_s2_matrix.csv"
        import pandas as pd

        pd.DataFrame(matrix, index=names, columns=names).to_csv(s2_matrix)
        written.append(s2_matrix)

    summary = directory / f"{prefix}_summary.csv"
    summary_values = result.summary()
    summary_values["thresholds"] = json.dumps(asdict(result.thresholds), sort_keys=True)
    summary_values["reference_point"] = json.dumps(
        None if result.reference_point is None else result.reference_point.tolist()
    )
    summary_values.to_csv(summary, header=["value"])
    written.append(summary)
    metadata = directory / f"{prefix}_metadata.json"
    _write(metadata, json.dumps(result.metadata(), indent=2, allow_nan=False) + "\n")
    written.append(metadata)

    if result.validation is not None:
        val = directory / f"{prefix}_validation.csv"
        result.validation.groups.to_csv(val, index=False)
        written.append(val)
        lift = directory / f"{prefix}_lift.csv"
        result.validation.lift.to_csv(lift, index=False)
        written.append(lift)

    # A repeated export must not leave optional tables from an older run.
    obsolete = []
    if result.sobol.S2 is None:
        obsolete.extend(("s2.csv", "s2_matrix.csv"))
    if result.validation is None:
        obsolete.extend(("validation.csv", "lift.csv"))
    for suffix in obsolete:
        (directory / f"{prefix}_{suffix}").unlink(missing_ok=True)

    return written


# ----------------------------------------------------------------------- LaTeX
def to_latex(result, path=None, caption=None, label=None) -> str:
    """Main results table in the layout of KES 2026, Tables 2-4."""
    caption = _latex_caption(
        caption, "Weights and Sobol' indices with the Sensitivity Discrepancy Report."
    )
    label = label or "tab:sobol_indices"
    views = result.views
    s = result.sobol
    extras = [r"$ST - S1$", r"$S1_{\mathrm{conf}}$", r"$ST_{\mathrm{conf}}$"]

    cols = "|l|" + "c|" * (len(views) + len(extras))
    header = " & ".join([r"\textbf{Criterion}", *(v.label for v in views), *extras]) + r" \\"

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\hline",
        header,
        r"\hline",
    ]
    for i, name in enumerate(result.criteria_names):
        row = [
            _latex_escape(name),
            *(_fmt(v.values[i]) for v in views),
            _fmt(s.interaction[i]),
            _fmt(s.S1_conf[i]),
            _fmt(s.ST_conf[i]),
        ]
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\hline")
    sums = [r"$\sum$", *(_fmt(v.values.sum()) for v in views), _fmt(s.interaction.sum()), "", ""]
    lines.append(" & ".join(sums) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]

    text = "\n".join(lines)
    if path is not None:
        _write(path, text)
    return text


def s2_to_latex(result, path=None, top: int = 10, caption=None, label=None) -> str:
    """Top pairwise interactions in the layout of the article's S2 table."""
    caption = _latex_caption(caption, f"Top {top} second-order Sobol' interaction indices ($S2$).")
    label = label or "tab:sobol_s2"
    pairs = result.s2_table().head(top)
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{|l|l|c|c|}",
        r"\hline",
        r"\textbf{Criterion $i$} & \textbf{Criterion $j$} & $S2$ & $S2_{\mathrm{conf}}$ \\",
        r"\hline",
    ]
    for _, row in pairs.iterrows():
        lines.append(
            f"{_latex_escape(row['criterion_i'])} & {_latex_escape(row['criterion_j'])} & "
            f"{_fmt(row['S2'])} & {_fmt(row['S2_conf'])} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    text = "\n".join(lines)
    if path is not None:
        _write(path, text)
    return text


def comparison_to_latex(comparison, path=None, caption=None, label=None) -> str:
    """Cross-configuration summary in the layout of KES 2026, Table 5."""
    caption = _latex_caption(caption, "Comparative summary across configurations.")
    label = label or "tab:comparison"
    df = comparison.table()
    labels = comparison.labels()
    cols = "|l|" + "c|" * len(df.columns)
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\hline",
        r"\textbf{Metric} & "
        + " & ".join(rf"\textbf{{{_latex_escape(c)}}}" for c in df.columns)
        + r" \\",
        r"\hline",
    ]
    for metric in df.index:
        row = [labels.get(metric) or _latex_escape(metric)] + [_fmt(v) for v in df.loc[metric]]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    text = "\n".join(lines)
    if path is not None:
        _write(path, text)
    return text


# ------------------------------------------------------------------------ HTML
_HTML_CSS = """
*, *::before, *::after { box-sizing: border-box; }
body {
  color: #1f2328; background: #ffffff; max-width: 960px; margin: 2.25rem auto;
  padding: 0 1.25rem 3rem; font: 15px/1.55 system-ui, -apple-system, BlinkMacSystemFont,
  "Segoe UI", Roboto, sans-serif; -webkit-font-smoothing: antialiased;
}
header { border-bottom: 2px solid #1f2328; padding-bottom: 0.9rem; margin-bottom: 1.5rem; }
h1 { margin: 0 0 0.35rem; font-size: 1.65rem; font-weight: 650; letter-spacing: -0.015em; }
.subtitle { margin: 0; color: #57606a; font-size: 0.9rem; }
h2 {
  margin: 2.25rem 0 0.65rem; padding-bottom: 0.3rem; font-size: 1.12rem; font-weight: 600;
  border-bottom: 1px solid #d8dee4; letter-spacing: -0.01em;
}
p { margin: 0.4rem 0 0.85rem; }
.note { color: #57606a; font-size: 0.88rem; }
.kpi-strip {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 0.75rem 1.25rem; padding: 0.85rem 0; margin: 0 0 1.25rem;
  border-bottom: 1px solid #d8dee4;
}
.kpi-label { font-size: 0.8rem; color: #57606a; }
.kpi-value {
  font-size: 1.15rem; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 0.1rem;
}
.table-wrap { width: 100%; overflow-x: auto; margin: 0.75rem 0 1.1rem; }
table {
  border-collapse: collapse; width: 100%; font-size: 0.875rem;
  font-variant-numeric: tabular-nums;
}
thead th {
  border-top: 1.5px solid #1f2328; border-bottom: 1px solid #1f2328;
  padding: 0.45rem 0.6rem; text-align: right; font-weight: 600;
  background: transparent; white-space: nowrap;
}
tbody td {
  border-bottom: 1px solid #eaeef2; padding: 0.45rem 0.6rem; text-align: right;
  vertical-align: top;
}
tbody tr:last-child td { border-bottom: 1.5px solid #1f2328; }
td.text-left, th.text-left { text-align: left; }
.summary-table { max-width: 560px; }
.summary-table td:first-child { color: #57606a; }
.cat {
  display: inline-block; white-space: nowrap; padding: 0.14rem 0.5rem;
  border-radius: 3px; font-size: 0.8rem; font-weight: 500; color: #1f2328;
}
figure {
  margin: 1.25rem 0 1.75rem; padding: 0.85rem; border: 1px solid #e5e7eb;
  background: #ffffff;
}
figure img { display: block; max-width: 100%; height: auto; margin: 0 auto; }
figcaption {
  margin-top: 0.65rem; font-size: 0.84rem; color: #57606a; line-height: 1.45;
}
figcaption strong { color: #1f2328; font-weight: 600; }
.dim { color: #57606a; font-size: 0.85rem; }
details { margin: 1.25rem 0; border-top: 1px solid #eaeef2; padding-top: 0.75rem; }
summary { cursor: pointer; font-weight: 500; color: #57606a; font-size: 0.9rem; }
pre {
  white-space: pre-wrap; overflow-wrap: anywhere; background: #f6f8fa;
  border: 1px solid #e5e7eb; padding: 0.9rem 1rem; margin-top: 0.65rem;
  font: 12.5px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
footer {
  margin-top: 2.5rem; padding-top: 0.75rem; border-top: 1px solid #eaeef2;
  color: #57606a; font-size: 0.82rem;
}
@media print {
  body { max-width: none; margin: 0; padding: 0; font-size: 10.5pt; }
  figure, table { break-inside: avoid; }
  details { display: none; }
}
"""

_MAIN_HEADERS = {
    "Criterion": "Criterion",
    "w": "w",
    "w_loc": "w<sub>loc</sub>",
    "S1": "S1",
    "ST": "ST",
    "ST_minus_S1": "ST &minus; S1",
    "S1_conf": "S1 conf",
    "ST_conf": "ST conf",
    "Rank_w": "Rank w",
    "Rank_w_loc": "Rank w<sub>loc</sub>",
    "Rank_S1": "Rank S1",
    "Rank_ST": "Rank ST",
    "Category": "Category",
}

_SUMMARY_LABELS = {
    "r2_fit": "R&sup2; (fit)",
    "r2_samples": "R&sup2; (uniform sample)",
    "sum_S1": "&Sigma; S1",
    "sum_ST": "&Sigma; ST",
    "sum_interaction": "&Sigma; (ST &minus; S1)",
    "rho_w_S1": "&rho;(w, S1)",
    "rho_w_ST": "&rho;(w, ST)",
    "rho_S1_ST": "&rho;(S1, ST)",
    "rho_w_wloc": "&rho;(w, w<sub>loc</sub>)",
    "n_samples": "Base samples (N)",
    "n_evaluations": "Model evaluations",
    "n_r2_samples": "R&sup2; sample size",
    "sampler": "Sampler",
    "num_resamples": "Bootstrap resamples",
    "conf_level": "Confidence level",
    "weights_source": "Weight source",
    "seed": "Seed",
    "local_percent_step": "Local sweep step",
}

_FIGURE_CAPTIONS = {
    "Indices": "Criterion weights (w) and Sobol' indices (S1, ST) with bootstrap confidence half-widths.",
    "Interactions": "Pairwise second-order Sobol' interactions (S2); asterisks mark pairs clearing both significance thresholds.",
    "Rankings": "Criterion ranking across importance views (1 = most important).",
    "Decision surface": "Two-dimensional slice of the scoring surface with grid lines and Expected Solution Points.",
    "Score distributions": "Distribution of model scores across observed label groups.",
}


def _fmt_rank(value) -> str:
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return "n/a"
    rounded = round(float(value))
    if abs(float(value) - rounded) < 1e-9:
        return str(int(rounded))
    return f"{float(value):.1f}"


def _render_html_table(
    headers: list[str],
    rows: list[list[str]],
    *,
    left_cols: set[int] | None = None,
    raw_headers: bool = False,
    raw_cells: set[int] | None = None,
    table_class: str = "",
) -> str:
    if left_cols is None:
        left_cols = {0}
    raw_cells = raw_cells or set()
    cls = f' class="{table_class}"' if table_class else ""
    out = [f'<div class="table-wrap"><table{cls}><thead><tr>']
    for idx, heading in enumerate(headers):
        th_cls = ' class="text-left"' if idx in left_cols else ""
        text = heading if raw_headers else html.escape(str(heading))
        out.append(f"<th{th_cls}>{text}</th>")
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>")
        for idx, cell in enumerate(row):
            td_cls = ' class="text-left"' if idx in left_cols else ""
            text = cell if idx in raw_cells else html.escape(str(cell))
            out.append(f"<td{td_cls}>{text}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def _category_badge(category) -> str:
    return (
        f"<span class='cat' style='background:{category.color}'>"
        f"{html.escape(category.label)}</span>"
    )


def _plot_surface(result, ax=None):
    from . import plots

    return plots.plot_surface(result, result.adapter, ax=ax)


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def to_html(
    result,
    path,
    title: str = "Sensitivity Discrepancy Report",
    include_plots: bool = True,
) -> Path:
    """Standalone HTML report: summary, diagnosis, tables, figures and metadata."""
    from .diagnosis import CONFIRMED_TRANSPARENCY

    metadata = result.metadata()
    summary = result.summary()
    sobol = result.sobol

    model_info = metadata.get("model")
    model_class = (
        (model_info.get("class") or "").rsplit(".", 1)[-1] if isinstance(model_info, dict) else ""
    )
    subtitle_bits = []
    if model_class:
        subtitle_bits.append(model_class)
    subtitle_bits.append(f"{len(result.criteria_names)} criteria")
    subtitle_bits.append(
        f"N = {sobol.n_samples:,} ({sobol.n_evaluations:,} evaluations, {sobol.sampler})"
    )
    subtitle_bits.append(f"weights: {result.weights_source}")

    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{html.escape(title)}</title>",
        f"<style>{_HTML_CSS}</style></head><body>",
        "<header>",
        f"<h1>{html.escape(title)}</h1>",
        f"<p class='subtitle'>{html.escape(' · '.join(subtitle_bits))}</p>",
        "</header>",
    ]

    metadata_json = json.dumps(metadata, indent=2, allow_nan=False)
    # Escape markup characters while keeping valid JSON inside the script element.
    embedded_json = (
        metadata_json.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    parts.append(f'<script type="application/json" id="gcisens-metadata">{embedded_json}</script>')

    flagged = sum(d.category != CONFIRMED_TRANSPARENCY for d in result.diagnoses)
    kpis = [
        ("Flagged criteria", f"{flagged} / {len(result.diagnoses)}"),
        ("R&sup2; (fit)" if result.r2_fit is not None else "R&sup2; (sample)", _fmt(result.r2)),
        ("&Sigma; S1", _fmt(summary["sum_S1"])),
        ("&Sigma; ST", _fmt(summary["sum_ST"])),
        ("&Sigma; (ST &minus; S1)", _fmt(summary["sum_interaction"])),
        ("&rho;(w, S1)", _fmt(summary["rho_w_S1"])),
    ]
    parts.append("<div class='kpi-strip'>")
    for label, value in kpis:
        parts.append(
            f"<div><div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{html.escape(value)}</div></div>"
        )
    parts.append("</div>")

    parts.append("<h2>Discrepancy diagnosis</h2>")
    parts.append(
        "<p class='note'>Categories use the selected thresholds. Confirmed transparency means "
        "no discrepancy was detected by these rules; it is not proof of transparency. "
        "The category rules do not use the Sobol confidence intervals.</p>"
    )
    diag_rows = [[d.criterion, _category_badge(d.category), d.detail] for d in result.diagnoses]
    parts.append(
        _render_html_table(
            ["Criterion", "Category", "Detail"],
            diag_rows,
            left_cols={0, 1, 2},
            raw_cells={1},
        )
    )

    parts.append("<h2>Weights and Sobol' indices</h2>")
    parts.append("<p class='note'>Weight source: " + html.escape(result.weights_source) + ".</p>")
    main_df = result.table().drop(columns=["Category"], errors="ignore")
    main_headers = [_MAIN_HEADERS.get(col, html.escape(str(col))) for col in main_df.columns]
    main_rows = []
    for _, row in main_df.iterrows():
        formatted_row = []
        for col in main_df.columns:
            val = row[col]
            if col.startswith("Rank_"):
                formatted_row.append(_fmt_rank(val))
            elif isinstance(val, (float, np.floating)):
                formatted_row.append(_fmt(val))
            else:
                formatted_row.append(str(val))
        main_rows.append(formatted_row)
    parts.append(
        _render_html_table(
            main_headers,
            main_rows,
            left_cols={0},
            raw_headers=True,
        )
    )

    if include_plots:
        # A plot failure does not stop report generation.
        try:
            import matplotlib.pyplot as plt

            from . import plots

            sections = [("Indices", plots.plot_indices)]
            if sobol.S2 is not None:
                sections.append(("Interactions", plots.plot_s2_heatmap))
            sections.append(("Rankings", plots.plot_rankings))
            if result.adapter is not None:  # the surface scores new points
                sections.append(("Decision surface", _plot_surface))
            if result.validation is not None:
                sections.append(("Score distributions", plots.plot_validation))
            parts.append("<h2>Figures</h2>")
            for fig_num, (name, fn) in enumerate(sections, 1):
                ax = fn(result)
                fig = (ax if not isinstance(ax, np.ndarray) else ax.ravel()[0]).figure
                caption = _FIGURE_CAPTIONS.get(name, name)
                parts.append(
                    "<figure>"
                    f"<img alt='{name}' src='data:image/png;base64,{_fig_to_base64(fig)}'>"
                    f"<figcaption><strong>Figure {fig_num}.</strong> {html.escape(caption)}</figcaption>"
                    "</figure>"
                )
                plt.close(fig)
            if result.adapter is None:
                parts.append("<p class='dim'>Decision surface omitted: no model attached.</p>")
        except Exception as exc:  # noqa: BLE001 - the report must not fail on plotting
            warnings.warn(f"Plots skipped: {exc!r}", UserWarning, stacklevel=2)
            parts.append(f"<p class='dim'>Plots skipped: {html.escape(str(exc))}</p>")

    if sobol.S2 is not None:
        s2_df = result.s2_table()
        n_sig = int(s2_df["significant"].sum())
        parts.append("<h2>Top pairwise interactions (S2)</h2>")
        if n_sig == 0:
            parts.append(
                "<p class='note'>No pairwise interaction cleared both significance thresholds "
                f"(|S2| &gt; {result.thresholds.s2_significance_factor:g} &times; S2<sub>conf</sub> "
                f"and |S2| &gt; {result.thresholds.s2_min_abs:g}).</p>"
            )
        s2_rows = [
            [
                str(r["criterion_i"]),
                str(r["criterion_j"]),
                _fmt(r["S2"]),
                _fmt(r["S2_conf"]),
                "Yes" if bool(r["significant"]) else "No",
            ]
            for _, r in s2_df.head(10).iterrows()
        ]
        parts.append(
            _render_html_table(
                ["Criterion i", "Criterion j", "S2", "S2 conf", "Significant"],
                s2_rows,
                left_cols={0, 1},
            )
        )

    if result.validation is not None:
        parts.append("<h2>Validation</h2>")
        grp_rows = [
            [
                str(r["group"]),
                str(int(r["n"])),
                _fmt(r["mean_score"]),
                _fmt(r["median_score"]),
                _fmt(r["std_score"]),
            ]
            for _, r in result.validation.groups.iterrows()
        ]
        parts.append(
            _render_html_table(["Group", "n", "Mean", "Median", "SD"], grp_rows, left_cols={0})
        )
        lift_rows = [
            [
                str(int(r["k"])),
                str(int(r["positives_in_top_k"])),
                _fmt(r["rate"]),
                _fmt(r["base_rate"]),
                f"{r['lift']:.2f}×" if np.isfinite(r["lift"]) else "n/a",
            ]
            for _, r in result.validation.lift.iterrows()
        ]
        parts.append(
            _render_html_table(
                ["Top k", "Positives", "Rate", "Base rate", "Lift"], lift_rows, left_cols=set()
            )
        )

    parts.append("<h2>Configuration summary</h2>")
    summary_rows = []
    for key, value in summary.items():
        label = _SUMMARY_LABELS.get(str(key), html.escape(str(key)))
        if isinstance(value, (float, np.floating)):
            shown = _fmt(value)
        elif value is None:
            shown = "n/a"
        else:
            shown = str(value)
        summary_rows.append([label, shown])
    parts.append(
        _render_html_table(
            ["Metric / setting", "Value"],
            summary_rows,
            left_cols={0},
            raw_cells={0},
            table_class="summary-table",
        )
    )
    parts.append(
        "<details><summary>Run configuration (JSON)</summary><pre>"
        + html.escape(metadata_json)
        + "</pre></details>"
    )

    versions = metadata.get("versions")
    pkg_version = versions.get("gcisens") if isinstance(versions, dict) else None
    ver_note = f" {pkg_version}" if pkg_version else ""
    parts.append(f"<footer>Generated by gcisens{html.escape(ver_note)}.</footer></body></html>")
    return _write(path, "\n".join(parts))
