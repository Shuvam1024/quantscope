"""Self-contained interactive HTML report (no external assets or network access)."""

from __future__ import annotations

import base64
import html
import json
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from . import __version__, viz
from .profiler import ProfileResult
from .solver import MixedPrecisionPolicy

FIGURE_TITLES = {
    "layer_sensitivity_heatmap": "Per-layer sensitivity",
    "outlier_kurtosis_spectrum": "Activation outliers",
    "pareto_frontier": "Pareto frontier",
    "error_propagation": "Error propagation",
}


def generate_figures(
    profile: ProfileResult,
    out_dir: str | Path,
    benchmark: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Render every figure that the available data supports into ``out_dir``."""
    out = Path(out_dir)
    figs: dict[str, Path] = {}
    if profile.isolation:
        figs["layer_sensitivity_heatmap"] = out / "layer_sensitivity_heatmap.png"
        viz.plot_sensitivity_heatmap(profile, figs["layer_sensitivity_heatmap"])
    sweep = benchmark.get("smoothquant_sweep") if benchmark else None
    figs["outlier_kurtosis_spectrum"] = out / "outlier_kurtosis_spectrum.png"
    viz.plot_outlier_spectrum(profile, figs["outlier_kurtosis_spectrum"], sweep=sweep)
    if benchmark is not None and benchmark.get("frontier"):
        measured, predicted, uniform = viz.benchmark_curves(benchmark)
        figs["pareto_frontier"] = out / "pareto_frontier.png"
        viz.plot_pareto_frontier(
            measured,
            uniform,
            figs["pareto_frontier"],
            predicted=predicted,
            title=f"{profile.model_name}: uniform PTQ vs. QuantScope mixed precision",
        )
    if profile.cumulative:
        figs["error_propagation"] = out / "error_propagation.png"
        viz.plot_error_propagation(profile, figs["error_propagation"])
    return figs


def _fmt(value: float | None, digits: int = 1) -> str:
    if value is None or value != value:  # NaN
        return "-"
    if abs(value) >= 1e4:
        return f"{value:.2e}"
    return f"{value:.{digits}f}"


def _dl(element: str, filename: str, mime: str) -> str:
    return f"download('{element}','{filename}','{mime}')"


def _card(title: str, value: str, note: str = "", tone: str = "") -> str:
    return (
        f'<div class="card {tone}"><div class="card-title">{html.escape(title)}</div>'
        f'<div class="card-value">{html.escape(value)}</div>'
        f'<div class="card-note">{html.escape(note)}</div></div>'
    )


def _tone(db: Any) -> str:
    if db is None:
        return ""
    return "good" if db >= 30 else "warn" if db >= 15 else "bad"


def _img(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{html.escape(path.stem)}" src="data:image/png;base64,{data}">'


def _layer_table(
    profile: ProfileResult, policy: MixedPrecisionPolicy | None, configs: Sequence[str]
) -> str:
    head = [
        ("#", "num"),
        ("layer", "str"),
        ("type", "str"),
        ("params", "num"),
        ("norm-fed", "str"),
        ("act kurtosis", "num"),
        ("channel ratio", "num"),
        ("weight range util", "num"),
    ]
    head += [(f"iso SQNR {c}", "num") for c in configs]
    head += [(f"local SQNR {c}", "num") for c in configs[:2]]
    if policy is not None:
        head.append(("policy", "str"))
    ths = "".join(
        f'<th data-type="{t}" title="click to sort">{html.escape(h)}</th>' for h, t in head
    )
    rows = []
    for s in profile.layers:
        cells = [
            str(s.exec_index),
            f"<code>{html.escape(s.name)}</code>",
            html.escape(s.kind),
            f"{s.n_params:,}",
            "yes" if s.norm_fed else "",
            _fmt(s.act_kurtosis),
            _fmt(s.act_channel_ratio),
            _fmt(s.weight_range_util, 2),
        ]
        for c in configs:
            v = profile.isolation[c][s.name].sqnr
            cells.append(f'<span class="pill {_tone(v)}">{_fmt(v)}</span>')
        for c in configs[:2]:
            cells.append(_fmt(profile.local[c][s.name].sqnr))
        if policy is not None:
            lp = policy.layers.get(s.name)
            cells.append(html.escape(lp.config if lp else "FP32"))
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return (
        f'<table id="layers"><thead><tr>{ths}</tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>"
    )


def _targets_table(targets: Sequence[Mapping[str, Any]]) -> str:
    rows = []
    for t in targets:
        m = t["measured"]
        counts = ", ".join(f"{k}x{v}" for k, v in sorted(t["counts"].items()))
        rows.append(
            "<tr>"
            f"<td>{_fmt(t['compression_ratio'], 2)}x</td><td>{_fmt(t['avg_bits'], 2)}</td>"
            f"<td>{html.escape(t['options'])}</td><td>{html.escape(t['method'])}</td>"
            f"<td>{_fmt(t['predicted_sqnr'])}</td>"
            f'<td><span class="pill {_tone(m["sqnr"])}">{_fmt(m["sqnr"])}</span></td>'
            f"<td>{_fmt(m['cosine'], 4)}</td>"
            f"<td>{_fmt(None if m['top1'] is None else 100 * m['top1'])}</td>"
            f"<td>{_fmt(100 * t['high_precision_param_frac'])}%</td>"
            f"<td><small>{html.escape(counts)}</small></td></tr>"
        )
    return (
        '<table id="targets"><thead><tr>'
        "<th>compression</th><th>avg bits</th><th>options</th><th>solver</th>"
        "<th>predicted SQNR</th><th>measured SQNR</th><th>cosine</th><th>top-1 agree %</th>"
        "<th>weights at &ge;8 bit</th><th>assignment</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _asset(name: str) -> str:
    return resources.files("quantscope").joinpath("assets", name).read_text(encoding="utf-8")


def build_report(
    profile: ProfileResult,
    path: str | Path,
    figures: Mapping[str, Path] | None = None,
    policy: MixedPrecisionPolicy | None = None,
    targets: Sequence[Mapping[str, Any]] | None = None,
    title: str | None = None,
    table_configs: Sequence[str] = ("W8A8", "W8A8+SQ0.5", "W6A8", "W4A8"),
) -> Path:
    """Write a single-file HTML report with cards, figures, a sortable table and the policy."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    configs = [c for c in table_configs if c in profile.isolation] or list(profile.isolation)[:4]
    uni = profile.uniform
    cards = [
        _card("Quantizable layers", str(len(profile.layers)), "Linear / Conv1d / Conv2d"),
        _card("Weight parameters", f"{profile.total_params:,}", "in quantizable layers"),
    ]
    for label in ("W8A8", "W4A8"):
        if label in uni:
            db = uni[label].sqnr
            note = "model-output SQNR"
            cards.append(_card(f"Uniform {label}", f"{_fmt(db)} dB", note, _tone(db)))
    if policy is not None:
        meta = policy.metadata
        pdb = meta.get("measured_output_sqnr_db", meta.get("predicted_output_sqnr_db"))
        ratio = meta.get("compression_ratio_vs_fp32")
        cards.append(
            _card(
                "QuantScope policy",
                f"{_fmt(pdb)} dB",
                f"{_fmt(ratio, 2)}x smaller than FP32" if ratio else "",
                _tone(pdb),
            )
        )
    if configs and profile.isolation:
        worst = profile.most_sensitive(configs[-1], k=1)
        if worst:
            name, wdb = worst[0]
            note = f"{_fmt(wdb)} dB alone at {configs[-1]}"
            cards.append(_card("Most sensitive layer", name, note))

    fig_html = ""
    for key, fpath in (figures or {}).items():
        if Path(fpath).exists():
            fig_html += (
                f"<figure>{_img(Path(fpath))}"
                f"<figcaption>{html.escape(FIGURE_TITLES.get(key, key))}</figcaption></figure>"
            )

    policy_html = ""
    if policy is not None:
        pjson = json.dumps(policy.to_dict(), indent=2)
        pyaml = yaml.safe_dump(policy.to_dict(), sort_keys=False)
        dl_json = _dl("policy-json", "quantscope_policy.json", "application/json")
        dl_yaml = _dl("policy-yaml", "quantscope_policy.yaml", "text/yaml")
        policy_html = (
            "<h2>Mixed-precision policy</h2>"
            "<p>Deployable per-layer precision. Load it with "
            "<code>MixedPrecisionPolicy.load()</code> or "
            "<code>quantscope compare --policy</code>.</p>"
            f'<button onclick="{dl_json}">'
            "Download JSON</button>"
            f'<button onclick="{dl_yaml}">'
            "Download YAML</button>"
            f'<pre id="policy-yaml">{html.escape(pyaml)}</pre>'
            f'<script type="application/json" id="policy-json">{html.escape(pjson)}</script>'
        )

    targets_html = ""
    if targets:
        targets_html = (
            "<h2>Solved budgets (verified end-to-end)</h2>"
            f'<div class="table-wrap">{_targets_table(targets)}</div>'
        )

    description = profile.extra.get("description", "")
    page_title = title or f"quantscope report: {profile.model_name}"
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(page_title)}</title><style>{_asset("report.css")}</style></head>
<body><header><h1>{html.escape(page_title)}</h1>
<p>{html.escape(description)}</p></header><main>
<section class="cards">{"".join(cards)}</section>
{targets_html}
<h2>Figures</h2>{fig_html or "<p>No figures were generated.</p>"}
<h2>Layers</h2><p>Click a column to sort. <em>iso SQNR</em>: only that layer quantized,
measured at the model output. <em>local SQNR</em>: the layer's own output on its FP32 input.</p>
<div class="table-wrap">{_layer_table(profile, policy, configs)}</div>
{policy_html}
<h2>Glossary</h2><dl class="glossary">
<dt>SQNR</dt><dd>10·log10(signal power / error power). +6 dB is roughly one extra bit.</dd>
<dt>Channel ratio</dt><dd>Largest per-channel |activation| max divided by the median channel.
Large values break per-tensor activation quantization.</dd>
<dt>Weight range util</dt><dd>Mean over output channels of max|W_c| / max|W|. Low values mean
per-tensor weight scales waste most of their levels.</dd>
<dt>SQ&alpha;</dt><dd>SmoothQuant migration of activation range into weights
with strength &alpha;.</dd>
</dl>
<footer>Generated by quantscope {__version__}.</footer>
</main><script>{_asset("report.js")}</script></body></html>"""
    out.write_text(doc, encoding="utf-8")
    return out
