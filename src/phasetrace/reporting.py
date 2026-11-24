from __future__ import annotations

import json

from .config import ROOT
from .validation import research_ready


def generate_report(store):
    ready, reason = research_ready(store)
    out = ROOT / "reports/generated"
    out.mkdir(parents=True, exist_ok=True)
    p = out / "research_report.md"
    if not ready:
        p.write_text(
            f"# PHASETRACE Research Report\n\n## Status\n\n**Research result unavailable:** {reason}\n\nNo experimental conclusion is reported. Collect and validate real Groq benchmark executions first.\n"
        )
        return p
    metrics = store.query(
        "SELECT model_id,metric,value,metadata_json FROM metrics ORDER BY model_id,metric"
    )
    if not metrics:
        p.write_text(
            "# PHASETRACE Research Report\n\n## Status\n\n**Research result unavailable:** no persisted experiment results.\n"
        )
        return p
    lines = [
        "# PHASETRACE Research Report",
        "",
        "## Status",
        "Generated from persisted REAL_GROQ experiment artifacts. No values are fabricated.",
        "",
        "## Results",
    ]
    for r in metrics:
        md = json.loads(r["metadata_json"] or "{}")
        ci = md.get("bootstrap") or {}
        if ci:
            lines.append(
                f"- {r['model_id']} — {r['metric']}: {r['value']:.6f} (95% grouped-bootstrap CI {ci.get('lower', 'N/A')}–{ci.get('upper', 'N/A')}; groups={ci.get('n_groups', 'N/A')})"
            )
        else:
            lines.append(f"- {r['model_id']} — {r['metric']}: {r['value']:.6f}")
    lines += [
        "",
        "## Limitations",
        "These results are predictive associations, not causal claims. Confidence intervals are grouped at the task level where sufficient independent groups permit bootstrap estimation. Unresolved episodes are censored and excluded from binary model fitting.",
    ]
    p.write_text("\n".join(lines))
    return p
