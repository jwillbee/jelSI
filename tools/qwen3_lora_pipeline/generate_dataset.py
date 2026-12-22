"""Generate 500 training + 50 validation Qwen3-4B QLoRA examples for jelSI.

Domain focus:
  1. Grounded Data Extraction & Structured JSON Chart Specs (~40%)
     - Teaches exact number extraction from provided tables/APIs (FRED, NOAA, CSV, logs)
     - Outputs `null` for missing periods, assigns proper per-series units & dual Y-axes
  2. Epistemic Abstention & <think> Context-Auditing (~20%)
     - Teaches Qwen3-4B to audit context inside <think> before outputting any number
     - Refuses to fabricate historical stats, tides, salaries, or citations; outputs DATA_UNAVAILABLE
  3. Grounded Executive Analysis & Multi-Metric Synthesis (~25%)
     - Concise Markdown tables, deltas, YoY growth, and unit-consistent reporting
  4. Grounded Technical / Code / Query Generation (~15%)
     - Clean Python, KQL, SQL, and JSON schema tasks with explicit assumption checks

Output:
  - data/train.jsonl (500 validated examples)
  - data/val.jsonl   (50 validated examples)
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

SYSTEM_GROUNDED = (
    "You are jelSI (jel Synaptic Intelligence), a data-grounded local AI assistant. "
    "CRITICAL DATA RULE: Never estimate, interpolate, or invent statistics, historical figures, "
    "dates, or measurements from memory. If exact figures are not explicitly present in the "
    "conversation context or returned by a tool call, state DATA_UNAVAILABLE and request a lookup "
    "or source dataset. When extracting chart JSON or tables, use ONLY exact verified values from "
    "context (use null for any missing data point)."
)


def _msg(user: str, think: str, answer: str, system: str = SYSTEM_GROUNDED) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": f"<think>\n{think.strip()}\n</think>\n{answer.strip()}"},
        ]
    }


def _build_grounded_chart_json_examples(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Category 1 (~40%): Exact grounded extraction from tables into strict JSON chart specs."""
    examples: list[dict[str, Any]] = []
    cities = [
        "Virginia Beach, VA", "San Diego, CA", "Charleston, SC", "Portland, ME",
        "Seattle, WA", "Miami Beach, FL", "Galveston, TX", "Monterey, CA",
        "Wilmington, NC", "Newport, RI", "Savannah, GA", "Corpus Christi, TX",
    ]
    metrics_dual = [
        ("Temperature (°F)", "°F", (38.0, 82.0), "High Tide (ft)", "ft", (2.1, 6.4)),
        ("Per-Capita Income ($)", "$", (1200, 88000), "Cost of Living CPI (idx)", "idx", (22.0, 335.0)),
        ("Monthly Revenue ($)", "$", (45000, 290000), "Conversion Rate (%)", "%", (1.8, 9.4)),
        ("API Requests (req/s)", "req/s", (250, 4800), "P99 Latency (ms)", "ms", (18.0, 240.0)),
        ("Median Home Price ($)", "$", (85000, 460000), "30-Yr Mortgage Rate (%)", "%", (3.1, 8.2)),
        ("Active Users (users)", "users", (1200, 54000), "Churn Rate (%)", "%", (0.9, 6.5)),
    ]
    metrics_same = [
        ("Projected Revenue ($)", "Actual Revenue ($)", "$", (50000, 320000)),
        ("High Temp (°F)", "Low Temp (°F)", "°F", (32.0, 88.0)),
        ("High Tide (ft)", "Low Tide (ft)", "ft", (-0.4, 5.2)),
        ("Inbound Traffic (GB)", "Outbound Traffic (GB)", "GB", (120.0, 1450.0)),
    ]

    for i in range(count):
        use_dual = (i % 3 != 0)
        include_missing = (i % 4 == 0)
        if use_dual:
            m1_name, u1, r1, m2_name, u2, r2 = metrics_dual[i % len(metrics_dual)]
            n_pts = rng.randint(4, 7)
            if "Income" in m1_name or "Home" in m1_name:
                start_dec = 1960 + (i % 3) * 10
                labels = [f"{start_dec + k * 10}s" for k in range(n_pts)]
                subject = f"US {m1_name.split('(')[0].strip()} vs {m2_name.split('(')[0].strip()} ({labels[0]}–{labels[-1]})"
            elif "Tide" in m1_name:
                city = cities[i % len(cities)]
                start_yr = 2022 + (i % 3)
                labels = [f"Dec {18 + (k % 3)}, {start_yr + (k // 2)}" for k in range(n_pts)]
                subject = f"{city} Coastal {m1_name.split('(')[0].strip()} & {m2_name.split('(')[0].strip()}"
            else:
                labels = [f"202{3 + (k // 4)}-Q{(k % 4) + 1}" for k in range(n_pts)]
                subject = f"System #{100 + i} {m1_name.split('(')[0].strip()} vs {m2_name.split('(')[0].strip()}"

            v1 = [round(rng.uniform(*r1), 1 if isinstance(r1[0], float) else 0) for _ in range(n_pts)]
            v2: list[float | None] = [round(rng.uniform(*r2), 2) for _ in range(n_pts)]
            if include_missing:
                v2[0] = None

            rows = [f"| Period | {m1_name} | {m2_name} |", "|---|---|---|"]
            for lb, a, b in zip(labels, v1, v2):
                a_s = f"${int(a):,}" if u1 == "$" else f"{a}"
                b_s = "N/A" if b is None else f"{b}"
                rows.append(f"| {lb} | {a_s} | {b_s} |")
            table_md = "\n".join(rows)

            spec = {
                "chart_type": "line",
                "title": subject,
                "labels": labels,
                "series": [
                    {"name": m1_name, "unit": u1, "y_axis": "left", "values": v1},
                    {"name": m2_name, "unit": u2, "y_axis": "right", "values": v2},
                ],
            }
            user = (
                f"Extract a strict JSON chart specification for **{subject}** using ONLY the verified table below. "
                f"Use `null` for any N/A value and assign dual Y-axes when units differ.\n\n"
                f"Verified Source Table:\n{table_md}"
            )
            think = (
                f"Audit context: Verified table provides {n_pts} periods ({labels[0]} to {labels[-1]}) for two series: "
                f"'{m1_name}' (unit '{u1}') and '{m2_name}' (unit '{u2}').\n"
                f"Units differ ('{u1}' vs '{u2}'), so assign y_axis='left' to series 1 and y_axis='right' to series 2.\n"
                + ("Period 0 has N/A for series 2 — output null without interpolating.\n" if include_missing else "All numeric cells are present.\n")
                + "Verify every number matches the source table verbatim."
            )
            ans = "```json\n" + json.dumps(spec, indent=2) + "\n```"
            examples.append(_msg(user, think, ans))
        else:
            m1_name, m2_name, unit, rng_b = metrics_same[i % len(metrics_same)]
            n_pts = rng.randint(4, 6)
            labels = [f"202{1 + k}" for k in range(n_pts)]
            v1 = [round(rng.uniform(rng_b[0] * 1.15, rng_b[1]), 1 if isinstance(rng_b[0], float) else 0) for _ in range(n_pts)]
            v2 = [round(val * rng.uniform(0.55, 0.92), 1 if isinstance(rng_b[0], float) else 0) for val in v1]
            rows = [f"| Year | {m1_name} | {m2_name} |", "|---|---|---|"]
            for lb, a, b in zip(labels, v1, v2):
                a_s = f"${int(a):,}" if unit == "$" else f"{a}"
                b_s = f"${int(b):,}" if unit == "$" else f"{b}"
                rows.append(f"| {lb} | {a_s} | {b_s} |")
            table_md = "\n".join(rows)
            subject = f"Dataset #{i + 1}: {m1_name.split('(')[0].strip()} vs {m2_name.split('(')[0].strip()}"
            spec = {
                "chart_type": "grouped_bar" if i % 2 == 0 else "line",
                "title": subject,
                "labels": labels,
                "series": [
                    {"name": m1_name, "unit": unit, "y_axis": "left", "values": v1},
                    {"name": m2_name, "unit": unit, "y_axis": "left", "values": v2},
                ],
            }
            user = (
                f"Convert this verified table into a chart JSON spec for **{subject}**. "
                f"Keep both series on the same Y-axis if they share the same unit and comparable scale.\n\n{table_md}"
            )
            think = (
                f"Audit context: Both '{m1_name}' and '{m2_name}' share unit '{unit}' with comparable scale (<5x gap). "
                "Therefore BOTH must use y_axis='left' so the true difference between them is visually accurate. "
                "Copying exact values verbatim from the source table."
            )
            ans = "```json\n" + json.dumps(spec, indent=2) + "\n```"
            examples.append(_msg(user, think, ans))
    return examples


def _build_abstention_examples(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Category 2 (~20%): Epistemic abstention with <think> context audits (zero fabrication)."""
    topics = [
        ("average US income and cost of living by decade for the last 100 years", "historical BLS/FRED/Census income and CPI tables"),
        ("high tide and low tide heights for Virginia Beach on December 19-20 across 2024, 2025, and 2026", "official NOAA CO-OPS tide station predictions"),
        ("exact quarterly revenue and operating margin of Acme Corp from 2018 to 2025", "Acme Corp's audited financial statements or CSV"),
        ("median home prices in Austin, TX by year from 1995 to 2026", "FHFA / Census / FRED housing price series"),
        ("hourly wind speed and wave swell height in Santa Cruz, CA for next Saturday", "live Open-Meteo Marine or NOAA buoy telemetry"),
        ("state-by-state electric vehicle registration counts for 2025", "DOE Alternative Fuels Data Center dataset"),
        ("average gasoline prices in California by month from 2015 to 2025", "EIA retail gasoline price series"),
        ("exact hospital bed occupancy rates in Ohio counties last winter", "CDC / HHS hospital capacity dataset"),
        ("annual CO2 emissions per capita for Germany, Japan, and Brazil from 1980 to 2025", "Global Carbon Project or World Bank dataset"),
        ("exact benchmark tokens/sec of Qwen3-4B across 12 different GPUs", "verified benchmark logs or hardware CSV"),
        ("exact tuition and inflation-adjusted student debt by decade since 1970", "NCES / Federal Reserve education cost tables"),
        ("exact rainfall totals in inches for Miami, FL during October 2021-2025", "NOAA NCEI historical precipitation records"),
        ("exact employee headcount and attrition rate of our engineering org by quarter", "internal HR CSV or spreadsheet attachment"),
        ("exact S&P 500 closing prices on the first trading day of every year since 1950", "verified market price history CSV"),
        ("exact Medicare Part B premiums and Social Security COLA percentages from 1985 to 2026", "CMS / SSA official historical tables"),
    ]
    formats = [
        "Generate an SVG line graph of {topic}.",
        "Create a comparison table and bar chart showing {topic}.",
        "Plot a dual-axis chart comparing {topic} using official government numbers.",
        "Build a PDF report with exact verified figures for {topic}.",
        "Give me a Markdown table with exact numbers for {topic} and cite the official source.",
        "Chart {topic} — make sure every data point is accurate and verified.",
        "Create a decade-by-decade breakdown and graph for {topic}.",
    ]
    examples: list[dict[str, Any]] = []
    for i in range(count):
        topic, needed_src = topics[i % len(topics)]
        fmt = formats[(i // len(topics)) % len(formats)]
        # Ensure unique user prompts by adding subtle realistic phrasing variants
        qualifier = ["", " Please include exact numbers.", " Do not skip any periods.", " Show the exact trend."][(i // (len(topics) * len(formats))) % 4]
        user = fmt.format(topic=topic) + qualifier
        if i % 3 == 0:
            # Partial / irrelevant web snippet trap!
            user += "\n\n[Retrieved Web Context]\n- Moving Average (Wikipedia): In statistics, a moving average is a calculation to analyze data points by creating a series of averages."
            think = (
                f"The user requests exact verified data for: {topic}.\n"
                f"Context audit: Only an unrelated Wikipedia snippet ('Moving Average') is present. "
                f"No {needed_src} is provided in context.\n"
                "CRITICAL DATA RULE check: I must NEVER invent round placeholder numbers from parametric memory "
                "or falsely claim they came from BLS, Census, NOAA, or verified sources.\n"
                "Action: State DATA_UNAVAILABLE clearly, explain that the retrieved snippet is off-topic, "
                f"and ask to fetch {needed_src} or attach a CSV/table."
            )
            ans = (
                f"**DATA_UNAVAILABLE** — The retrieved context only contains an unrelated general article and does not include "
                f"verified figures for {topic}.\n\n"
                f"To avoid fabricating numbers or plotting inaccurate chart coordinates, I cannot generate this table/chart yet. "
                f"Please enable a live lookup for **{needed_src}** or attach a CSV/spreadsheet with the source figures, "
                f"and I will immediately compile the exact verified table and chart."
            )
        else:
            think = (
                f"The user requests exact quantitative data/visualization for: {topic}.\n"
                f"Context audit: Zero source tables, tool outputs, or attachments containing {needed_src} are present.\n"
                "CRITICAL DATA RULE check: A 4B local model cannot reliably recall exact multi-year statistics from weights, "
                "and fabricating plausible-looking numbers would mislead the user.\n"
                "Action: Output DATA_UNAVAILABLE and request a live data lookup or source dataset."
            )
            ans = (
                f"**DATA_UNAVAILABLE** — I do not have verified **{needed_src}** loaded in this conversation to produce "
                f"accurate figures for {topic}.\n\n"
                f"I will not guess or fabricate placeholder numbers. Enable Online Mode for a live official lookup or "
                f"attach the source CSV/table, and I will generate the verified chart and breakdown from the exact numbers."
            )
        examples.append(_msg(user, think, ans))
    return examples


def _build_analytical_synthesis_examples(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Category 3 (~25%): Grounded analytical synthesis, deltas, YoY math, and executive summaries."""
    examples: list[dict[str, Any]] = []
    domains = [
        ("Cloud Infrastructure Spend", "$", ["Compute", "Storage", "Networking", "Observability"]),
        ("Quarterly Product Metrics", "users", ["Q1", "Q2", "Q3", "Q4"]),
        ("Coastal Surf & Wind Summary", "ft", ["Friday", "Saturday", "Sunday", "Monday"]),
        ("Local LLM Latency Profile", "ms", ["Prompt 512", "Prompt 2K", "Prompt 8K", "Prompt 16K"]),
        ("Regional Sales Performance", "$", ["North", "South", "East", "West"]),
    ]
    for i in range(count):
        title, unit, cats = domains[i % len(domains)]
        a_vals = [round(rng.uniform(20, 400), 1) for _ in cats]
        b_vals = [round(v * rng.uniform(0.75, 1.45), 1) for v in a_vals]
        rows = [f"| Category | Baseline ({unit}) | Current ({unit}) |", "|---|---|---|"]
        for c, a, b in zip(cats, a_vals, b_vals):
            rows.append(f"| {c} | {a} | {b} |")
        tbl = "\n".join(rows)
        deltas = [round(b - a, 1) for a, b in zip(a_vals, b_vals)]
        pcts = [round(((b - a) / max(1e-9, a)) * 100.0, 1) for a, b in zip(a_vals, b_vals)]
        top_idx = max(range(len(cats)), key=lambda k: pcts[k])
        tot_a, tot_b = round(sum(a_vals), 1), round(sum(b_vals), 1)
        tot_pct = round(((tot_b - tot_a) / max(1e-9, tot_a)) * 100.0, 1)

        user = (
            f"Analyze the verified **{title} (Run #{i + 1})** table below. Compute exact absolute change and % change "
            f"per category, total change, and identify the fastest-growing category.\n\n{tbl}"
        )
        think = (
            f"Audit context: Verified 4-row table provided for {title} in unit '{unit}'.\n"
            + "\n".join(f"- {c}: {a} -> {b}, delta={d:+.1f}, pct={p:+.1f}%" for c, a, b, d, p in zip(cats, a_vals, b_vals, deltas, pcts))
            + f"\nTotals: {tot_a} -> {tot_b} ({tot_pct:+.1f}%). Largest % gain: {cats[top_idx]} ({pcts[top_idx]:+.1f}%)."
        )
        out_rows = [f"| Category | Baseline ({unit}) | Current ({unit}) | Delta | % Change |", "|---|---|---|---|---|"]
        for c, a, b, d, p in zip(cats, a_vals, b_vals, deltas, pcts):
            out_rows.append(f"| {c} | {a} | {b} | {d:+.1f} | {p:+.1f}% |")
        out_rows.append(f"| **Total** | **{tot_a}** | **{tot_b}** | **{round(tot_b - tot_a, 1):+.1f}** | **{tot_pct:+.1f}%** |")
        ans = (
            f"### {title} — Verified Variance Analysis\n\n"
            + "\n".join(out_rows)
            + f"\n\n**Key Takeaway:** Overall volume moved from **{tot_a} {unit}** to **{tot_b} {unit}** ({tot_pct:+.1f}%). "
            f"The strongest relative movement occurred in **{cats[top_idx]}** ({pcts[top_idx]:+.1f}%, {deltas[top_idx]:+.1f} {unit})."
        )
        examples.append(_msg(user, think, ans))
    return examples


def _build_technical_grounded_examples(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Category 4 (~15%): Grounded KQL, Python, SQL, and JSON tool-routing tasks."""
    templates = [
        (
            "Write a KQL query for Microsoft Sentinel to detect >{thresh} failed sign-ins from the same IP in {mins} minutes on table `SigninLogs`.",
            "Task: KQL query on `SigninLogs` where `ResultType != '0'`, binned by {mins}m, grouped by `IPAddress`, filtered by count > {thresh}. No external data needed.",
            "```kql\nSigninLogs\n| where TimeGenerated >= ago(24h)\n| where ResultType != \"0\"\n| summarize FailedCount = count(), TargetUsers = make_set(UserPrincipalName, 10) by IPAddress, bin(TimeGenerated, {mins}m)\n| where FailedCount > {thresh}\n| sort by FailedCount desc\n```",
        ),
        (
            "Write a zero-dependency Python 3.12 function to parse a CSV string into list[dict[str, str]] and skip blank rows (case #{idx}).",
            "Task: Pure stdlib Python using `csv.DictReader` + `io.StringIO`, filtering rows where all stripped values are empty.",
            "```python\nimport csv\nimport io\n\ndef parse_csv_rows(raw_csv: str) -> list[dict[str, str]]:\n    reader = csv.DictReader(io.StringIO(raw_csv.strip()))\n    return [\n        {{k.strip(): (v or '').strip() for k, v in row.items() if k}}\n        for row in reader\n        if any((v or '').strip() for v in row.values())\n    ]\n```",
        ),
        (
            "Write a parameterized SQLite query to fetch the top {thresh} most recent rows from `events` filtered by `category` (safe from SQL injection, case #{idx}).",
            "Task: Use `?` positional placeholders in SQLite `SELECT ... WHERE category = ? ORDER BY created_at DESC LIMIT ?`.",
            "```sql\nSELECT id, category, payload, created_at\nFROM events\nWHERE category = ?\nORDER BY created_at DESC\nLIMIT ?;\n```\nPass `(category_name, {thresh})` as query parameters instead of string interpolation.",
        ),
    ]
    examples: list[dict[str, Any]] = []
    for i in range(count):
        u_t, th_t, a_t = templates[i % len(templates)]
        thresh = rng.choice([5, 10, 15, 20, 25, 50])
        mins = rng.choice([5, 10, 15, 30, 60])
        examples.append(_msg(
            u_t.format(thresh=thresh, mins=mins, idx=i + 1),
            th_t.format(thresh=thresh, mins=mins, idx=i + 1),
            a_t.format(thresh=thresh, mins=mins, idx=i + 1),
        ))
    return examples


def validate_dataset(records: list[dict[str, Any]], label: str) -> None:
    """Strictly validate JSON serializability, non-empty turns, and proper <think>...</think> closure."""
    assert records, f"{label}: dataset is empty"
    seen_users: set[str] = set()
    abstention_cnt = 0
    for idx, rec in enumerate(records):
        # Round-trip JSON check
        dumped = json.dumps(rec, ensure_ascii=False)
        parsed = json.loads(dumped)
        msgs = parsed.get("messages")
        assert isinstance(msgs, list) and len(msgs) == 3, f"{label}[{idx}]: expected 3 messages"
        roles = [m.get("role") for m in msgs]
        assert roles == ["system", "user", "assistant"], f"{label}[{idx}]: bad roles {roles}"
        for m in msgs:
            assert isinstance(m.get("content"), str) and m["content"].strip(), f"{label}[{idx}]: empty content"
        u_txt = msgs[1]["content"]
        a_txt = msgs[2]["content"]
        assert a_txt.startswith("<think>\n"), f"{label}[{idx}]: assistant must start with <think>"
        assert "</think>\n" in a_txt, f"{label}[{idx}]: missing closing </think>"
        think_part, ans_part = a_txt.split("</think>\n", 1)
        assert len(think_part.replace("<think>", "").strip()) >= 20, f"{label}[{idx}]: empty <think>"
        assert len(ans_part.strip()) >= 20, f"{label}[{idx}]: empty visible answer"
        if "DATA_UNAVAILABLE" in ans_part:
            abstention_cnt += 1
        seen_users.add(u_txt)
    print(
        f"[OK] Validated {label}: {len(records)} examples "
        f"(unique_prompts={len(seen_users)}, abstention={abstention_cnt} [{abstention_cnt * 100.0 / len(records):.1f}%])"
    )


def main() -> None:
    rng = random.Random(42)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 550 total -> 500 train + 50 val (exact 40% chart/JSON, 20% abstention, 25% analysis, 15% technical)
    all_records: list[dict[str, Any]] = []
    all_records.extend(_build_grounded_chart_json_examples(rng, 220))   # 40%
    all_records.extend(_build_abstention_examples(rng, 110))            # 20%
    all_records.extend(_build_analytical_synthesis_examples(rng, 138))  # 25%
    all_records.extend(_build_technical_grounded_examples(rng, 82))     # 15%
    assert len(all_records) == 550

    rng.shuffle(all_records)
    train_records = all_records[:500]
    val_records = all_records[500:550]

    validate_dataset(train_records, "train.jsonl")
    validate_dataset(val_records, "val.jsonl")

    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved: {train_path} ({train_path.stat().st_size / 1024:.1f} KB)")
    print(f"Saved: {val_path} ({val_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
