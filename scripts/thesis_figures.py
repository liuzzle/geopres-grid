#!/usr/bin/env python
"""Thesis figures and tables from the frozen result tables (thesis plan §3.3, §5).

Reads only `storage/frozen/` (data freeze of 3 Nov 2026, logging §100; pre-freeze runs
added 10 Nov, §111), checks the files against `SHA256SUMS`, applies the row filter that
defines each evaluation set (the README there), and writes into `--out` (default
`storage/thesis/`). The one other input is the query-expansion records behind T14's
cost line (`storage/query_expansions/<hash>/expansions.jsonl`), whose hashes go into
`manifest.json`.

- `tables/T<n>.tex`: booktabs tabulars to `\\input` inside a `table` environment, and
  the unformatted numbers behind each as `T<n>.csv`;
- `figures/F<n>.pdf`: vector, 15 cm wide, sans-serif 9 pt, no titles (the caption is
  the title), plus a PNG preview of each;
- `numbers.tex`: one `\\newcommand` per headline number, and `numbers.csv`, the ledger
  behind it (macro, value, file, filter, aggregation) for `numbers.md`.

Thesis names and orders (plan §5.3) are fixed here once; a code name never reaches a
label. Formats (§5.4): nDCG@10 x 100 with one decimal, retention in percent with one
decimal, differences in pp with a sign, Spearman with three decimals, budgets in bytes.
Random DR methods at fp32 are the seed mean ± std; quantized cells are the default
seed (§3.2). BEIR supplies every effect size; NanoBEIR the 10-seed checks and the
transfer; Impresso the domain check.

    uv run --extra analysis python scripts/thesis_figures.py
    uv run python scripts/thesis_figures.py --no-figures      # tables and numbers only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from geopres_grid import analysis
from geopres_grid.backbones import all_backbones
from geopres_grid.evaluation import TIER_TASKS
from geopres_grid.identity import DEFAULT_DR_SEED

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "storage" / "frozen"
IMPRESSO_DATA = ROOT / "Impresso_IR_test_set_eval_eval_format"

FILES = {
    "nanobeir": "nanobeir_results_restore.csv",
    "beir": "beir_results.csv",
    "impresso": "impresso_collect_results.csv",
    "seeds": "seed_check_results.csv",
    "expanded": "impresso_expanded_results.csv",
    "nonretrieval": "nonretrieval_collect_results.csv",
    "prefreeze": "prefreeze_results.csv",
}
FILTERS = {
    "expanded": "Impresso rows only (3,780 original + 840 expanded, pseudo-document, concat, generation 0); paired on backbone, run_id, base task",
    "nanobeir": "task_type Retrieval; pca_mean in {restore, empty}",
    "beir": "task_type Retrieval (all rows; PCA cells are restore)",
    "impresso": "task starts with Impresso (3,780 rows)",
    "seeds": "tasks of the set; dr_seed empty = default seed 42; PCA cells restore",
    "nonretrieval": "task_type in {STS, Classification, Clustering}; PCA restore; mean over subsets per task, then over tasks; Classification and Clustering against Full / fp16",
    "subtract": "pca_mean subtract (NanoBEIR from nanobeir_results_restore.csv; BEIR = tier2 tasks and Impresso = task starts with Impresso without __qe- from prefreeze_results.csv); default seed",
    "expansion": "task contains __qe- (pseudo-document, 2 generations x concat/replace), paired on backbone, run_id, base task with the original Impresso rows",
}
EXPANSIONS = ROOT / "storage" / "query_expansions"
MAIN_EXPANSION = "65097fce64803627"
"""Generation 0 of the pseudo-document expansion, concatenated to the query: the main
result of 5.8 (T14, K1). Generation 1, the expansion alone and R@5 are the supporting
results (K2; plan 5.8, supervisor 10.11)."""
QE_PRICES = (0.10, 0.50)
"""USD per million input and output tokens of the expansion model, as passed to
`expand_queries.py` (logging §90, §106)."""

# --- Thesis names and orders (plan §5.3) ---------------------------------------------

BACKBONES = {
    "mgte": "mGTE",
    "mdenseon": "mDenseOn",
    "embeddinggemma-2": "EmbeddingGemma-2",
    "harrier-270m": "Harrier-270M",
    "harrier-06b": "Harrier-0.6B",
}
BACKBONE_MACRO = {
    "mgte": "Mgte",
    "mdenseon": "Mdenseon",
    "embeddinggemma-2": "Gemma",
    "harrier-270m": "HarrierSmall",
    "harrier-06b": "HarrierLarge",
}
DR = {
    "none": "Full",
    "truncate": "Truncation",
    "pca": "PCA",
    "pca_ror": "PCA+ROR",
    "random_projection": "RP",
    "random_selection": "RS",
}
DR_LONG = {**DR, "random_projection": "Random projection (RP)", "random_selection": "Random selection (RS)"}
QUANT = {
    "none": "fp32",
    "fp16": "fp16",
    "int8": "int8",
    "equal_count_8": "EC-8",
    "int4": "int4",
    "equal_count_4": "EC-4",
    "int2": "int2",
    "equal_count_2": "EC-2",
    "binary": "binary",
}
QUANT_BY_BITS = list(QUANT)  # fp32, fp16, int8, EC-8, int4, EC-4, int2, EC-2, binary
SETS = {"nanobeir": "NanoBEIR", "beir": "BEIR", "impresso": "Impresso"}
IMPRESSO_TASKS = {
    "ImpressoCrosslingualDE": "DE (EN queries)",
    "ImpressoMultilingualDE": "DE (DE queries)",
    "ImpressoCrosslingualFR": "FR (EN queries)",
    "ImpressoMultilingualFR": "FR (FR queries)",
}
IMPRESSO_FOLDERS = {
    "ImpressoCrosslingualDE": ("crosslingual", "DE"),
    "ImpressoMultilingualDE": ("multilingual", "DE"),
    "ImpressoCrosslingualFR": ("crosslingual", "FR"),
    "ImpressoMultilingualFR": ("multilingual", "FR"),
}
DIMS = (64, 128, 256, 512)
BUDGETS = (8, 16, 32, 64, 128, 256)
RANDOM_METHODS = ("random_projection", "random_selection")
TIE = 0.5
"""Two configurations closer than this (pp, or points of nDCG@10 x 100) are a tie, never
'best' (plan §5.5)."""

REFERENCE: dict[str, tuple[str, int, str]] = {
    "Full / fp16": ("none", 0, "fp16"),
    "Full / int4": ("none", 0, "int4"),
    "Full / EC-2": ("none", 0, "equal_count_2"),
    "Full / binary": ("none", 0, "binary"),
    "PCA-256 / fp32": ("pca", 256, "none"),
    "PCA-128 / EC-4": ("pca", 128, "equal_count_4"),
    "PCA+ROR-256 / EC-2": ("pca_ror", 256, "equal_count_2"),
    "Truncation-128 / fp32": ("truncate", 128, "none"),
}
"""The eight reference configurations (plan §3.3). Fixed once; every 'selected
configurations' figure or table uses exactly these."""

# Okabe-Ito. A backbone keeps its colour everywhere; nothing else is coloured.
COLOURS = {
    "mgte": "#0072B2",
    "mdenseon": "#D55E00",
    "embeddinggemma-2": "#009E73",
    "harrier-270m": "#CC79A7",
    "harrier-06b": "#E69F00",
}
MARKERS = {"none": "*", "truncate": "^", "pca": "s", "pca_ror": "P", "random_projection": "D", "random_selection": "v"}
INK = "#111111"
GRAY = "#8a8a8a"
LIGHT = "#cfcfcf"
WIDE = 15 / 2.54
NARROW = 7.3 / 2.54


def config_name(dr_method: str, target_dim: int, quant_method: str) -> str:
    """`PCA+ROR-256 / EC-2`; at native dimension `Full / EC-2` (plan §5.3)."""
    reduction = "Full" if dr_method == "none" else f"{DR[dr_method]}-{int(target_dim)}"
    return f"{reduction} / {QUANT[quant_method]}"


def ordered_backbones(frame: pd.DataFrame) -> list[str]:
    present = set(frame["backbone"])
    return [key for key in BACKBONES if key in present]


# --- Frozen data ---------------------------------------------------------------------


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_frozen(frozen: Path) -> dict[str, str]:
    """Every file named in SHA256SUMS still hashes the same; returns name -> hash."""
    recorded = {}
    for line in (frozen / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        recorded[name.strip()] = digest.strip()
    for name in FILES.values():
        if name not in recorded:
            raise SystemExit(f"{name} is not in {frozen / 'SHA256SUMS'}")
        actual = sha256(frozen / name)
        if actual != recorded[name]:
            raise SystemExit(f"{name} changed since the freeze: {actual} != {recorded[name]}")
    return {name: recorded[name] for name in FILES.values()}


class Frozen:
    """The frozen tables, read once, with the row filter that defines each set."""

    def __init__(self, frozen: Path) -> None:
        self.frozen = frozen
        self.hashes = check_frozen(frozen)
        self._frames: dict[str, pd.DataFrame] = {}

    def frame(self, name: str) -> pd.DataFrame:
        if name not in self._frames:
            self._frames[name] = analysis.read_results([self.frozen / FILES[name]])
        return self._frames[name]

    def rows(
        self, evaluation_set: str, metric: str | None = None, *, pca_mean: str = "restore", source: str | None = None
    ) -> pd.DataFrame:
        """`analysis.scored_rows` of one evaluation set (retrieval, default seed).

        PCA cells of one `pca_mean` mode. `source` reads the set's tasks from another
        frozen file: the subtracted BEIR and Impresso cells are in `prefreeze`."""
        frame = self.frame(source or evaluation_set)
        if evaluation_set == "impresso":
            frame = frame[frame["task"].str.startswith("Impresso") & ~frame["task"].str.contains("__qe-")].copy()
            frame["task_type"] = "Retrieval"
            frame["main_score_name"] = "ndcg_at_10"
        else:
            frame = frame[frame["task"].isin(TIER_TASKS[{"nanobeir": "tier1", "beir": "tier2"}[evaluation_set]])]
        if metric:
            frame = frame.assign(main_score=frame[metric]).dropna(subset=["main_score"])
        rows = analysis.scored_rows(frame, pca_mean=pca_mean)
        rows = rows[rows["dr_seed"].isna() | (rows["dr_seed"] == DEFAULT_DR_SEED)]
        return rows

    def subtracted_rows(self, evaluation_set: str) -> pd.DataFrame:
        """The set's rows with PCA cells mean-subtracted (T12): NanoBEIR from its own
        file, BEIR and Impresso from the pre-freeze runs."""
        source = "nanobeir" if evaluation_set == "nanobeir" else "prefreeze"
        return self.rows(evaluation_set, pca_mean="subtract", source=source)

    def seed_cells(self, evaluation_set: str) -> pd.DataFrame:
        """One row per (cell, seed) of the seed file for one set: means over tasks."""
        tier = {"nanobeir": "tier1", "beir": "tier2"}[evaluation_set]
        frame = self.frame("seeds")
        frame = frame[frame["task"].isin(TIER_TASKS[tier])]
        rows = analysis.scored_rows(frame, pca_mean="restore")
        rows = rows.assign(dr_seed=rows["dr_seed"].fillna(DEFAULT_DR_SEED).astype(int))
        keys = list(analysis.CELL_KEYS) + ["bits_per_dim", "bytes_per_vector", "compression_factor", "dr_seed"]
        cells = (
            rows.groupby(keys, dropna=False)
            .agg(score=("main_score", "mean"), retention=("retention", "mean"), n_tasks=("task", "nunique"))
            .reset_index()
        )
        full = rows["task"].nunique()
        short = cells[cells["n_tasks"] < full]
        if len(short):
            print(f"warning: {len(short)} seeded {evaluation_set} cells cover fewer than {full} tasks", file=sys.stderr)
        return cells


# --- Formats (plan §5.4) -------------------------------------------------------------


def score(value: float) -> str:
    return f"{value * 100:.1f}"


def percent(value: float) -> str:
    return f"{value * 100:.1f}"


def pp(value: float) -> str:
    """Points, with a sign; `value` is already in points. A value that rounds to zero
    prints as +0.0, never -0.0."""
    return f"{round(value, 1) + 0.0:+.1f}"


def rho(value: float) -> str:
    """Spearman with three decimals (plan §5.4.3): the transfer values sit above 0.99,
    where two would print 1.00, and one rule for every correlation keeps them comparable."""
    return f"{value:.3f}"


def rho_label(value: float) -> str:
    """The same three decimals for a figure label, with a true minus sign."""
    return rho(value).replace("-", "−")


def integer(value: float) -> str:
    return f"{int(round(value)):,}"


def pm(mean: float, std: float) -> str:
    return f"{pp(mean)} $\\pm$ {std:.1f}"


def span(mean: float, low: float, high: float) -> str:
    return f"{pp(mean)} ({pp(low)} to {pp(high)})"


def tex(text: str) -> str:
    for char in ("&", "%", "#", "_"):
        text = text.replace(char, "\\" + char)
    return text


def bold_best(values: Iterable[float], formatted: list[str], *, tie: float = 0.5, higher: bool = True) -> list[str]:
    """Bold the best entry, unless the runner-up is within `tie` (in the formatted unit)."""
    values = np.asarray(list(values), dtype=float)
    if np.isnan(values).all() or len(values) < 2:
        return formatted
    order = np.argsort(-values if higher else values)
    best, second = order[0], order[1]
    if abs(values[best] - values[second]) < tie:
        return formatted
    out = list(formatted)
    out[best] = f"\\textbf{{{out[best]}}}"
    return out


# --- LaTeX ---------------------------------------------------------------------------


def latex_table(
    header: list[str],
    rows: list[list[str]],
    column_format: str,
    *,
    groups: list[tuple[str, int]] | None = None,
    midrule_before: Iterable[int] = (),
    notes: Iterable[str] = (),
) -> str:
    """A booktabs tabular. `groups` is an optional first header line of
    (text, span); `notes` become LaTeX comments at the top (for the caption)."""
    lines = [f"% {note}" for note in notes]
    lines += [f"\\begin{{tabular}}{{{column_format}}}", "\\toprule"]
    if groups:
        cells, rules, column = [], [], 1
        for text, width in groups:
            # An empty group still fills `width` cells, or every later group slides left.
            cells.extend([f"\\multicolumn{{{width}}}{{c}}{{{text}}}"] if text else [""] * width)
            if text:
                rules.append(f"\\cmidrule(lr){{{column}-{column + width - 1}}}")
            column += width
        lines.append(" & ".join(cells) + " \\\\")
        lines.append(" ".join(rules))
    lines.append(" & ".join(header) + " \\\\")
    lines.append("\\midrule")
    breaks = set(midrule_before)
    for index, row in enumerate(rows):
        if index in breaks and index:
            lines.append("\\midrule")
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


class Output:
    def __init__(self, out: Path) -> None:
        self.out = out
        (out / "tables").mkdir(parents=True, exist_ok=True)
        (out / "figures").mkdir(parents=True, exist_ok=True)
        self.written: list[str] = []

    def table(self, name: str, latex: str, data: pd.DataFrame) -> None:
        (self.out / "tables" / f"{name}.tex").write_text(latex)
        data.to_csv(self.out / "tables" / f"{name}.csv", index=not isinstance(data.index, pd.RangeIndex))
        self.written.append(f"tables/{name}.tex")

    def figure(self, name: str, figure) -> None:
        import matplotlib.pyplot as plt

        for suffix in ("pdf", "png"):
            figure.savefig(self.out / "figures" / f"{name}.{suffix}")
        plt.close(figure)
        self.written.append(f"figures/{name}.pdf")


# --- Numbers ledger (plan §5.4.5) ----------------------------------------------------

DIGITS = {str(i): word for i, word in enumerate("Zero One Two Three Four Five Six Seven Eight Nine".split())}


def macro_name(*parts: str) -> str:
    text = "".join(part[:1].upper() + part[1:] for part in parts if part)
    return "num" + "".join(DIGITS[c] if c.isdigit() else c for c in text if c.isalnum())


class Ledger:
    def __init__(self) -> None:
        self.rows: list[dict[str, str]] = []
        self.names: set[str] = set()

    def add(self, parts: tuple[str, ...], value: str, file: str, filter_: str, aggregation: str) -> str:
        name = macro_name(*parts)
        if name in self.names:
            raise ValueError(f"duplicate macro {name}")
        self.names.add(name)
        self.rows.append({"macro": name, "value": value, "file": file, "filter": filter_, "aggregation": aggregation})
        return name

    def write(self, out: Path) -> None:
        lines = ["% Generated by scripts/thesis_figures.py from storage/frozen/. Do not edit; rerun."]
        for row in self.rows:
            lines.append(f"\\newcommand{{\\{row['macro']}}}{{{row['value']}}}  % {row['file']}: {row['aggregation']}")
        (out / "numbers.tex").write_text("\n".join(lines) + "\n")
        pd.DataFrame(self.rows).to_csv(out / "numbers.csv", index=False)


# --- Tables --------------------------------------------------------------------------


def table_backbones(output: Output) -> None:
    """T2: the five backbones, from the registry."""
    rows, data = [], []
    registry = {backbone.key: backbone for backbone in all_backbones()}
    for key in BACKBONES:
        backbone = registry[key]
        if backbone.mrl_dims:
            dims = sorted(backbone.mrl_dims)
            step = dims[1] - dims[0] if len(dims) > 2 and len(set(np.diff(dims))) == 1 else None
            mrl = f"every {step} up to {dims[-1]}" if step else ", ".join(str(d) for d in dims)
        elif backbone.mrl_checked:
            mrl = "not documented"
        else:
            mrl = "unknown"
        data.append(
            {
                "backbone": BACKBONES[backbone.key],
                "model_id": backbone.model_id,
                "revision": backbone.revision[:7],
                "native_dim": backbone.native_dim,
                "context_window": backbone.context_window,
                "mrl_dimensions": mrl,
            }
        )
        rows.append(
            [
                BACKBONES[backbone.key],
                f"\\texttt{{{tex(backbone.model_id)}}}",
                str(backbone.native_dim),
                integer(backbone.context_window),
                mrl,
            ]
        )
    latex = latex_table(
        ["Backbone", "Hugging Face model", "$d$", "Context (tokens)", "MRL dimensions (documented)"],
        rows,
        "llrrl",
        notes=["T2: backbones. Revisions pinned in geopres_grid/backbones.py; 'not documented' = checked, no MRL training claim."],
    )
    output.table("T2", latex, pd.DataFrame(data))


def table_storage(output: Output, cells: pd.DataFrame) -> None:
    """T3: bytes per vector for (k, b), and T3b: compression factor of the reference
    configurations per backbone (from the grid's own bookkeeping)."""
    bits = (32, 16, 8, 4, 2, 1)
    natives = analysis.native_dims(cells)
    dims = sorted(set(DIMS) | set(int(d) for d in natives))
    rows, data = [], []
    for k in dims:
        values = [k * b / 8 for b in bits]
        label = f"{k}" + ("" if k in DIMS else " (native)")
        rows.append([label] + [f"{v:g}" for v in values])
        data.append({"k": k, **{f"b={b}": v for b, v in zip(bits, values)}})
    latex = latex_table(
        ["$k$"] + [f"$b={b}$" for b in bits],
        rows,
        "l" + "r" * len(bits),
        midrule_before=[len(DIMS)],
        notes=["T3: bytes per stored vector B = k*b/8. Compression factor r = 4d / B."],
    )
    output.table("T3", latex, pd.DataFrame(data))

    backbones = ordered_backbones(cells)
    rows, data = [], []
    for name, (dr_method, dim, quant) in REFERENCE.items():
        line = [name]
        record = {"configuration": name}
        for backbone in backbones:
            cell = cells[
                (cells["backbone"] == backbone)
                & (cells["dr_method"] == dr_method)
                & (cells["target_dim"] == dim)
                & (cells["quant_method"] == quant)
            ]
            factor = float(cell["compression_factor"].iloc[0]) if len(cell) else np.nan
            line.append(f"{factor:g}$\\times$" if not np.isnan(factor) else "--")
            record[backbone] = factor
        rows.append(line)
        data.append(record)
    latex = latex_table(
        ["Configuration"] + [BACKBONES[b] for b in backbones],
        rows,
        "l" + "r" * len(backbones),
        notes=["T3b: compression factor of the reference configurations relative to the fp32 baseline, per backbone (d differs)."],
    )
    output.table("T3b", latex, pd.DataFrame(data))


def impresso_counts() -> dict[str, tuple[int, int]]:
    counts = {}
    for task, (form, language) in IMPRESSO_FOLDERS.items():
        folder = IMPRESSO_DATA / form / language
        if not folder.exists():
            counts[task] = (np.nan, np.nan)
            continue
        docs = pd.read_csv(folder / "docs.csv")
        queries = pd.read_csv(folder / "queries.csv")
        counts[task] = (len(docs), len(queries))
    return counts


def table_evaluation_sets(output: Output, frozen: Frozen) -> pd.DataFrame:
    """T4: every task of the three sets: documents, queries, split, metric."""
    records = []
    beir_names = {analysis.dataset_name(task): task for task in TIER_TASKS["tier2"]}
    for evaluation_set in ("nanobeir", "beir"):
        rows = frozen.rows(evaluation_set)
        sizes = analysis.corpus_sizes(analysis.task_splits(rows))
        for task, size in sizes.iterrows():
            records.append(
                {
                    "set": SETS[evaluation_set],
                    "task": beir_names.get(analysis.dataset_name(task), task) if evaluation_set == "nanobeir" else task,
                    "task_code": task,
                    "n_documents": size["n_documents"],
                    "n_queries": size["n_queries"],
                    "n_subtasks": int(size["n_subtasks"]),
                    "split": size["split"],
                    "metric": "nDCG@10",
                }
            )
    impresso = frozen.rows("impresso")
    splits = analysis.task_splits(impresso)
    for task, (documents, queries) in impresso_counts().items():
        records.append(
            {
                "set": "Impresso",
                "task": IMPRESSO_TASKS[task],
                "task_code": task,
                "n_documents": documents,
                "n_queries": queries,
                "n_subtasks": 1,
                "split": splits.get(task, "test"),
                "metric": "nDCG@10, R@5",
            }
        )
    data = pd.DataFrame(records)
    rows, breaks, previous = [], [], None
    for index, record in data.iterrows():
        if record["set"] != previous:
            breaks.append(index)
            previous = record["set"]
        task = tex(record["task"]) + (f" ({record['n_subtasks']} sub-tasks, mean)" if record["n_subtasks"] > 1 else "")
        rows.append(
            [
                record["set"] if index in breaks else "",
                task,
                integer(record["n_documents"]) if pd.notna(record["n_documents"]) else "--",
                integer(record["n_queries"]) if pd.notna(record["n_queries"]) else "--",
                record["split"],
                record["metric"],
            ]
        )
    latex = latex_table(
        ["Set", "Task", "Documents", "Queries", "Split", "Metric"],
        rows,
        "llrrll",
        midrule_before=breaks,
        notes=["T4: evaluation sets. NanoBEIR/BEIR sizes from MTEB's descriptive statistics; Impresso counted from the test-set files."],
    )
    output.table("T4", latex, data)
    return data


def table_baselines(output: Output, ledger: Ledger, rows: dict[str, pd.DataFrame], impresso_r5: pd.DataFrame) -> pd.DataFrame:
    """T5: fp32 baselines, backbones x sets (nDCG@10 x 100; Impresso also R@5)."""
    columns = {}
    for evaluation_set, frame in rows.items():
        columns[(SETS[evaluation_set], "nDCG@10")] = analysis.baselines(frame).loc["mean"]
    columns[("Impresso", "R@5")] = analysis.baselines(impresso_r5).loc["mean"]
    table = pd.DataFrame(columns)
    table = table.loc[[b for b in BACKBONES if b in table.index]]
    formatted = pd.DataFrame({column: bold_best(table[column] * 100, [score(v) for v in table[column]]) for column in table.columns}, index=table.index)
    body = [[BACKBONES[backbone]] + list(formatted.loc[backbone]) for backbone in table.index]
    latex = latex_table(
        ["Backbone"] + [f"{metric}" for _, metric in table.columns],
        body,
        "l" + "r" * len(table.columns),
        groups=[("", 1)] + [(name, 1) for name, _ in table.columns],
        notes=[
            "T5: fp32 baselines, mean over the tasks of each set (13 NanoBEIR, 15 BEIR with CQADupstack once, 4 Impresso). Bold: best per column unless within 0.5.",
        ],
    )
    output.table("T5", latex, table.rename(columns=lambda c: f"{c[0]} {c[1]}"))
    for (set_name, metric), column in table.items():
        for backbone, value in column.items():
            ledger.add(
                ("baseline", set_name, {"nDCG@10": "Ndcg", "R@5": "RecallFive"}[metric], BACKBONE_MACRO[backbone]),
                score(value),
                FILES["impresso" if set_name == "Impresso" else set_name.lower()],
                FILTERS["impresso" if set_name == "Impresso" else set_name.lower()] + ("; main_score = recall_at_5" if metric == "R@5" else ""),
                f"kind == baseline; mean of main_score over tasks; x100",
            )
    return table


def prefix_gap_seeds(cells: pd.DataFrame, seeds: pd.DataFrame) -> pd.DataFrame:
    """Truncation minus random selection at fp32, per seed of the random side,
    summarised over seeds (points of retention). `resolved`: |mean| > 2 SEM."""
    truncation = cells[(cells["dr_method"] == "truncate") & (cells["quant_method"] == "none")].set_index(["backbone", "target_dim"])["retention"]
    selection = seeds[(seeds["dr_method"] == "random_selection") & (seeds["quant_method"] == "none")]
    records = []
    for (backbone, dim), group in selection.groupby(["backbone", "target_dim"]):
        gaps = (truncation.loc[(backbone, dim)] - group["retention"].to_numpy()) * 100
        mean, std = float(np.mean(gaps)), float(np.std(gaps, ddof=1))
        sem = std / np.sqrt(len(gaps))
        records.append(
            {
                "backbone": backbone,
                "target_dim": int(dim),
                "n_seeds": len(gaps),
                "gap_mean": mean,
                "gap_std": std,
                "gap_sem": sem,
                "resolved": abs(mean) > 2 * sem,
            }
        )
    return pd.DataFrame(records)


def table_prefix_gap(output: Output, ledger: Ledger, gap: pd.DataFrame) -> None:
    """T6: prefix gap (truncation - random selection) as the seed mean ± std, BEIR fp32."""
    backbones = [b for b in BACKBONES if b in set(gap["backbone"])]
    rows = []
    for backbone in backbones:
        line = [BACKBONES[backbone]]
        for dim in DIMS:
            cell = gap[(gap["backbone"] == backbone) & (gap["target_dim"] == dim)].iloc[0]
            text = pm(cell["gap_mean"], cell["gap_std"])
            line.append(text if cell["resolved"] else text + "$^{\\dagger}$")
        rows.append(line)
    n_seeds = int(gap["n_seeds"].min())
    latex = latex_table(
        ["Backbone"] + [f"$k={d}$" for d in DIMS],
        rows,
        "l" + "r" * len(DIMS),
        notes=[
            f"T6: truncation minus random selection at fp32, BEIR, mean +- std over {n_seeds} random-selection seeds (pp of retention).",
            "dagger: not resolved (|mean| <= 2 SEM).",
        ],
    )
    output.table("T6", latex, gap)
    for _, cell in gap[gap["target_dim"] == 64].iterrows():
        ledger.add(
            ("prefixGap", "BEIR", "k64", BACKBONE_MACRO[cell["backbone"]]),
            pm(cell["gap_mean"], cell["gap_std"]),
            FILES["beir"] + " + " + FILES["seeds"],
            FILTERS["seeds"],
            f"truncate-64/fp32 retention minus random_selection-64/fp32 per seed; mean +- std over {int(cell['n_seeds'])} seeds; x100",
        )


def table_equal_count(output: Output, ledger: Ledger, cells: pd.DataFrame) -> pd.DataFrame:
    """T7: equal-count minus uniform at 8, 4, 2 bits, per DR method (BEIR, pp)."""
    gain = analysis.equal_count_gain(cells)
    methods = [m for m in DR if m in set(gain["dr_method"])]
    rows, data = [], []
    for method in methods:
        line = [DR_LONG[method] if method != "none" else "Full (native $d$)"]
        record = {"dr_method": method}
        for bits in (8, 4, 2):
            part = gain[(gain["dr_method"] == method) & (gain["bits"] == bits)]["gain"]
            line.append(span(part.mean(), part.min(), part.max()))
            record.update({f"mean_{bits}": part.mean(), f"min_{bits}": part.min(), f"max_{bits}": part.max(), f"n_{bits}": len(part)})
        rows.append(line)
        data.append(record)
    latex = latex_table(
        ["DR method", "8 bits", "4 bits", "2 bits"],
        rows,
        "lrrr",
        midrule_before=[1],
        notes=[
            "T7: EC-b minus int-b in pp of retention, BEIR. Mean over the five backbones (and over k = 64..512 for the DR rows), with the range in parentheses.",
        ],
    )
    output.table("T7", latex, pd.DataFrame(data))
    full = gain[(gain["dr_method"] == "none") & (gain["bits"] == 2)]["gain"]
    ledger.add(("ecGain", "BEIR", "full", "twoBits", "mean"), pp(full.mean()), FILES["beir"], FILTERS["beir"], "equal_count_2 minus int2 retention at native d, mean over backbones; x100")
    reduced = gain[(gain["dr_method"] != "none") & (gain["bits"] == 2)]
    by_method = reduced.groupby("dr_method")["gain"].mean()
    ledger.add(("ecGain", "BEIR", "afterDR", "twoBits", "min"), pp(by_method.min()), FILES["beir"], FILTERS["beir"], "EC-2 minus int2, mean over backbones and k per DR method; smallest method mean; x100")
    ledger.add(("ecGain", "BEIR", "afterDR", "twoBits", "max"), pp(by_method.max()), FILES["beir"], FILTERS["beir"], "EC-2 minus int2, mean over backbones and k per DR method; largest method mean; x100")
    return gain


def ror_gain_seeds(seeds: pd.DataFrame, quantizers: Iterable[str]) -> pd.DataFrame:
    """PCA+ROR minus PCA per (backbone, k, quantizer), paired by seed, mean over seeds."""
    keys = ["backbone", "target_dim", "quant_method"]
    part = seeds[seeds["quant_method"].isin(list(quantizers)) & seeds["dr_method"].isin(["pca", "pca_ror"])]
    wide = part.pivot_table(index=keys + ["dr_seed"], columns="dr_method", values="retention")
    wide = wide.dropna()
    wide["gain"] = (wide["pca_ror"] - wide["pca"]) * 100
    per_cell = wide.groupby(keys)["gain"].agg(["mean", "std", "count"]).reset_index()
    return per_cell.rename(columns={"mean": "gain", "std": "gain_std", "count": "n_seeds"})


def table_ror(output: Output, ledger: Ledger, cells: dict[str, pd.DataFrame], nano_seeds: pd.DataFrame) -> pd.DataFrame:
    """T8: PCA+ROR minus PCA by k x quantizer x set (pp); NanoBEIR as the 10-seed mean."""
    quantizers = ("binary", "equal_count_2", "int2", "equal_count_4")
    gains = {
        "nanobeir": ror_gain_seeds(nano_seeds, quantizers),
        "beir": analysis.ror_gain(cells["beir"]),
        "impresso": analysis.ror_gain(cells["impresso"]),
    }
    rows, data, breaks = [], [], []
    for quant in quantizers:
        breaks.append(len(rows))
        for dim in DIMS:
            line = [QUANT[quant] if dim == DIMS[0] else "", str(dim)]
            record = {"quant_method": quant, "target_dim": dim}
            for evaluation_set, gain in gains.items():
                part = gain[(gain["quant_method"] == quant) & (gain["target_dim"] == dim)]["gain"]
                line.append(span(part.mean(), part.min(), part.max()) if len(part) else "--")
                record.update({f"{evaluation_set}_mean": part.mean(), f"{evaluation_set}_min": part.min(), f"{evaluation_set}_max": part.max()})
            rows.append(line)
            data.append(record)
    n_seeds = int(gains["nanobeir"]["n_seeds"].min())
    latex = latex_table(
        ["Quantizer", "$k$", "NanoBEIR", "BEIR", "Impresso"],
        rows,
        "llrrr",
        midrule_before=breaks,
        notes=[
            f"T8: PCA+ROR minus PCA in pp of retention: mean over the five backbones, range in parentheses. NanoBEIR: each backbone's value is the mean over {n_seeds} seeds (paired by seed); BEIR and Impresso: default seed.",
        ],
    )
    output.table("T8", latex, pd.DataFrame(data))
    beir = gains["beir"]
    for dim in (64, 512):
        part = beir[(beir["quant_method"] == "binary") & (beir["target_dim"] == dim)]["gain"]
        ledger.add(("rorGain", "BEIR", "binary", f"k{dim}", "min"), pp(part.min()), FILES["beir"], FILTERS["beir"], f"pca_ror-{dim}/binary minus pca-{dim}/binary, smallest backbone; x100")
        ledger.add(("rorGain", "BEIR", "binary", f"k{dim}", "max"), pp(part.max()), FILES["beir"], FILTERS["beir"], f"pca_ror-{dim}/binary minus pca-{dim}/binary, largest backbone; x100")
    return pd.DataFrame(data)


def best_per_budget(cells: pd.DataFrame) -> pd.DataFrame:
    records = []
    for backbone in ordered_backbones(cells):
        own = cells[cells["backbone"] == backbone]
        for budget in BUDGETS:
            within = own[own["bytes_per_vector"] <= budget]
            if within.empty:
                continue
            ranked = within.sort_values(["score", "bytes_per_vector", "label"], ascending=[False, True, True])
            best = ranked.iloc[0]
            runner = ranked.iloc[1] if len(ranked) > 1 else None
            records.append(
                {
                    "backbone": backbone,
                    "budget": budget,
                    "configuration": config_name(best["dr_method"], best["target_dim"], best["quant_method"]),
                    "bytes_per_vector": int(best["bytes_per_vector"]),
                    "retention": float(best["retention"]),
                    "score": float(best["score"]),
                    "runner_up": config_name(runner["dr_method"], runner["target_dim"], runner["quant_method"]) if runner is not None else None,
                    "runner_up_score": float(runner["score"]) if runner is not None else np.nan,
                    # The pick is made on mean nDCG@10, so the tie (plan §5.5) is judged on it too.
                    "tie": bool(runner is not None and (best["score"] - runner["score"]) * 100 < TIE),
                }
            )
    return pd.DataFrame(records)


def table_budget(output: Output, ledger: Ledger, cells: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """T9: the best configuration at each storage budget per backbone, BEIR and Impresso."""
    beir = best_per_budget(cells["beir"]).set_index(["backbone", "budget"])
    impresso = best_per_budget(cells["impresso"]).set_index(["backbone", "budget"])
    joined = beir.join(impresso, lsuffix="_beir", rsuffix="_impresso", how="left").reset_index()
    def named(configuration: Any, tie: Any) -> str:
        if not isinstance(configuration, str):
            return "--"
        return configuration + ("$^{\\dagger}$" if tie is True else "")

    # Each backbone is a group row rather than a column: with a backbone column the
    # table was 21 cm wide, against a 15 cm text width (logging §148).
    rows, breaks, previous = [], [], None
    for _, record in joined.iterrows():
        if record["backbone"] != previous:
            breaks.append(len(rows))
            rows.append([f"\\multicolumn{{6}}{{l}}{{{BACKBONES[record['backbone']]}}}"])
            previous = record["backbone"]
        rows.append(
            [
                str(record["budget"]),
                named(record["configuration_beir"], record["tie_beir"]),
                percent(record["retention_beir"]),
                score(record["score_beir"]),
                named(record["configuration_impresso"], record["tie_impresso"]),
                percent(record["retention_impresso"]) if pd.notna(record["retention_impresso"]) else "--",
            ]
        )
    latex = latex_table(
        ["$B$", "Configuration", "Ret. (\\%)", "nDCG@10", "Configuration", "Ret. (\\%)"],
        rows,
        "rlrrlr",
        groups=[("", 1), ("BEIR", 3), ("Impresso", 2)],
        midrule_before=breaks,
        notes=[
            "T9: best configuration by mean nDCG@10 among those at or under each budget B (bytes per vector), with its retention; mean over the set's tasks.",
            f"dagger: tie, the runner-up (in T9.csv) is within {TIE} points of mean nDCG@10.",
        ],
    )
    output.table("T9", latex, joined)
    at64 = joined[joined["budget"] == 64]
    ledger.add(("budget64", "BEIR", "retention", "min"), percent(at64["retention_beir"].min()), FILES["beir"], FILTERS["beir"], "best cell with bytes_per_vector <= 64 per backbone; smallest retention; x100")
    ledger.add(("budget64", "BEIR", "retention", "max"), percent(at64["retention_beir"].max()), FILES["beir"], FILTERS["beir"], "best cell with bytes_per_vector <= 64 per backbone; largest retention; x100")
    return joined


def table_scale_cost(output: Output, ledger: Ledger, scale: pd.DataFrame, transfer: pd.DataFrame, paired: pd.DataFrame) -> None:
    """T10a: retention change BEIR - NanoBEIR at fp32 by DR x k; T10b: at native d by quantizer."""
    fp32 = scale["none"].unstack("target_dim")
    methods = [m for m in DR if m not in ("none", "pca_ror") and m in fp32.index]
    names = {**DR_LONG, "pca": "PCA (and PCA+ROR)"}
    rows = [[names[m]] + [pp(fp32.loc[m, d]) for d in DIMS] for m in methods]
    latex = latex_table(
        ["DR method"] + [f"$k={d}$" for d in DIMS],
        rows,
        "l" + "r" * len(DIMS),
        notes=["T10a: retention on BEIR minus retention on NanoBEIR (pp), fp32, mean over the five backbones, 13 shared datasets. PCA+ROR equals PCA at fp32."],
    )
    output.table("T10a", latex, fp32.loc[methods, list(DIMS)])
    native = scale.loc[("none", 0)]
    quantizers = [q for q in QUANT_BY_BITS if q != "none" and q in native.index]
    latex = latex_table(
        [QUANT[q] for q in quantizers],
        [[pp(native[q]) for q in quantizers]],
        "r" * len(quantizers),
        notes=["T10b: retention on BEIR minus retention on NanoBEIR (pp) at native dimension, by quantizer, mean over the five backbones."],
    )
    output.table("T10b", latex, native[quantizers].to_frame("change_pp").T)
    for dim in DIMS:
        ledger.add(("scaleCost", "truncation", f"k{dim}"), pp(fp32.loc["truncate", dim]), FILES["beir"] + " + " + FILES["nanobeir"], "13 shared datasets; PCA restore", "retention(BEIR) - retention(NanoBEIR) for truncate-k/fp32, mean over backbones; x100")
    pooled = transfer[transfer["backbone"] == "pooled"].iloc[0]
    ledger.add(("transfer", "spearman", "pooled"), rho(pooled["spearman_retention"]), FILES["beir"] + " + " + FILES["nanobeir"], "13 shared datasets; baseline cell excluded", "Spearman of cell retention NanoBEIR vs BEIR, all backbones pooled")
    per_backbone = transfer[transfer["backbone"] != "pooled"]["spearman_retention"]
    ledger.add(("transfer", "spearman", "min"), rho(per_backbone.min()), FILES["beir"] + " + " + FILES["nanobeir"], "13 shared datasets; baseline cell excluded", "Spearman of cell retention NanoBEIR vs BEIR per backbone; smallest")
    ledger.add(("transfer", "spearman", "max"), rho(per_backbone.max()), FILES["beir"] + " + " + FILES["nanobeir"], "13 shared datasets; baseline cell excluded", "Spearman of cell retention NanoBEIR vs BEIR per backbone; largest")
    for subset, selected in transfer_by_family(paired).items():
        ledger.add(("transfer", "spearman", subset, "min"), rho(selected.min()), FILES["beir"] + " + " + FILES["nanobeir"], f"13 shared datasets; {subset} cells; baseline excluded", "Spearman of cell retention NanoBEIR vs BEIR per backbone; smallest")
        ledger.add(("transfer", "spearman", subset, "max"), rho(selected.max()), FILES["beir"] + " + " + FILES["nanobeir"], f"13 shared datasets; {subset} cells; baseline excluded", "Spearman of cell retention NanoBEIR vs BEIR per backbone; largest")


def transfer_by_family(paired: pd.DataFrame) -> dict[str, pd.Series]:
    """Spearman of retention between the tiers per backbone, for the PCA-based cells
    and the rest separately (the plan quotes them apart)."""
    from scipy import stats

    cells = paired[~((paired["dr_method"] == "none") & (paired["quant_method"] == "none"))]
    is_pca = cells["dr_method"].isin(analysis.PCA_METHODS)
    out = {}
    for name, part in (("nonPCA", cells[~is_pca]), ("PCA", cells[is_pca])):
        out[name] = part.groupby("backbone").apply(
            lambda g: stats.spearmanr(g["retention_small"], g["retention_large"])[0], include_groups=False
        )
    return out


def table_impresso(output: Output, impresso: pd.DataFrame, impresso_r5: pd.DataFrame) -> None:
    """T11: Impresso fp32 baselines per task and backbone, nDCG@10 and R@5."""
    ndcg = analysis.baselines(impresso)
    recall = analysis.baselines(impresso_r5)
    backbones = [b for b in BACKBONES if b in ndcg.columns]
    # The two metrics are row blocks, not column pairs: ten score columns were 18.5 cm
    # wide, against a 15 cm text width (logging §148).
    rows, breaks = [], []
    for metric, table in (("nDCG@10", ndcg), ("R@5", recall)):
        breaks.append(len(rows))
        rows.append([f"\\multicolumn{{{len(backbones) + 1}}}{{l}}{{{metric}}}"])
        for task in list(IMPRESSO_TASKS) + ["mean"]:
            rows.append([IMPRESSO_TASKS.get(task, "Mean")] + [score(table.loc[task, backbone]) for backbone in backbones])
    latex = latex_table(
        ["Task"] + [BACKBONES[b] for b in backbones],
        rows,
        "l" + "r" * len(backbones),
        midrule_before=breaks,
        notes=["T11: Impresso fp32 baselines per task (x100), nDCG@10 and R@5. Cross-lingual = English queries; same-language = queries in the document language."],
    )
    data = pd.concat({"ndcg_at_10": ndcg, "recall_at_5": recall}, axis=1)
    output.table("T11", latex, data)


PCA_MEAN_ROWS = (("pca", "none"), ("pca", "equal_count_2"), ("pca", "binary"), ("pca_ror", "equal_count_2"), ("pca_ror", "binary"))
"""T12's rows: PCA at fp32 and at 1-2 bits, PCA+ROR at 1-2 bits (equal to PCA at fp32).
These are the cells scored with the mean subtracted on all three sets (run B)."""


def pca_mean_gain(restored: pd.DataFrame, subtracted: pd.DataFrame) -> pd.DataFrame:
    """Retention with the PCA mean restored minus subtracted (pp), per PCA cell scored
    both ways (`cell_summary` frames of one set)."""
    keys = list(analysis.CELL_KEYS)
    sides = {}
    for name, cells in (("restore", restored), ("subtract", subtracted)):
        pca = cells[cells["dr_method"].isin(analysis.PCA_METHODS)]
        sides[name] = pca.set_index(keys)["retention"]
    joined = pd.concat(sides, axis=1).dropna()
    joined["gain"] = (joined["restore"] - joined["subtract"]) * 100
    return joined.reset_index()


def table_pca_mean(output: Output, ledger: Ledger, gains: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """T12: PCA mean restored minus subtracted by k x configuration x set (pp)."""
    rows, data, breaks = [], [], []
    for dr_method, quant in PCA_MEAN_ROWS:
        breaks.append(len(rows))
        for dim in DIMS:
            line = [f"{DR[dr_method]} / {QUANT[quant]}" if dim == DIMS[0] else "", str(dim)]
            record = {"dr_method": dr_method, "quant_method": quant, "target_dim": dim}
            for evaluation_set, gain in gains.items():
                part = gain[(gain["dr_method"] == dr_method) & (gain["quant_method"] == quant) & (gain["target_dim"] == dim)]["gain"]
                line.append(span(part.mean(), part.min(), part.max()) if len(part) else "--")
                record.update({f"{evaluation_set}_mean": part.mean(), f"{evaluation_set}_min": part.min(), f"{evaluation_set}_max": part.max(), f"{evaluation_set}_n": len(part)})
            rows.append(line)
            data.append(record)
    latex = latex_table(
        ["Configuration", "$k$"] + [SETS[s] for s in gains],
        rows,
        "llrrr",
        midrule_before=breaks,
        notes=[
            "T12: retention with the PCA mean restored minus subtracted (pp): mean over the five backbones, range in parentheses. Default seed.",
            "PCA+ROR at fp32 equals PCA and is not repeated. Positive: restoring the mean is better.",
        ],
    )
    output.table("T12", latex, pd.DataFrame(data))
    files = {"nanobeir": FILES["nanobeir"], "beir": FILES["beir"] + " + " + FILES["prefreeze"], "impresso": FILES["impresso"] + " + " + FILES["prefreeze"]}
    for evaluation_set, gain in gains.items():
        def mean_of(dr_method: str, quant: str, dim: int) -> float:
            return gain[(gain["dr_method"] == dr_method) & (gain["quant_method"] == quant) & (gain["target_dim"] == dim)]["gain"].mean()

        for dim in DIMS:
            ledger.add(("pcaMeanGain", SETS[evaluation_set], "fp32", f"k{dim}"), pp(mean_of("pca", "none", dim)), files[evaluation_set], FILTERS["subtract"], f"pca-{dim}/fp32 retention, restore minus subtract, mean over backbones; x100")
        for dr_method in ("pca", "pca_ror"):
            ledger.add(("pcaMeanGain", SETS[evaluation_set], DR[dr_method], "binary", "k512"), pp(mean_of(dr_method, "binary", 512)), files[evaluation_set], FILTERS["subtract"], f"{dr_method}-512/binary retention, restore minus subtract, mean over backbones; x100")
    return pd.DataFrame(data)


TASK_TYPES = ("STS", "Classification", "Clustering")
FP16_REFERENCED = ("Classification", "Clustering")
"""Task types whose retention is taken against Full / fp16 rather than the raw fp32
baseline: their scorers (a trained classifier, k-means) are not scale-invariant, and
mDenseOn's raw output is not normalized while every configuration is (run sheet §F)."""
TASK_TYPE_LEDGER = {
    "Full / binary": ("none", 0, "binary"),
    "Full / int2": ("none", 0, "int2"),
    "PCA-64 / fp32": ("pca", 64, "none"),
    "RP-64 / fp32": ("random_projection", 64, "none"),
    "RS-64 / fp32": ("random_selection", 64, "none"),
}
"""Cells quoted in 5.7 beside the reference configurations (plan §2, 5.7)."""


def task_type_cells(frame: pd.DataFrame) -> pd.DataFrame:
    """Retention per (task type, cell), non-retrieval set: mean over subsets within a
    task, then over tasks, so each task counts once. Classification and clustering
    against Full / fp16 (`FP16_REFERENCED`); `raw_retention` keeps the fp32 one."""
    keys = list(analysis.SCORE_KEYS)
    parts = []
    for task_type in TASK_TYPES:
        rows = analysis.scored_rows(frame, task_type=task_type, pca_mean="restore")
        rows = rows[rows["dr_seed"].isna() | (rows["dr_seed"] == DEFAULT_DR_SEED)].copy()
        rows["raw_retention"] = rows["retention"]
        if task_type in FP16_REFERENCED:
            reference = rows[(rows["dr_method"] == "none") & (rows["quant_method"] == "fp16")]
            rows = rows.merge(reference[keys + ["main_score"]].rename(columns={"main_score": "reference"}), on=keys, how="left", validate="many_to_one")
            if rows["reference"].isna().any():
                raise ValueError(f"{task_type}: Full / fp16 missing for some task")
            rows["retention"] = rows["main_score"] / rows["reference"]
        cell_keys = list(analysis.CELL_KEYS) + ["bytes_per_vector"]
        per_task = rows.groupby(cell_keys + ["task"], dropna=False)[["main_score", "retention", "raw_retention"]].mean().reset_index()
        cells = (
            per_task.groupby(cell_keys, dropna=False)
            .agg(score=("main_score", "mean"), retention=("retention", "mean"), raw_retention=("raw_retention", "mean"), n_tasks=("task", "nunique"))
            .reset_index()
        )
        parts.append(cells.assign(task_type=task_type))
    return pd.concat(parts, ignore_index=True)


def retention_span(values: pd.Series) -> str:
    """`95.3 (92.6--97.1)`: mean over backbones, range in parentheses (percent)."""
    return f"{percent(values.mean())} ({percent(values.min())}--{percent(values.max())})"


def select(cells: pd.DataFrame, dr_method: str, dim: int, quant: str) -> pd.DataFrame:
    return cells[(cells["dr_method"] == dr_method) & (cells["target_dim"] == dim) & (cells["quant_method"] == quant)]


def table_task_types(output: Output, ledger: Ledger, beir: pd.DataFrame, types: pd.DataFrame) -> None:
    """T13: retention of the reference configurations per task type, next to BEIR."""
    # Columns in the thesis-wide evaluation order: STS, other non-retrieval, then
    # standard retrieval (supervisor feedback 26.11, logging §166).
    sets = {**{t: types[types["task_type"] == t] for t in TASK_TYPES}, "BEIR": beir}
    n_tasks = {name: int(frame["n_tasks"].max()) for name, frame in sets.items()}
    rows, data = [], []
    for name, (dr_method, dim, quant) in REFERENCE.items():
        line = [name]
        for column, cells in sets.items():
            part = select(cells, dr_method, dim, quant)
            if column in FP16_REFERENCED and name == "Full / fp16":
                line.append("ref.")
            else:
                line.append(retention_span(part["retention"]) if len(part) else "--")
            data.append({"configuration": name, "set": column, "mean": part["retention"].mean(), "min": part["retention"].min(), "max": part["retention"].max(), "n_backbones": len(part)})
        rows.append(line)
    latex = latex_table(
        ["Configuration"] + [f"{name} ({n_tasks[name]})" for name in sets],
        rows,
        "l" + "r" * len(sets),
        notes=[
            "T13: retention (%) of the reference configurations per task type: mean over the five backbones, range in parentheses; number of tasks in the header.",
            "Mean over subsets within a task, then over tasks. STS against the fp32 baseline; classification and clustering against Full / fp16 (ref.), because mDenseOn's raw output is not normalized.",
        ],
    )
    output.table("T13", latex, pd.DataFrame(data))
    types.to_csv(output.out / "tables" / "T13_cells.csv", index=False)
    # Ledger in the earlier order (BEIR first), so numbers.tex keeps its line order.
    for column in ("BEIR", *TASK_TYPES):
        cells = sets[column]
        source = FILES["beir"] if column == "BEIR" else FILES["nonretrieval"]
        filter_ = FILTERS["beir"] if column == "BEIR" else FILTERS["nonretrieval"]
        for name, (dr_method, dim, quant) in TASK_TYPE_LEDGER.items():
            part = select(cells, dr_method, dim, quant)["retention"]
            for side, value in (("min", part.min()), ("max", part.max())):
                ledger.add(("taskType", column, name, side), percent(value), source, filter_, f"{name} retention, mean over tasks; {'smallest' if side == 'min' else 'largest'} backbone; x100 (default seed)")
    classification = sets["Classification"]
    pca = classification[(classification["dr_method"] == "pca") & (classification["quant_method"] == "none") & (classification["target_dim"] > 0)]
    ledger.add(("taskType", "Classification", "PCA", "fp32", "min"), percent(pca["retention"].min()), FILES["nonretrieval"], FILTERS["nonretrieval"], "pca-k/fp32 retention, smallest over backbones and k = 64..512; x100")
    for task_type in FP16_REFERENCED:
        part = select(sets[task_type], "none", 0, "fp16").set_index("backbone")["raw_retention"]
        ledger.add(("taskType", task_type, "rawBaseline", "Mdenseon"), percent(part["mdenseon"]), FILES["nonretrieval"], FILTERS["nonretrieval"].split(";")[0], "mDenseOn Full / fp16 against its raw (unnormalized) fp32 baseline, mean over tasks; x100")


def expansion_pairs(frozen: Frozen, metric: str) -> pd.DataFrame:
    """Original and expanded queries paired per cell (`analyse_expansion.paired_cells`),
    for Full / fp32 and the reference configurations, every generation and mode."""
    from analyse_expansion import paired_cells

    pairs = paired_cells(frozen.frame("prefreeze"), metric)
    names = {name.replace(" / ", "/"): name for name in ["Full / fp32", *REFERENCE]}
    return pairs[pairs["config"].isin(names)].assign(config=lambda f: f["config"].map(names))


def expansion_cost(hashes: Iterable[str], root: Path = EXPANSIONS) -> pd.DataFrame:
    """Query-time cost of each expansion generation from its records: API latency of
    the expansion used per query (the last record), tokens and price of every call."""
    records = []
    for digest in hashes:
        path = root / digest / "expansions.jsonl"
        if not path.exists():
            print(f"warning: {path} missing; no cost for {digest}", file=sys.stderr)
            continue
        calls = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        used = {}
        for call in calls:
            used[call["query_id"]] = call
        used = [call for call in used.values() if call["status"] == "completed"]
        latency = np.array([call["latency_s"] for call in used if call.get("latency_s") is not None])
        tokens_in = sum(call.get("input_tokens") or 0 for call in calls)
        tokens_out = sum(call.get("output_tokens") or 0 for call in calls)
        config = json.loads((root / digest / "config.json").read_text())
        records.append(
            {
                "hash": digest,
                "generation": int(config.get("generation", 0)),
                "model": config["model"],
                "queries": len(used),
                "calls": len(calls),
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "cost_usd": (tokens_in * QE_PRICES[0] + tokens_out * QE_PRICES[1]) / 1e6,
                "latency_median_s": float(np.median(latency)),
                "latency_p95_s": float(np.percentile(latency, 95)),
                "output_tokens_median": float(np.median([call["output_tokens"] for call in used])),
                "sha256": sha256(path),
            }
        )
    return pd.DataFrame(records).sort_values("generation") if records else pd.DataFrame()


def main_variant(pairs: pd.DataFrame) -> pd.DataFrame:
    """Rows of the main expansion result: generation 0, query + expansion."""
    return pairs[(pairs["hash"] == MAIN_EXPANSION) & (pairs["combine"] == "concat")]


def table_expansion_main(output: Output, ledger: Ledger, pairs: pd.DataFrame, cost: pd.DataFrame) -> None:
    """T14 (5.8): does query expansion make up the compression loss? Per reference
    configuration, the nDCG@10 change from compression, from adding the expansion to the
    query, and the net change against the original fp32 score. Main variant only
    (`MAIN_EXPANSION`, concat), mean over backbones and tasks; the cost line from the
    records of both generations."""
    order = ["Full / fp32", *REFERENCE]
    main = main_variant(pairs).groupby("config")
    table = pd.DataFrame(
        {"compression": -main["loss"].mean() * 100, "expansion": main["delta"].mean() * 100, "net": main["recovered"].mean() * 100}
    ).loc[order]
    rows = []
    for config in order:
        values = table.loc[config]
        fp32 = config == "Full / fp32"
        rows.append([config, "--" if fp32 else pp(values["compression"]), pp(values["expansion"]), "--" if fp32 else pp(values["net"])])
    if len(cost):
        def low_high(column: str, digits: int = 1) -> str:
            low, high = cost[column].min(), cost[column].max()
            return f"{low:.{digits}f}" if round(low, digits) == round(high, digits) else f"{low:.{digits}f}--{high:.{digits}f}"

        line = (
            f"Query-time cost per query: median {low_high('latency_median_s')} s of API time (95th percentile {low_high('latency_p95_s')} s), "
            f"{low_high('output_tokens_median', 0)} output tokens; \\${low_high('cost_usd', 2)} per generation of {integer(cost['queries'].max())} queries."
        )
        rows.append([f"\\multicolumn{{4}}{{l}}{{\\footnotesize {line}}}"])
    latex = latex_table(
        ["Configuration", "Compression", "Expansion", "Net"],
        rows,
        "lrrr",
        midrule_before=[1] + ([len(order)] if len(cost) else []),
        notes=[
            "T14: Impresso with LLM query expansion (one pseudo-document per query, concatenated to it; generation 0), nDCG@10 change in pp, mean over the five backbones and four tasks.",
            "Compression: original queries, configuration minus fp32. Expansion: expanded minus original queries, same configuration. Net: expanded compressed minus original fp32 (>= 0 would mean the loss is made up).",
            "Cost line: both generations (range). Generation 1, the expansion alone and R@5 are in K2.",
        ],
    )
    output.table("T14", latex, table)
    if len(cost):
        cost.to_csv(output.out / "tables" / "T14_cost.csv", index=False)
    source, filter_ = FILES["prefreeze"], FILTERS["expansion"] + f"; {MAIN_EXPANSION}, concat"
    compressed = table.drop(index=["Full / fp32", "Full / fp16"])
    ledger.add(("qe", "net", "min"), pp(compressed["net"].min()), source, filter_, "min over compressed reference configurations (fp16 excluded) of mean(expanded score - original fp32); x100")
    # T14 prints fp16 too; its net is the fp32 expansion effect, since fp16 loses nothing.
    ledger.add(("qe", "net", "max"), pp(table.drop(index=["Full / fp32"])["net"].max()), source, filter_, "max over all eight reference configurations (fp16 included, as in T14) of mean(expanded score - original fp32); x100")
    for _, record in cost.iterrows():
        generation = f"gen{int(record['generation'])}"
        file = f"query_expansions/{record['hash']}/expansions.jsonl"
        ledger.add(("qe", "latency", "median", generation), f"{record['latency_median_s']:.1f}", file, "last record per query", "median API latency per query, s")
        ledger.add(("qe", "latency", "pNinetyFive", generation), f"{record['latency_p95_s']:.1f}", file, "last record per query", "95th percentile API latency per query, s")
        ledger.add(("qe", "outputTokens", "median", generation), integer(record["output_tokens_median"]), file, "last record per query", "median output tokens (reasoning included)")
        ledger.add(("qe", "cost", generation), f"{record['cost_usd']:.2f}", file, "every call", f"input x {QE_PRICES[0]} + output x {QE_PRICES[1]} USD per million tokens")


def table_expansion_support(output: Output, ledger: Ledger, pairs: pd.DataFrame, recall: pd.DataFrame, generations: dict[str, int]) -> None:
    """K2 (appendix): the supporting expansion results next to the main one: expanded
    minus original per reference configuration, for both generations, query + expansion
    and the expansion alone, nDCG@10 and R@5. Mean over backbones and tasks."""
    order = ["Full / fp32", *REFERENCE]
    hashes = sorted(pairs["hash"].unique(), key=lambda h: generations.get(h, 0 if h == MAIN_EXPANSION else 1))
    label = {h: f"Gen. {generations.get(h, '?')}" for h in hashes}
    columns, groups = {}, []
    for metric, frame in (("nDCG@10", pairs), ("R@5", recall)):
        for combine, name in (("concat", "query + expansion"), ("replace", "expansion alone")):
            part = frame[frame["combine"] == combine]
            if part.empty:
                continue
            for digest in hashes:
                columns[(metric, combine, digest)] = part[part["hash"] == digest].groupby("config")["delta"].mean() * 100
            groups.append((f"{metric}, {name}", len(hashes)))
    table = pd.DataFrame(columns).loc[order]
    rows = [[config] + [pp(value) for value in table.loc[config]] for config in order]
    latex = latex_table(
        ["Configuration"] + [label[digest] for _, _, digest in table.columns],
        rows,
        "l" + "r" * len(table.columns),
        groups=[("", 1)] + groups,
        midrule_before=[1],
        notes=[
            "K2: expanded minus original queries (pp) per reference configuration, mean over the five backbones and four tasks, for both generations of the pseudo-document expansion (same model, prompt and settings).",
            "Query + expansion: concatenated (the main result, T14, is generation 0 of this). Expansion alone: replaces the query.",
        ],
    )
    output.table("K2", latex, table.set_axis([f"{m} {c} {d}" for m, c, d in table.columns], axis=1))
    source = FILES["prefreeze"]
    concat = table.xs("concat", axis=1, level=1).xs("nDCG@10", axis=1, level=0)
    spread = (concat.max(axis=1) - concat.min(axis=1)).max()
    ledger.add(("qe", "generations", "spread", "max"), f"{spread:.1f}", source, FILTERS["expansion"] + "; concat", "largest difference between the two generations of the mean nDCG@10 delta over the reference configurations and Full / fp32; pp")
    # One sentence each in 5.8: the ranges over K2's nine rows and both generations.
    for metric, combine, part in (("Ndcg", "replace", "nDCG@10"), ("RecallFive", "concat", "R@5")):
        block = table.xs(combine, axis=1, level=1).xs(part, axis=1, level=0)
        for side, value in (("min", block.min().min()), ("max", block.max().max())):
            ledger.add(("qe", "range", metric, combine, side), pp(value), source, FILTERS["expansion"] + f"; {combine}", f"expanded minus original {part}, mean over backbones and tasks; {side} over Full / fp32, the eight reference configurations and both generations; x100")
    for digest in hashes:
        generation = f"gen{generations.get(digest, '?')}"
        for metric, combine, part in (("Ndcg", "concat", "nDCG@10"), ("Ndcg", "replace", "nDCG@10"), ("RecallFive", "concat", "R@5"), ("RecallFive", "replace", "R@5")):
            if (part, combine, digest) not in table.columns:
                continue
            value = table.loc["Full / fp32", (part, combine, digest)]
            ledger.add(("qe", "fp32", metric, combine, generation), pp(value), source, FILTERS["expansion"] + f"; {digest}, {combine}", f"expanded minus original fp32 {part}, mean over backbones and tasks; x100")


def table_expansion(output: Output, ledger: Ledger, pairs: pd.DataFrame) -> None:
    """K1 (appendix): LLM query expansion on Impresso, expanded minus original queries.

    The main variant (`MAIN_EXPANSION`, query + expansion). Per reference configuration
    and backbone, the nDCG@10 difference in pp (mean over the four tasks), then
    retention under each query form against its own fp32 baseline (mean over backbones
    and tasks), and `recovered`: the expanded compressed score minus the original fp32
    score (>= 0 would mean expansion makes up the whole compression loss). Pairing as
    in `scripts/analyse_expansion.py`.
    """
    pairs = main_variant(pairs)
    names = {name: name for name in ["Full / fp32", *REFERENCE]}
    per_backbone = pairs.groupby(["config", "backbone"])["delta"].mean().unstack("backbone") * 100
    summary = pairs.groupby("config").agg(
        delta=("delta", "mean"),
        original_retention=("original_retention", "mean"),
        expanded_retention=("expanded_retention", "mean"),
        recovered=("recovered", "mean"),
    )
    order = [name for name in names.values() if name in per_backbone.index]
    backbones = [b for b in BACKBONES if b in per_backbone.columns]
    rows = []
    for config in order:
        line = [config] + [pp(per_backbone.loc[config, b]) for b in backbones] + [pp(summary.loc[config, "delta"] * 100)]
        if config == "Full / fp32":
            line += ["100.0", "100.0", "--"]
        else:
            line += [
                percent(summary.loc[config, "original_retention"]),
                percent(summary.loc[config, "expanded_retention"]),
                pp(summary.loc[config, "recovered"] * 100),
            ]
        rows.append(line)
    latex = latex_table(
        ["Configuration"] + [BACKBONES[b] for b in backbones] + ["Mean", "Original", "Expanded", "Recovered"],
        rows,
        "l" + "r" * (len(backbones) + 4),
        groups=[("", 1), ("$\\Delta$ nDCG@10, expanded $-$ original (pp)", len(backbones) + 1), ("Retention (\\%)", 2), ("", 1)],
        midrule_before=[1],
        notes=[
            "K1: Impresso with LLM query expansion (one pseudo-document per query, concatenated to it; generation 0). Mean over the four tasks; Mean/Retention/Recovered also over backbones.",
            "Recovered: expanded compressed score minus original fp32 score (pp); >= 0 would mean the whole compression loss is made up. Retention: each query form against its own fp32 baseline.",
        ],
    )
    data = per_backbone.loc[order].join(summary.loc[order])
    output.table("K1", latex, data)
    fp32 = pairs[pairs["config"] == "Full / fp32"]
    output.table(
        "K1_fp32_tasks",
        "% K1 companion: fp32 delta per backbone and task (CSV only)\n",
        fp32.pivot_table(index="backbone", columns="base", values="delta") * 100,
    )
    source, filter_ = FILES["prefreeze"], FILTERS["expansion"] + f"; {MAIN_EXPANSION}, concat"
    ledger.add(("expansion", "fp32", "delta", "mean"), pp(summary.loc["Full / fp32", "delta"] * 100), source, filter_, "expanded minus original fp32 nDCG@10, mean over backbones and tasks; x100")
    for backbone in backbones:
        ledger.add(("expansion", "fp32", "delta", BACKBONE_MACRO[backbone]), pp(per_backbone.loc["Full / fp32", backbone]), source, filter_, "expanded minus original fp32 nDCG@10, mean over the four tasks; x100")
    compressed = summary.drop(index=["Full / fp32", "Full / fp16"], errors="ignore")
    ledger.add(("expansion", "recovered", "max"), pp(compressed["recovered"].max() * 100), source, filter_, "max over compressed reference configurations (fp16 excluded) of mean(expanded score - original fp32); x100")
    for config in ("Full / binary", "Truncation-128 / fp32"):
        for side in ("original", "expanded"):
            ledger.add(("expansion", "retention", config, side), percent(summary.loc[config, f"{side}_retention"]), source, filter_, f"{side} queries: cell / own fp32, mean over backbones and tasks; x100")


# --- Numbers quoted in Chapter 5 that no table prints ---------------------------------


def noise_floors(ledger: Ledger, cells: dict[str, pd.DataFrame], types: pd.DataFrame) -> pd.DataFrame:
    """The noise floor of each evaluation set and task type (plan §4.7, §5.5): fp16 and
    int8 differ only by rounding, so |retention(fp16) - retention(int8)| of the same
    (backbone, DR method, k) measures how far two configurations can differ by chance.
    Max and median over those 21 x 5 = 105 settings; default seed, PCA restored;
    classification and clustering against Full / fp16 as in T13. Two decimals, because
    classification's sits below 0.1 pp."""
    frames = {SETS[name]: frame for name, frame in cells.items()}
    frames.update({task_type: types[types["task_type"] == task_type] for task_type in TASK_TYPES})
    records = []
    for name, frame in frames.items():
        wide = frame[frame["quant_method"].isin(["fp16", "int8"])].pivot_table(
            index=["backbone", "dr_method", "target_dim"], columns="quant_method", values="retention"
        )
        difference = (wide["fp16"] - wide["int8"]).abs() * 100
        records.append({"set": name, "n": len(difference), "max": difference.max(), "median": difference.median()})
        source = FILES[{"NanoBEIR": "nanobeir", "BEIR": "beir", "Impresso": "impresso"}.get(name, "nonretrieval")]
        reference = "Full / fp16" if name in FP16_REFERENCED else "the fp32 baseline"
        for side in ("max", "median"):
            ledger.add(("noiseFloor", name, side), f"{records[-1][side]:.2f}", source, f"{name}; default seed; PCA restore", f"|retention(fp16) - retention(int8)| of the same (backbone, DR, k), retention against {reference}; {side} over the {len(difference)} settings; pp")
    return pd.DataFrame(records)


def seed_counts(ledger: Ledger, seeds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """How many seeds each randomised configuration has, per set and DR method (plan §4.7;
    Ch. 4 request), so the text and the table notes cannot drift from the data. Counted
    as distinct `dr_seed` per (backbone, k, quantizer) cell of `Frozen.seed_cells`, the
    same cells F3, T6 and T8 average over; the default seed 42 is the unseeded rows.
    A method is seeded at the quantizers where its cells have more than one seed (on BEIR
    only fp32; the quantized cells are the default seed, plan §3.2). Refuses to write a
    count unless every seeded cell of a method has the same seeds."""
    records = []
    for name, frame in seeds.items():
        cells = frame[frame["dr_method"] != "none"]
        per_cell = cells.groupby(["dr_method", "backbone", "target_dim", "quant_method"])["dr_seed"].agg(lambda s: tuple(sorted(set(s))))
        set_counts = set()
        for method, part in per_cell.groupby(level="dr_method"):
            seeded = part[part.map(len) > 1]
            if seeded.empty:
                continue  # one seed everywhere: not a seeded method on this set
            seed_sets = set(seeded)
            quantizers = sorted(set(seeded.index.get_level_values("quant_method")), key=QUANT_BY_BITS.index)
            partly = part[part.index.get_level_values("quant_method").isin(quantizers)]
            if len(seed_sets) != 1 or len(partly) != len(seeded):
                raise ValueError(f"{name} {method}: cells differ in their seeds: {sorted(set(partly))}")
            seed_set = seed_sets.pop()
            covered = "all nine quantizers" if len(quantizers) == len(QUANT) else ", ".join(QUANT[q] for q in quantizers) + " only"
            part = seeded
            seeds_text = "42 and " + ", ".join(str(s) for s in seed_set if s != DEFAULT_DR_SEED)
            records.append({"set": SETS[name], "dr_method": method, "n_seeds": len(seed_set), "seeds": seeds_text, "quantizers": covered, "n_cells": len(part)})
            set_counts.add(len(seed_set))
            ledger.add(
                ("seeds", SETS[name], DR[method].replace("+", "")),
                str(len(seed_set)),
                FILES["seeds"],
                FILTERS["seeds"],
                f"distinct dr_seed per (backbone, k, quantizer) cell, the same in all {len(part)} cells: seeds {seeds_text}; {covered}; k = 64..512",
            )
        if len(set_counts) == 1:
            ledger.add(("seeds", SETS[name]), str(set_counts.pop()), FILES["seeds"], FILTERS["seeds"], "seeds per seeded configuration, identical for every seeded DR method of the set (see the per-method macros)")
    return pd.DataFrame(records)


def configuration_counts(ledger: Ledger, cells: dict[str, pd.DataFrame], subtracted: dict[str, pd.DataFrame]) -> None:
    """The size of the grid (plan §1.4; Ch. 4 request): configurations per backbone,
    counted in every set (the fp32 baseline included), and the mean-subtracted PCA /
    PCA+ROR configurations per backbone and set (run A, run B, NanoBEIR)."""
    totals = {name: frame.groupby("backbone").size() for name, frame in cells.items()}
    sizes = {int(n) for counts in totals.values() for n in counts}
    if len(sizes) != 1:
        raise ValueError(f"configurations per backbone differ between sets or backbones: {sizes}")
    ledger.add(("configurations", "perBackbone"), str(sizes.pop()), ", ".join(FILES[n] for n in cells), "; ".join(FILTERS[n] for n in cells), "cells per backbone (fp32 baseline included), identical for every backbone and set")
    for name, frame in subtracted.items():
        counts = frame[frame["dr_method"].isin(analysis.PCA_METHODS)].groupby("backbone").size()
        if counts.nunique() != 1:
            raise ValueError(f"{name}: mean-subtracted configurations differ between backbones: {counts.to_dict()}")
        source = FILES["nanobeir"] if name == "nanobeir" else FILES["prefreeze"]
        ledger.add(("configurations", "subtracted", SETS[name]), str(int(counts.iloc[0])), source, FILTERS["subtract"], "PCA and PCA+ROR cells scored with the mean subtracted, per backbone (identical for every backbone)")


def is_cell(cells: pd.DataFrame, dr_method: str, dim: int, quant: str) -> pd.Series:
    return (cells["dr_method"] == dr_method) & (cells["target_dim"] == dim) & (cells["quant_method"] == quant)


def results_numbers(
    ledger: Ledger,
    cells: dict[str, pd.DataFrame],
    rows: dict[str, pd.DataFrame],
    beir_seeds: pd.DataFrame,
    paired: pd.DataFrame,
    task_sizes: pd.DataFrame,
) -> None:
    """Macros for the Chapter 5 sentences that compare or count across a table rather
    than read one cell of it (plan §2, notes 5.1-5.6; logging §113). Each was first
    re-derived with plain pandas from the frozen files, independently of this code."""
    from scipy import stats

    beir_file, both = FILES["beir"], FILES["beir"] + " + " + FILES["nanobeir"]

    # 5.1: how much higher NanoBEIR's absolute scores are (T5's two columns).
    base = {name: cells[name][is_cell(cells[name], "none", 0, "none")].set_index("backbone")["score"] for name in ("nanobeir", "beir")}
    gap = (base["nanobeir"] - base["beir"]) * 100
    for side, value in (("min", gap.min()), ("max", gap.max())):
        ledger.add(("baselineGap", "NanoBEIRMinusBEIR", side), pp(value), both, "fp32 baseline of each set (T5)", f"NanoBEIR mean nDCG@10 (13 tasks) minus BEIR mean (15 tasks) per backbone; {side} over backbones; x100")

    # 5.3: is PCA best at fp32? Against truncation and the RP / RS seed means (as F3).
    beir = cells["beir"]
    random = beir_seeds[beir_seeds["quant_method"].eq("none") & beir_seeds["dr_method"].isin(RANDOM_METHODS)]
    random = random.groupby(["backbone", "dr_method", "target_dim"])["retention"].mean()
    verdicts = []
    for backbone in ordered_backbones(beir):
        for dim in DIMS:
            pca = beir[is_cell(beir, "pca", dim, "none") & (beir["backbone"] == backbone)]["retention"].iloc[0]
            truncation = beir[is_cell(beir, "truncate", dim, "none") & (beir["backbone"] == backbone)]["retention"].iloc[0]
            rival = max(truncation, *(random.loc[(backbone, method, dim)] for method in RANDOM_METHODS))
            lead = (pca - rival) * 100
            verdicts.append({"backbone": backbone, "target_dim": dim, "lead": lead})
    verdicts = pd.DataFrame(verdicts)
    filter_ = FILTERS["beir"] + "; RP and RS as the mean over 5 seeds (" + FILES["seeds"] + ")"
    for name, mask in (("ahead", verdicts["lead"] >= TIE), ("tied", verdicts["lead"].abs() < TIE), ("behind", verdicts["lead"] <= -TIE)):
        ledger.add(("pcaFpThreeTwo", name, "count"), str(int(mask.sum())), beir_file, filter_, f"(backbone, k) pairs, of {len(verdicts)}, where PCA-k/fp32 retention minus the best other DR method is >= {TIE} / within {TIE} / <= -{TIE} pp")
    worst = verdicts.loc[verdicts["lead"].idxmin()]
    ledger.add(("pcaFpThreeTwo", "largestDeficit"), pp(-worst["lead"]), beir_file, filter_, f"largest lead of another DR method over PCA at fp32 ({worst['backbone']}, k = {int(worst['target_dim'])}); x100")

    # 5.3 error analysis: PCA-64 per BEIR task, and its rank correlation with corpus size.
    rows_beir = rows["beir"]
    per_task = rows_beir[is_cell(rows_beir, "pca", 64, "none")].groupby("task")["retention"].mean()
    sizes = task_sizes[task_sizes["set"] == "BEIR"].set_index("task_code")["n_documents"]
    ledger.add(("pcaSixFour", "taskRetention", "min"), percent(per_task.min()), beir_file, FILTERS["beir"], f"pca-64/fp32 retention per task, mean over backbones; smallest task ({per_task.idxmin()}); x100")
    ledger.add(("pcaSixFour", "taskRetention", "max"), percent(per_task.max()), beir_file, FILTERS["beir"], f"pca-64/fp32 retention per task, mean over backbones; largest task ({per_task.idxmax()}); x100")
    large = sizes[sizes >= 1e6].index
    for side, value in (("min", per_task[large].min()), ("max", per_task[large].max())):
        ledger.add(("pcaSixFour", "millionCorpora", side), percent(value), beir_file, FILTERS["beir"] + "; tasks with >= 1M documents (T4)", f"pca-64/fp32 retention per task, mean over backbones; {side} over the {len(large)} tasks; x100")
    ledger.add(("pcaSixFour", "millionCorpora", "count"), str(len(large)), "MTEB descriptive statistics (T4)", "BEIR tasks", "tasks with at least one million documents")
    spearman = stats.spearmanr(per_task.loc[sizes.index], np.log10(sizes))[0]
    ledger.add(("pcaSixFour", "taskSizeSpearman"), rho(spearman), beir_file, FILTERS["beir"] + "; corpus sizes from T4 (CQADupstack: mean of its 12 sub-corpora)", "Spearman over the 15 BEIR tasks of pca-64/fp32 retention (mean over backbones) against corpus size")

    # 5.4: who is on the budget frontier beyond 16x compression (F4).
    front = analysis.budget_frontier(beir)
    beyond = front[front["compression_factor"] > 16]
    bits = beyond["bits_per_dim"].astype(int)
    for name, count in (
        ("points", len(beyond)),
        ("PCA", int(beyond["dr_method"].isin(analysis.PCA_METHODS).sum())),
        ("fourBit", int((bits == 4).sum())),
        ("twoBit", int((bits == 2).sum())),
        ("oneBit", int((bits == 1).sum())),
    ):
        ledger.add(("frontier", "beyondSixteen", name), str(count), beir_file, FILTERS["beir"], f"budget-frontier cells (F4) with compression factor > 16, all backbones; count ({name})")
    ledger.add(("frontier", "beyondSixteen", "oneBit", "maxBytes"), integer(beyond[bits == 1]["bytes_per_vector"].max()), beir_file, FILTERS["beir"], "largest bytes per vector of a 1-bit frontier cell beyond 16x")

    # 5.5: would NanoBEIR choose the same configuration per budget? (logging §41.3)
    choice = analysis.budget_choice(paired)
    filter_ = "13 shared datasets; every bytes-per-vector size of each backbone's grid is a budget; best cell at or under it by mean nDCG@10"
    ledger.add(("budgetChoice", "budgets"), str(len(choice)), both, filter_, "number of (backbone, budget) pairs")
    ledger.add(("budgetChoice", "sameShare"), f"{choice['same'].mean() * 100:.0f}", both, filter_, "share of budgets where NanoBEIR picks BEIR's best cell; %")
    ledger.add(("budgetChoice", "regret", "mean"), f"{choice['regret'].mean():.1f}", both, filter_, "BEIR nDCG@10 of BEIR's best minus that of NanoBEIR's pick, mean over budgets; points x100")
    ledger.add(("budgetChoice", "regret", "max"), f"{choice['regret'].max():.1f}", both, filter_, "the same, largest over budgets; points x100")
    ledger.add(("budgetChoice", "regretAboveOne", "count"), str(int((choice["regret"] > 1).sum())), both, filter_, "budgets where that difference exceeds 1 point")

    # 5.6: Impresso against BEIR, and within Impresso by language and query form.
    impresso = cells["impresso"]
    joined = impresso.merge(beir, on=list(analysis.CELL_KEYS), suffixes=("_impresso", "_beir"))
    joined = joined[~is_cell(joined, "none", 0, "none")]
    transfer = joined.groupby("backbone").apply(lambda g: stats.spearmanr(g["retention_beir"], g["retention_impresso"])[0], include_groups=False)
    filter_ = FILTERS["impresso"] + "; " + FILTERS["beir"] + "; baseline cell excluded"
    files = FILES["impresso"] + " + " + beir_file
    for side, value in (("min", transfer.min()), ("max", transfer.max())):
        ledger.add(("impresso", "transferSpearman", side), rho(value), files, filter_, f"Spearman of cell retention BEIR vs Impresso per backbone (188 cells); {side} over backbones")
    above = joined["retention_impresso"] > joined["retention_beir"]
    ledger.add(("impresso", "aboveBEIR", "share"), f"{above.mean() * 100:.0f}", files, filter_, "share of (backbone, cell) pairs whose Impresso retention exceeds their BEIR retention; %")
    lift = joined.assign(lift=(joined["retention_impresso"] - joined["retention_beir"]) * 100).groupby("backbone")["lift"].mean()
    for side, value in (("min", lift.min()), ("max", lift.max())):
        ledger.add(("impresso", "aboveBEIR", side), pp(value), files, filter_, f"Impresso minus BEIR retention, mean over the 188 cells per backbone; {side} over backbones; pp")
    rows_impresso = rows["impresso"]
    baseline = rows_impresso[rows_impresso["kind"] == "baseline"].groupby("task")["main_score"].mean() * 100
    groups = {
        "DE": ["ImpressoCrosslingualDE", "ImpressoMultilingualDE"],
        "FR": ["ImpressoCrosslingualFR", "ImpressoMultilingualFR"],
        "crossLingual": ["ImpressoCrosslingualDE", "ImpressoCrosslingualFR"],
        "sameLanguage": ["ImpressoMultilingualDE", "ImpressoMultilingualFR"],
    }
    for name, tasks in groups.items():
        ledger.add(("impresso", "baseline", name), score(baseline[tasks].mean() / 100), FILES["impresso"], FILTERS["impresso"], f"fp32 nDCG@10, mean over backbones and the tasks {', '.join(tasks)}; x100")
    by_task = rows_impresso[rows_impresso["kind"] != "baseline"].pivot_table(index=list(analysis.CELL_KEYS), columns="task", values="retention")
    by_task = by_task.drop(index=[key for key in by_task.index if key[1] == "none" and key[3] == "none"], errors="ignore")
    for name, (worse, better) in (("language", ("DE", "FR")), ("queryForm", ("crossLingual", "sameLanguage"))):
        difference = (by_task[groups[worse]].mean(axis=1) - by_task[groups[better]].mean(axis=1)) * 100
        ledger.add(("impresso", f"{name}Gap", "median"), pp(difference.median()), FILES["impresso"], FILTERS["impresso"], f"retention of {worse} minus {better} (mean of their two tasks) per (backbone, cell), median over the {len(difference)} pairs; pp")
        ledger.add(("impresso", f"{name}Gap", "share"), f"{(difference < 0).mean() * 100:.0f}", FILES["impresso"], FILTERS["impresso"], f"share of (backbone, cell) pairs where {worse} retains less than {better}; %")
    winners = best_per_budget(impresso)
    at64 = winners[winners["budget"] == 64].set_index("backbone")["retention"]
    beir_pick = impresso[is_cell(impresso, "pca_ror", 256, "equal_count_2")].set_index("backbone")["retention"]
    behind = (at64 - beir_pick.loc[at64.index]) * 100
    ledger.add(("impresso", "budgetSixFour", "beirPickBehind", "max"), pp(behind.max()), files, filter_, "64 B: Impresso retention of Impresso's best cell minus that of BEIR's pick (PCA+ROR-256 / EC-2), largest over backbones; pp")
    ledger.add(("impresso", "budgetSixFour", "otherPick", "count"), str(int((winners[winners["budget"] == 64]["configuration"] != "PCA+ROR-256 / EC-2").sum())), FILES["impresso"], FILTERS["impresso"], "64 B: backbones whose Impresso pick differs from BEIR's (PCA+ROR-256 / EC-2)")


# --- Figures -------------------------------------------------------------------------


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.edgecolor": "#bbbbbb",
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e4e4e4",
            "grid.linewidth": 0.5,
            "legend.frameon": False,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.5,
            "lines.markeredgewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.dpi": 200,
            "figure.facecolor": "white",
        }
    )
    return plt


def panel_grid(plt, n_panels: int, *, height: float, ncols: int = 3, sharey: bool = True):
    nrows = int(np.ceil((n_panels + 1) / ncols))  # one spare cell for the legend
    figure, axes = plt.subplots(nrows, ncols, figsize=(WIDE, height), sharey=sharey, squeeze=False, layout="constrained")
    flat = list(axes.flat)
    for axis in flat[n_panels:]:
        axis.axis("off")
    return figure, flat[:n_panels], flat[n_panels]


def corner_label(axis, text: str, corner: str = "upper left") -> None:
    x, y, ha, va = {
        "upper left": (0.02, 0.97, "left", "top"),
        "upper right": (0.98, 0.97, "right", "top"),
        "lower right": (0.98, 0.03, "right", "bottom"),
    }[corner]
    axis.text(x, y, text, transform=axis.transAxes, ha=ha, va=va, fontsize=8.5, color=INK)


def figure_quantization(cells: pd.DataFrame, ledger: Ledger):
    """F2: quantization alone at native d, BEIR: retention and absolute nDCG@10."""
    plt = pyplot()
    retention = analysis.quantization_only(cells)
    scores = analysis.quantization_only(cells, "score")
    quantizers = [q for q in QUANT_BY_BITS if q != "none" and q in retention.columns]
    position = {"fp16": 0.0, "int8": 0.8, "equal_count_8": 1.2, "int4": 1.8, "equal_count_4": 2.2, "int2": 2.8, "equal_count_2": 3.2, "binary": 4.0}
    backbones = [b for b in BACKBONES if b in retention.index]
    jitter = np.linspace(-0.09, 0.09, len(backbones))
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(WIDE, 3.6), sharex=True, layout="constrained", height_ratios=[1.2, 1])
    for offset, backbone in zip(jitter, backbones):
        x = [position[q] + offset for q in quantizers]
        top.plot(x, retention.loc[backbone, quantizers] * 100, linestyle="none", marker="o", color=COLOURS[backbone], label=BACKBONES[backbone])
        bottom.plot(x, scores.loc[backbone, quantizers] * 100, linestyle="none", marker="o", color=COLOURS[backbone])
        bottom.axhline(scores.loc[backbone, "none"] * 100, color=COLOURS[backbone], linewidth=0.7, linestyle=(0, (3, 2)))
    top.axhline(100, color=GRAY, linewidth=0.8)
    for boundary in (0.4, 1.5, 2.5, 3.6):
        for axis in (top, bottom):
            axis.axvline(boundary, color="#e4e4e4", linewidth=0.6)
    top.set_ylabel("Retention (%)")
    bottom.set_ylabel("nDCG@10")
    bottom.set_xticks([position[q] for q in quantizers])
    bottom.set_xticklabels([QUANT[q] for q in quantizers])
    bottom.set_xlabel("Quantizer at native dimension (bits: 16, 8, 4, 2, 1; dashed: fp32 baseline)")
    top.legend(ncol=len(backbones), loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.2, columnspacing=1.0)
    for quant in quantizers:
        ledger.add(("quantRetention", "BEIR", QUANT[quant], "min"), percent(retention[quant].min()), FILES["beir"], FILTERS["beir"], f"full/{quant} retention, smallest backbone; x100")
        ledger.add(("quantRetention", "BEIR", QUANT[quant], "max"), percent(retention[quant].max()), FILES["beir"], FILTERS["beir"], f"full/{quant} retention, largest backbone; x100")
    return figure


def figure_reduction(cells: pd.DataFrame, seeds: pd.DataFrame, gap: pd.DataFrame):
    """F3: DR alone at fp32, BEIR: one panel per backbone, random methods as seed mean ± std."""
    plt = pyplot()
    retention = analysis.reduction_only(cells)
    baseline = cells[(cells["dr_method"] == "none") & (cells["quant_method"] == "none")].set_index("backbone")["score"]
    natives = analysis.native_dims(cells)
    random = seeds[seeds["quant_method"].eq("none") & seeds["dr_method"].isin(RANDOM_METHODS)]
    summary = random.groupby(["backbone", "dr_method", "target_dim"])["retention"].agg(["mean", "std", "count"])
    backbones = [b for b in BACKBONES if b in retention.index.get_level_values(0)]
    figure, panels, legend_axis = panel_grid(plt, len(backbones), height=4.2)
    for axis, backbone in zip(panels, backbones):
        native = int(natives[backbone])
        for method in ("truncate", "pca"):
            line = retention.loc[(backbone, method)]
            axis.plot(list(DIMS), line[list(DIMS)] * 100, marker=MARKERS[method], color=INK, label=DR_LONG[method], linestyle="-" if method == "pca" else "--")
        for method in RANDOM_METHODS:
            part = summary.loc[(backbone, method)]
            axis.errorbar(part.index, part["mean"] * 100, yerr=part["std"] * 100, marker=MARKERS[method], color=GRAY, linestyle=":" if method == "random_selection" else "-.", capsize=2, label=DR_LONG[method])
        axis.plot([native], [100], marker=MARKERS["none"], color=INK, markersize=8, linestyle="none", label="fp32, no reduction")
        axis.axhline(100, color=LIGHT, linewidth=0.8)
        axis.set_xscale("log", base=2)
        axis.set_xticks(list(DIMS) + [native])
        axis.set_xticklabels([str(d) for d in DIMS] + [f"\n{native}"])
        axis.minorticks_off()
        axis.tick_params(axis="x", labelsize=7)
        corner_label(axis, f"{BACKBONES[backbone]}\nfp32 nDCG@10 {score(baseline[backbone])}", "lower right")
        axis.set_xlabel("$k$")
    for axis in panels[::3]:
        axis.set_ylabel("Retention (%)")
    handles, labels = panels[0].get_legend_handles_labels()
    n_seeds = int(summary["count"].min())
    legend_axis.legend(handles, labels, loc="center left", title=f"RP and RS: mean $\\pm$ std over {n_seeds} seeds", title_fontsize=8, alignment="left")
    return figure


def figure_budget(cells: pd.DataFrame):
    """F4: budget frontier per backbone, BEIR: retention (left) and nDCG@10 (right) vs bytes."""
    plt = pyplot()
    frontier = analysis.budget_frontier(cells)
    baselines = cells[(cells["dr_method"] == "none") & (cells["quant_method"] == "none")].set_index("backbone")
    backbones = ordered_backbones(cells)
    low = float(cells["retention"].min() * 100) - 2
    figure, panels, legend_axis = panel_grid(plt, len(backbones), height=4.6)
    sizes = sorted(cells["bytes_per_vector"].unique())
    ticks = [s for s in (8, 32, 128, 512, 2048) if min(sizes) <= s <= max(sizes)]
    for axis, backbone in zip(panels, backbones):
        own = cells[cells["backbone"] == backbone]
        front = frontier[frontier["backbone"] == backbone].sort_values("bytes_per_vector")
        base = float(baselines.loc[backbone, "score"])
        axis.scatter(own["bytes_per_vector"], own["retention"] * 100, s=5, color=LIGHT, linewidths=0, zorder=1)
        axis.step(front["bytes_per_vector"], front["retention"] * 100, where="post", color=COLOURS[backbone], linewidth=1.4, zorder=2)
        for method, part in front.groupby("dr_method"):
            axis.plot(part["bytes_per_vector"], part["retention"] * 100, linestyle="none", marker=MARKERS[method], color=COLOURS[backbone], markersize=4 if method != "none" else 7, zorder=3)
        for quant, label in (("fp16", "fp16"), ("int8", "int8")):
            cell = own[(own["dr_method"] == "none") & (own["quant_method"] == quant)].iloc[0]
            axis.plot([cell["bytes_per_vector"]], [cell["retention"] * 100], marker="o", markerfacecolor="white", markeredgecolor=COLOURS[backbone], linestyle="none", zorder=4)
        axis.plot([baselines.loc[backbone, "bytes_per_vector"]], [100], marker="*", markersize=9, markerfacecolor="white", markeredgecolor=COLOURS[backbone], linestyle="none", zorder=5)
        axis.set_xscale("log", base=2)
        axis.set_xticks(ticks)
        axis.set_xticklabels([str(t) for t in ticks], fontsize=7)
        axis.minorticks_off()
        axis.set_ylim(low, 104)
        twin = axis.twinx()
        twin.set_ylim(low * base, 104 * base)
        twin.grid(False)
        twin.spines["right"].set_visible(True)
        twin.tick_params(axis="y", labelsize=7, colors=GRAY)
        corner_label(axis, BACKBONES[backbone], "lower right")
        axis.set_xlabel("Bytes per vector")
    for axis in panels[::3]:
        axis.set_ylabel("Retention (%)")
    from matplotlib.lines import Line2D

    n_configurations = cells.groupby("backbone").size().max()
    handles = [Line2D([], [], color=INK, marker=MARKERS["none"], markersize=7, linestyle="none", label="Full (native $d$), quantized")]
    handles += [Line2D([], [], color=INK, marker=MARKERS[m], linestyle="none", label=DR_LONG[m]) for m in ("pca", "pca_ror")]
    handles.append(Line2D([], [], color=INK, marker="*", markersize=9, markerfacecolor="white", linestyle="none", label="Full / fp32 (baseline)"))
    handles.append(Line2D([], [], color=INK, marker="o", markerfacecolor="white", linestyle="none", label="Full / fp16 and Full / int8"))
    handles.append(Line2D([], [], color=LIGHT, marker="o", markersize=3, linestyle="none", label=f"all {n_configurations} configurations"))
    legend_axis.legend(handles=handles, loc="center left", title="Line: best configuration at or below each size\nRight axis: backbone's nDCG@10", title_fontsize=7.5, alignment="left")
    return figure


def figure_transfer(paired: pd.DataFrame, transfer: pd.DataFrame, paired_tasks: pd.DataFrame, sizes: pd.DataFrame, correlation: pd.DataFrame):
    """F5: (a) NanoBEIR vs BEIR retention per configuration; (b) retention change vs corpus size."""
    plt = pyplot()
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDE, 3.0), layout="constrained")
    cells = paired[~((paired["dr_method"] == "none") & (paired["quant_method"] == "none"))]
    for backbone in ordered_backbones(cells):
        own = cells[cells["backbone"] == backbone]
        for method, part in own.groupby("dr_method"):
            left.scatter(part["retention_small"] * 100, part["retention_large"] * 100, s=9, marker=MARKERS[method], color=COLOURS[backbone], alpha=0.8, linewidths=0)
    low = float(min(cells["retention_small"].min(), cells["retention_large"].min()) * 100) - 2
    left.plot([low, 101], [low, 101], color=GRAY, linewidth=0.8, zorder=0)
    left.set_xlabel("Retention on NanoBEIR (%)")
    left.set_ylabel("Retention on BEIR (%)")
    pooled = transfer.set_index("backbone").loc["pooled", "spearman_retention"]
    corner_label(left, f"(a)  $\\rho$ = {rho_label(pooled)}, {len(cells)} configurations")
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=COLOURS[b], marker="o", linestyle="none", label=BACKBONES[b]) for b in ordered_backbones(cells)]
    handles += [Line2D([], [], color=INK, marker=MARKERS[m], linestyle="none", label=DR_LONG[m]) for m in DR if m != "none"]
    # Almost every configuration lies below the diagonal; one column fits the empty corner.
    left.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=6.5, ncol=1, handletextpad=0.1, labelspacing=0.25)

    configs = [name for name, (dr, _, _) in REFERENCE.items() if dr != "none"]
    styles = {
        "PCA-256 / fp32": {"marker": "s", "markerfacecolor": INK},
        "PCA-128 / EC-4": {"marker": "s", "markerfacecolor": "white"},
        "PCA+ROR-256 / EC-2": {"marker": "P", "markerfacecolor": INK},
        "Truncation-128 / fp32": {"marker": "^", "markerfacecolor": INK},
    }
    per_task = paired_tasks.groupby(["config", "task"])["retention_change"].mean().reset_index()
    per_task = per_task.join(sizes["n_documents"], on="task")
    spearman = correlation[correlation["backbone"] == "mean"].set_index("config")["spearman"]
    for config in configs:
        part = per_task[per_task["config"] == config]
        right.plot(part["n_documents"], part["retention_change"] * 100, linestyle="none", color=INK, markersize=5, label=f"{config} ($\\rho$ = {rho_label(spearman[config])})", **styles[config])
    right.axhline(0, color=GRAY, linewidth=0.8)
    right.set_xscale("log")
    right.set_xlabel("Documents in the BEIR corpus")
    right.set_ylabel("Retention, BEIR $-$ NanoBEIR (pp)")
    corner_label(right, "(b)", "upper right")  # the smallest corpora sit at the upper left
    right.legend(loc="lower left", fontsize=6.5)
    return figure


def figure_impresso(impresso_losses: pd.DataFrame, beir_losses: pd.DataFrame):
    """F6: retention of the reference configurations per Impresso task, next to BEIR."""
    plt = pyplot()
    configs = list(REFERENCE)
    x = np.arange(len(configs))
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(WIDE, 3.8), sharex=True, layout="constrained", height_ratios=[1.2, 1])
    styles = {
        "ImpressoCrosslingualDE": {"color": INK, "linestyle": "-", "marker": "o", "markerfacecolor": INK},
        "ImpressoMultilingualDE": {"color": INK, "linestyle": "-", "marker": "o", "markerfacecolor": "white"},
        "ImpressoCrosslingualFR": {"color": INK, "linestyle": "--", "marker": "s", "markerfacecolor": INK},
        "ImpressoMultilingualFR": {"color": INK, "linestyle": "--", "marker": "s", "markerfacecolor": "white"},
    }
    per_task = impresso_losses.groupby(["config", "task"]).agg(retention=("retention", "mean"), score=("score", "mean"))
    for task, style in styles.items():
        part = per_task.xs(task, level="task").loc[configs]
        top.plot(x, part["retention"] * 100, label=IMPRESSO_TASKS[task], **style)
        bottom.plot(x, part["score"] * 100, **style)
    beir = beir_losses.groupby("config").agg(retention=("retention", "mean"), score=("score", "mean")).loc[configs]
    top.plot(x, beir["retention"] * 100, color=GRAY, linestyle=":", marker="D", label="BEIR (15 tasks)")
    bottom.plot(x, beir["score"] * 100, color=GRAY, linestyle=":", marker="D")
    top.axhline(100, color=LIGHT, linewidth=0.8)
    top.set_ylabel("Retention (%)")
    bottom.set_ylabel("nDCG@10")
    bottom.set_xticks(x)
    bottom.set_xticklabels(configs, rotation=20, ha="right", fontsize=7.5)
    top.legend(ncol=3, loc="lower left", fontsize=7)
    return figure


# --- Main ----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--out", type=Path, default=ROOT / "storage" / "thesis")
    parser.add_argument("--no-figures", action="store_true", help="Tables and numbers only (no matplotlib)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    frozen = Frozen(args.frozen)
    output = Output(args.out)
    ledger = Ledger()

    rows = {name: frozen.rows(name) for name in ("nanobeir", "beir", "impresso")}
    impresso_r5 = frozen.rows("impresso", metric="recall_at_5")
    cells = {name: analysis.cell_summary(frame) for name, frame in rows.items()}
    beir_seeds = frozen.seed_cells("beir")
    nano_seeds = frozen.seed_cells("nanobeir")
    for name, frame in rows.items():
        print(f"{name}: {len(frame)} rows, {frame['task'].nunique()} tasks, {len(cells[name])} cells")

    table_backbones(output)
    table_storage(output, cells["beir"])
    task_sizes = table_evaluation_sets(output, frozen)
    table_baselines(output, ledger, rows, impresso_r5)
    gap = prefix_gap_seeds(cells["beir"], beir_seeds)
    table_prefix_gap(output, ledger, gap)
    table_equal_count(output, ledger, cells["beir"])
    table_ror(output, ledger, cells, nano_seeds)
    table_budget(output, ledger, cells)

    small, large = analysis.shared_datasets(rows["nanobeir"], rows["beir"])
    paired = analysis.tier_cells(analysis.cell_summary(small), analysis.cell_summary(large))
    transfer = analysis.rank_transfer(paired)
    scale = analysis.scale_cost(paired)
    table_scale_cost(output, ledger, scale, transfer, paired)
    table_impresso(output, rows["impresso"], impresso_r5)

    gains, subtracted = {}, {}
    for name in ("nanobeir", "beir", "impresso"):
        subtracted[name] = analysis.cell_summary(frozen.subtracted_rows(name))
        gains[name] = pca_mean_gain(cells[name], subtracted[name]).assign(set=name)
    table_pca_mean(output, ledger, gains)
    configuration_counts(ledger, cells, subtracted)
    seed_counts(ledger, {"nanobeir": nano_seeds, "beir": beir_seeds}).to_csv(args.out / "tables" / "seed_counts.csv", index=False)
    pd.concat(gains.values(), ignore_index=True).to_csv(args.out / "tables" / "T12_cells.csv", index=False)

    types = task_type_cells(frozen.frame("nonretrieval"))
    table_task_types(output, ledger, cells["beir"], types)
    noise_floors(ledger, cells, types).to_csv(args.out / "tables" / "noise_floors.csv", index=False)

    pairs = expansion_pairs(frozen, "main_score")
    recall_pairs = expansion_pairs(frozen, "recall_at_5")
    cost = expansion_cost(sorted(pairs["hash"].unique()))
    generations = {record["hash"]: int(record["generation"]) for _, record in cost.iterrows()}
    table_expansion_main(output, ledger, pairs, cost)
    table_expansion(output, ledger, pairs)
    table_expansion_support(output, ledger, pairs, recall_pairs, generations)

    losses = pd.concat(
        [analysis.task_losses(small, REFERENCE).assign(tier="nanobeir"), analysis.task_losses(large, REFERENCE).assign(tier="beir")],
        ignore_index=True,
    )
    paired_tasks = analysis.paired_tiers(losses, "nanobeir", "beir")
    sizes = analysis.corpus_sizes(analysis.task_splits(large))
    correlation = analysis.size_correlation(paired_tasks, sizes, value="retention_change")
    results_numbers(ledger, cells, rows, beir_seeds, paired, task_sizes)
    for config, value in correlation[correlation["backbone"] == "mean"].set_index("config")["spearman"].items():
        if REFERENCE[config][0] != "none" or config == "Full / binary":  # binary: the one quantizer with a size effect
            ledger.add(("sizeCorrelation", config), rho(value), FILES["beir"] + " + " + FILES["nanobeir"], "13 shared datasets; mean over backbones per dataset", "Spearman of retention change (BEIR - NanoBEIR) against log10 BEIR documents")
    paired_tasks.to_csv(args.out / "tables" / "F5b_paired_tasks.csv", index=False)
    correlation.to_csv(args.out / "tables" / "F5b_correlation.csv", index=False)
    paired.to_csv(args.out / "tables" / "F5a_cells.csv", index=False)

    impresso_losses = analysis.task_losses(rows["impresso"], REFERENCE)
    beir_losses = analysis.task_losses(rows["beir"], REFERENCE)
    reference_table = pd.concat(
        [
            impresso_losses.groupby(["config", "task"])[["retention", "score"]].mean().reset_index().assign(set="impresso"),
            beir_losses.groupby("config")[["retention", "score"]].mean().reset_index().assign(task="all", set="beir"),
        ],
        ignore_index=True,
    )
    reference_table.to_csv(args.out / "tables" / "F6_reference.csv", index=False)

    if not args.no_figures:
        output.figure("F2", figure_quantization(cells["beir"], ledger))
        output.figure("F3", figure_reduction(cells["beir"], beir_seeds, gap))
        output.figure("F4", figure_budget(cells["beir"]))
        output.figure("F5", figure_transfer(paired, transfer, paired_tasks, sizes, correlation))
        output.figure("F6", figure_impresso(impresso_losses, beir_losses))

    ledger.write(args.out)
    manifest = {
        "frozen": str(args.frozen),
        "hashes": frozen.hashes,
        "expansion_records": {record["hash"]: record["sha256"] for _, record in cost.iterrows()},
        "filters": FILTERS,
        "reference_configurations": {name: list(value) for name, value in REFERENCE.items()},
        "written": output.written,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(output.written)} files -> {args.out}; {len(ledger.rows)} numbers in numbers.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
