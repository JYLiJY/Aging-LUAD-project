from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

from aging_utils import (
    DATA_DIR,
    INPUT_H5AD,
    PDF_DIR,
    ensure_dirs,
    plot_umap_numeric,
    sparse_row_sum,
    write_table,
)


QC_COLUMNS = ["gene_count", "total_counts", "mread_count", "pct_counts_mt", "pct_counts_ribo"]


def add_qc_percentages(adata) -> None:
    matrix = adata.layers["raw_counts"] if "raw_counts" in adata.layers else adata.X
    total = np.asarray(adata.obs["total_counts"], dtype=float)
    total = np.where(total > 0, total, np.nan)
    for flag, out_col in [("mt", "pct_counts_mt"), ("ribo", "pct_counts_ribo")]:
        if flag in adata.var:
            mask = np.asarray(adata.var[flag]).astype(bool)
        else:
            prefix = "mt-" if flag == "mt" else ("Rpl", "Rps")
            if isinstance(prefix, tuple):
                mask = np.array([g.startswith(prefix) for g in adata.var_names])
            else:
                mask = np.array([g.startswith(prefix) for g in adata.var_names])
        adata.obs[out_col] = sparse_row_sum(matrix, mask) / total * 100


def qc_summary_by_sample(obs: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["Sample", "sample", "Age", "Genotype", "SampleType", "Sex", "Mouse", "ParseLibrary"]
    group_cols = [c for c in group_cols if c in obs.columns]
    rows = []
    for keys, sub in obs.groupby(group_cols, observed=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_cells"] = int(sub.shape[0])
        for col in QC_COLUMNS:
            if col in sub:
                row[f"{col}_median"] = float(np.nanmedian(sub[col]))
                row[f"{col}_p05"] = float(np.nanpercentile(sub[col], 5))
                row[f"{col}_p95"] = float(np.nanpercentile(sub[col], 95))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    adata = ad.read_h5ad(INPUT_H5AD)
    add_qc_percentages(adata)
    summary = qc_summary_by_sample(adata.obs)
    write_table(summary, DATA_DIR / "01_qc_summary_by_sample.tsv")

    sns.set_theme(style="whitegrid", context="paper")
    pdf_path = PDF_DIR / "01_qc_overview.pdf"
    with PdfPages(pdf_path) as pdf:
        for group in ["SampleType", "Age", "Genotype"]:
            present = [c for c in QC_COLUMNS if c in adata.obs]
            fig, axes = plt.subplots(1, len(present), figsize=(4.2 * len(present), 4))
            if len(present) == 1:
                axes = [axes]
            for ax, col in zip(axes, present):
                sns.violinplot(data=adata.obs, x=group, y=col, ax=ax, inner="quartile", cut=0)
                ax.set_title(f"{col} by {group}")
                ax.tick_params(axis="x", rotation=30)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        axes = axes.ravel()
        for ax, col in zip(axes, QC_COLUMNS):
            vals = np.asarray(adata.obs[col], dtype=float)
            if col in {"gene_count", "total_counts", "mread_count"}:
                vals = np.log10(vals + 1)
                label = f"log10({col} + 1)"
            else:
                label = col
            ax.hist(vals[np.isfinite(vals)], bins=80, color="#4C78A8", alpha=0.85)
            ax.set_title(label)
        for ax in axes[len(QC_COLUMNS) :]:
            ax.axis("off")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        for col in QC_COLUMNS:
            values = np.asarray(adata.obs[col], dtype=float)
            if col in {"gene_count", "total_counts", "mread_count"}:
                values = np.log10(values + 1)
                title = f"Author UMAP: log10({col} + 1)"
            else:
                title = f"Author UMAP: {col}"
            fig, ax = plt.subplots(figsize=(6, 5))
            plot_umap_numeric(ax, adata, values, title=title)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    print(f"Wrote {DATA_DIR / '01_qc_summary_by_sample.tsv'}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
