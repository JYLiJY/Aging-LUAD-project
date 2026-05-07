from __future__ import annotations

import importlib.util

import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
from matplotlib.backends.backend_pdf import PdfPages

from aging_utils import (
    CELLTYPE_MAJOR_MAP,
    DATA_DIR,
    INPUT_H5AD,
    MAJOR_PALETTE,
    PDF_DIR,
    ensure_dirs,
    expression_vector,
    flatten_markers,
    plot_umap_categorical,
    plot_umap_numeric,
    write_table,
)


RESOLUTIONS = [0.5, 1.0, 1.5]
METADATA_COLUMNS = ["Age", "Genotype", "SampleType", "Sex", "Mouse", "ParseLibrary", "cellType"]


def require_leiden() -> None:
    missing = [m for m in ["igraph"] if importlib.util.find_spec(m) is None]
    if missing:
        raise RuntimeError(
            "Leiden clustering requires optional packages missing from this Python "
            f"environment: {', '.join(missing)}. Install with: pip install igraph"
        )


def add_major_celltype(adata) -> None:
    labels = (
        adata.obs["cellType"]
        .astype("string")
        .map(CELLTYPE_MAJOR_MAP)
        .fillna("Unknown")
        .astype("category")
    )
    adata.obs["celltype_major"] = labels


def run_leiden_sweep(adata) -> list[str]:
    require_leiden()
    if "connectivities" not in adata.obsp:
        raise KeyError("Expected author neighbor graph in adata.obsp['connectivities']")
    keys = []
    for res in RESOLUTIONS:
        key = f"leiden_author_res_{str(res).replace('.', '_')}"
        sc.tl.leiden(
            adata,
            resolution=res,
            key_added=key,
            neighbors_key="neighbors",
            random_state=0,
            flavor="igraph",
            directed=False,
            n_iterations=2,
        )
        keys.append(key)
    return keys


def summarize_leiden(adata, leiden_keys: list[str]) -> pd.DataFrame:
    rows = []
    for key in leiden_keys:
        counts = adata.obs[key].value_counts().sort_index()
        for cluster, n_cells in counts.items():
            row = {"resolution_key": key, "cluster": cluster, "n_cells": int(n_cells)}
            for col in ["Age", "Genotype", "SampleType", "cellType", "celltype_major"]:
                top = adata.obs.loc[adata.obs[key] == cluster, col].astype("string").value_counts()
                row[f"top_{col}"] = top.index[0] if len(top) else "NA"
                row[f"top_{col}_fraction"] = float(top.iloc[0] / n_cells) if len(top) else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def marker_pdf_page(pdf: PdfPages, adata, markers: list[str], start: int, n: int = 6) -> None:
    selected = [g for g in markers[start : start + n] if g in adata.var_names]
    if not selected:
        return
    ncols = 3
    nrows = (len(selected) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.6 * nrows))
    axes = [axes] if not isinstance(axes, (list, tuple)) and nrows * ncols == 1 else axes.ravel()
    for ax, gene in zip(axes, selected):
        values = expression_vector(adata, gene)
        plot_umap_numeric(ax, adata, values, title=gene, point_size=0.25)
    for ax in axes[len(selected) :]:
        ax.axis("off")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    adata = ad.read_h5ad(INPUT_H5AD)
    add_major_celltype(adata)
    leiden_keys = run_leiden_sweep(adata)

    obs_out = adata.obs[["celltype_major", *leiden_keys]].copy()
    obs_out.insert(0, "cell_barcode", adata.obs_names)
    write_table(obs_out, DATA_DIR / "02_obs_annotations.tsv")
    write_table(summarize_leiden(adata, leiden_keys), DATA_DIR / "02_leiden_resolution_summary.tsv")

    major_summary = (
        adata.obs.groupby(["celltype_major", "cellType", "Age", "Genotype", "SampleType"], observed=True)
        .size()
        .reset_index(name="n_cells")
    )
    write_table(major_summary, DATA_DIR / "03_celltype_major_summary.tsv")

    with PdfPages(PDF_DIR / "02_author_umap_metadata.pdf") as pdf:
        for col in METADATA_COLUMNS:
            fig, ax = plt.subplots(figsize=(7, 5.5))
            plot_umap_categorical(ax, adata, col, point_size=0.25, alpha=0.6)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    with PdfPages(PDF_DIR / "03_leiden_resolution_sweep.pdf") as pdf:
        for key in leiden_keys:
            fig, ax = plt.subplots(figsize=(7, 5.5))
            plot_umap_categorical(ax, adata, key, point_size=0.25, alpha=0.6)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    with PdfPages(PDF_DIR / "04_major_celltype_annotation.pdf") as pdf:
        for col, palette in [("celltype_major", MAJOR_PALETTE), ("cellType", None)]:
            fig, ax = plt.subplots(figsize=(7, 5.5))
            plot_umap_categorical(ax, adata, col, palette=palette, point_size=0.25, alpha=0.6)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        markers = flatten_markers()
        for start in range(0, len(markers), 6):
            marker_pdf_page(pdf, adata, markers, start)

    print(f"Wrote {DATA_DIR / '02_obs_annotations.tsv'}")
    print(f"Wrote {DATA_DIR / '02_leiden_resolution_summary.tsv'}")
    print(f"Wrote {DATA_DIR / '03_celltype_major_summary.tsv'}")
    print(f"Wrote {PDF_DIR / '02_author_umap_metadata.pdf'}")
    print(f"Wrote {PDF_DIR / '03_leiden_resolution_sweep.pdf'}")
    print(f"Wrote {PDF_DIR / '04_major_celltype_annotation.pdf'}")


if __name__ == "__main__":
    main()
