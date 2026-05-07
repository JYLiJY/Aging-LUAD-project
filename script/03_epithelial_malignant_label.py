from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from aging_utils import (
    CELLTYPE_MAJOR_MAP,
    DATA_DIR,
    INPUT_H5AD,
    MAJOR_PALETTE,
    PDF_DIR,
    ensure_dirs,
    expression_vector,
    plot_umap_categorical,
    plot_umap_numeric,
    write_table,
)


MALIGNANT_CELLTYPES = {"AT1", "AT2", "AT1.AT2"}
EPI_CELLTYPES = {"AT1", "AT2", "AT1.AT2", "Ciliated", "Secretory"}


def add_major_and_malignant_status(adata) -> None:
    if "celltype_major" not in adata.obs:
        adata.obs["celltype_major"] = (
            adata.obs["cellType"].astype("string").map(CELLTYPE_MAJOR_MAP).fillna("Unknown")
        )
    cell_type = adata.obs["cellType"].astype("string")
    sample_type = adata.obs["SampleType"].astype("string")
    status = pd.Series("Other", index=adata.obs_names, dtype="object")
    status[cell_type.isin(EPI_CELLTYPES)] = "Epithelial"
    status[cell_type.isin(MALIGNANT_CELLTYPES) & (sample_type == "cancer")] = "Malignant epithelial"
    status[adata.obs["celltype_major"].astype("string") == "Unknown"] = "Unknown"
    adata.obs["epi_malignant_status"] = pd.Categorical(
        status,
        categories=["Malignant epithelial", "Epithelial", "Other", "Unknown"],
        ordered=True,
    )


def merge_cluster_annotations(adata) -> None:
    path = DATA_DIR / "02_obs_annotations.tsv"
    if not path.exists():
        return
    ann = pd.read_csv(path, sep="\t", index_col="cell_barcode")
    ann = ann.reindex(adata.obs_names)
    for col in ann.columns:
        adata.obs[col] = ann[col].astype("category")


def main() -> None:
    ensure_dirs()
    adata = ad.read_h5ad(INPUT_H5AD)
    merge_cluster_annotations(adata)
    add_major_and_malignant_status(adata)

    summary = (
        adata.obs.groupby(
            ["epi_malignant_status", "celltype_major", "cellType", "Age", "Genotype", "SampleType"],
            observed=True,
        )
        .size()
        .reset_index(name="n_cells")
    )
    write_table(summary, DATA_DIR / "04_epithelial_malignant_summary.tsv")

    palette = {
        "Malignant epithelial": MAJOR_PALETTE["Malignant epithelial"],
        "Epithelial": MAJOR_PALETTE["Epithelial"],
        "Other": "#9E9E9E",
        "Unknown": MAJOR_PALETTE["Unknown"],
    }
    with PdfPages(PDF_DIR / "05_epithelial_malignant_annotation.pdf") as pdf:
        for col, pal in [
            ("epi_malignant_status", palette),
            ("celltype_major", MAJOR_PALETTE),
            ("SampleType", None),
            ("Age", None),
            ("Genotype", None),
        ]:
            fig, ax = plt.subplots(figsize=(7, 5.5))
            plot_umap_categorical(ax, adata, col, palette=pal, point_size=0.25, alpha=0.6)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        for gene in ["Epcam", "Krt18", "Krt19", "Sftpc", "Sftpa1", "Mki67", "Top2a"]:
            fig, ax = plt.subplots(figsize=(6, 5))
            plot_umap_numeric(ax, adata, expression_vector(adata, gene), title=gene, point_size=0.25)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    out_h5ad = DATA_DIR / "aging_author_umap_annotated.h5ad"
    adata.write_h5ad(out_h5ad)
    print(f"Wrote {DATA_DIR / '04_epithelial_malignant_summary.tsv'}")
    print(f"Wrote {PDF_DIR / '05_epithelial_malignant_annotation.pdf'}")
    print(f"Wrote {out_h5ad}")


if __name__ == "__main__":
    main()
