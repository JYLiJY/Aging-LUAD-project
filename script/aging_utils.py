from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
INPUT_H5AD = ROOT / "GSE297023_Aging_Parse_All_Samples.h5ad"
DATA_DIR = ROOT / "data"
PDF_DIR = ROOT / "output" / "pdf"


CELLTYPE_MAJOR_MAP = {
    "AM": "Myeloid",
    "cDC1": "Myeloid",
    "maDC": "Myeloid",
    "iMON": "Myeloid",
    "Mast": "Myeloid",
    "AT1": "Epithelial",
    "AT2": "Epithelial",
    "AT1.AT2": "Epithelial",
    "Ciliated": "Epithelial",
    "Secretory": "Epithelial",
    "Endothelial": "Endothelial",
    "LEC": "Endothelial",
    "AF2": "Stromal",
    "ASMC": "Stromal",
    "Pericyte": "Stromal",
    "Mesothelial": "Stromal",
    "TLymphocytes": "T/NK cell",
    "B": "B cell",
}

MAJOR_ORDER = [
    "Malignant epithelial",
    "Epithelial",
    "Myeloid",
    "Endothelial",
    "Stromal",
    "T/NK cell",
    "B cell",
    "Unknown",
]

MAJOR_PALETTE = {
    "Malignant epithelial": "#C0392B",
    "Epithelial": "#2ECC71",
    "Myeloid": "#7F3C8D",
    "Endothelial": "#F4D03F",
    "Stromal": "#F1948A",
    "T/NK cell": "#E67E22",
    "B cell": "#00B0F0",
    "Unknown": "#BDBDBD",
}

MARKER_SETS = {
    "Epithelial": ["Epcam", "Krt18", "Krt19", "Sftpc", "Sftpa1"],
    "Myeloid": ["Ptprc", "Adgre1", "Cd68", "Lyz2"],
    "T/NK": ["Cd3d", "Cd3e", "Nkg7"],
    "B cell": ["Cd79a", "Ms4a1"],
    "Endothelial": ["Pecam1", "Cdh5", "Vwf"],
    "Stromal": ["Col1a1", "Col3a1", "Dcn"],
    "Cycling": ["Mki67", "Top2a"],
}


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def as_series(values, index: pd.Index, name: str) -> pd.Series:
    return pd.Series(np.asarray(values), index=index, name=name)


def sparse_row_sum(matrix, mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return np.zeros(matrix.shape[0], dtype=float)
    subset = matrix[:, mask]
    if sparse.issparse(subset):
        return np.asarray(subset.sum(axis=1)).ravel()
    return np.asarray(subset).sum(axis=1)


def get_umap(adata) -> np.ndarray:
    if "X_umap" not in adata.obsm:
        raise KeyError("Expected author UMAP in adata.obsm['X_umap']")
    return np.asarray(adata.obsm["X_umap"])


def plot_umap_categorical(
    ax,
    adata,
    column: str,
    *,
    palette: dict[str, str] | None = None,
    point_size: float = 0.35,
    alpha: float = 0.65,
    title: str | None = None,
) -> None:
    coords = get_umap(adata)
    values = adata.obs[column].astype("string").fillna("NA")
    levels = list(pd.unique(values))
    if column == "celltype_major":
        levels = [x for x in MAJOR_ORDER if x in set(levels)] + [
            x for x in levels if x not in MAJOR_ORDER
        ]
    cmap = plt.get_cmap("tab20")
    for i, level in enumerate(levels):
        mask = values.to_numpy() == level
        color = palette.get(level) if palette else cmap(i % 20)
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=point_size,
            c=[color],
            alpha=alpha,
            linewidths=0,
            rasterized=True,
            label=level,
        )
    ax.set_title(title or column)
    ax.set_xlabel("UMAP_1")
    ax.set_ylabel("UMAP_2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        markerscale=8,
        fontsize=7,
    )


def plot_umap_numeric(
    ax,
    adata,
    values,
    *,
    title: str,
    point_size: float = 0.35,
    alpha: float = 0.75,
    cmap: str = "viridis",
    vmax_quantile: float = 0.99,
) -> None:
    coords = get_umap(adata)
    arr = np.asarray(values, dtype=float)
    vmax = np.nanquantile(arr, vmax_quantile) if np.isfinite(arr).any() else None
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=point_size,
        c=arr,
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        alpha=alpha,
        linewidths=0,
        rasterized=True,
    )
    ax.set_title(title)
    ax.set_xlabel("UMAP_1")
    ax.set_ylabel("UMAP_2")
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)


def expression_vector(adata, gene: str, layer: str = "log1p_norm_median") -> np.ndarray:
    if gene not in adata.var_names:
        raise KeyError(gene)
    idx = int(np.where(adata.var_names == gene)[0][0])
    matrix = adata.layers[layer] if layer in adata.layers else adata.X
    vec = matrix[:, idx]
    if sparse.issparse(vec):
        return np.asarray(vec.toarray()).ravel()
    return np.asarray(vec).ravel()


def flatten_markers(marker_sets: dict[str, Iterable[str]] = MARKER_SETS) -> list[str]:
    seen: set[str] = set()
    markers: list[str] = []
    for genes in marker_sets.values():
        for gene in genes:
            if gene not in seen:
                markers.append(gene)
                seen.add(gene)
    return markers
