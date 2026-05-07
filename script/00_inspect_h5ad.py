from __future__ import annotations

import anndata as ad
import pandas as pd

from aging_utils import DATA_DIR, INPUT_H5AD, ensure_dirs, write_table


def add_value_counts(rows: list[dict], obs: pd.DataFrame, column: str) -> None:
    if column not in obs:
        return
    counts = obs[column].astype("string").fillna("NA").value_counts()
    for key, value in counts.items():
        rows.append({"section": f"{column}_counts", "key": key, "value": int(value)})


def add_crosstab(rows: list[dict], obs: pd.DataFrame, a: str, b: str) -> None:
    if a not in obs or b not in obs:
        return
    tab = pd.crosstab(
        obs[a].astype("string").fillna("NA"),
        obs[b].astype("string").fillna("NA"),
        dropna=False,
    )
    for idx in tab.index:
        for col in tab.columns:
            rows.append(
                {
                    "section": f"{a}_x_{b}",
                    "key": f"{idx}|{col}",
                    "value": int(tab.loc[idx, col]),
                }
            )


def main() -> None:
    ensure_dirs()
    adata = ad.read_h5ad(INPUT_H5AD, backed="r")
    rows: list[dict] = [
        {"section": "file", "key": "path", "value": str(INPUT_H5AD)},
        {"section": "shape", "key": "n_cells", "value": int(adata.n_obs)},
        {"section": "shape", "key": "n_genes", "value": int(adata.n_vars)},
        {"section": "structure", "key": "obs_columns", "value": ";".join(adata.obs.columns)},
        {"section": "structure", "key": "var_columns", "value": ";".join(adata.var.columns)},
        {"section": "structure", "key": "layers", "value": ";".join(adata.layers.keys())},
        {"section": "structure", "key": "obsm", "value": ";".join(adata.obsm.keys())},
        {"section": "structure", "key": "obsp", "value": ";".join(adata.obsp.keys())},
        {"section": "structure", "key": "uns", "value": ";".join(adata.uns.keys())},
    ]
    for column in [
        "Age",
        "Genotype",
        "SampleType",
        "Sex",
        "Mouse",
        "Sample",
        "sample",
        "Category",
        "cellType",
        "ParseLibrary",
    ]:
        add_value_counts(rows, adata.obs, column)
    for a, b in [
        ("Age", "Genotype"),
        ("SampleType", "Age"),
        ("cellType", "SampleType"),
        ("cellType", "Age"),
        ("cellType", "Genotype"),
    ]:
        add_crosstab(rows, adata.obs, a, b)
    write_table(pd.DataFrame(rows), DATA_DIR / "00_dataset_summary.tsv")
    adata.file.close()
    print(f"Wrote {DATA_DIR / '00_dataset_summary.tsv'}")


if __name__ == "__main__":
    main()
