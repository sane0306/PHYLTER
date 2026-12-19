"""Read morphology tables without changing character or taxon values."""
from pathlib import Path

import pandas as pd


def read_morphology_matrix(path: str | Path, config: dict) -> pd.DataFrame:
    path = Path(path)
    taxon_col = config.get("taxon_col", "Taxon")
    if path.suffix.lower() in {".csv", ".tsv"}:
        frame = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")
    else:
        sheet = config.get("sheet_name", 0)
        header = config.get("header", 0)
        if header == "auto":
            preview = pd.read_excel(path, sheet_name=sheet, header=None, nrows=20)
            candidates = [index for index, row in preview.iterrows() if row.astype(str).str.strip().eq(taxon_col).any()]
            if not candidates:
                raise ValueError(f"No {taxon_col!r} header in the first 20 rows of {path}.")
            header = candidates[0]
        frame = pd.read_excel(path, sheet_name=sheet, header=header)
    frame.columns = [str(column).strip() for column in frame.columns]
    if taxon_col not in frame.columns:
        raise ValueError(f"Missing taxon column {taxon_col!r} in {path}.")
    return frame
