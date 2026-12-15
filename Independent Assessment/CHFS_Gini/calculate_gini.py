"""Calculate grouped Gini coefficients for CHFS microplastic generation in 2019."""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

BASE_DIR = Path(__file__).resolve().parent
INPUT = BASE_DIR / "data" / "2019-CHFS-life-cycle.xlsx"
OUTPUT = BASE_DIR / "result" / "2019-CHFS-Gini.xlsx"
STAGES = ("Manufacturing", "Use", "End-of-life", "Total")


def gini(values):
    """Sort generation amounts for ten equally weighted expenditure deciles."""
    x = np.sort(np.asarray(values, dtype=float))
    if x.size != 10 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected ten finite, nonnegative amounts.")
    if x.sum() == 0:
        return 0.0
    n = len(x)
    ranks = np.arange(1, n + 1)
    return float(2 * np.sum(ranks * x) / (n * x.sum()) - (n + 1) / n)


def main():
    data = pd.read_excel(INPUT, sheet_name="Generation", index_col="Decile")
    deciles = data.loc[[f"Decile {i}" for i in range(1, 11)]]
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Gini"
    sheet.append(["Stage", "CHFS"])
    for stage in STAGES:
        sheet.append([stage, gini(deciles[f"{stage}/kt"])])
    OUTPUT.parent.mkdir(exist_ok=True)
    workbook.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
