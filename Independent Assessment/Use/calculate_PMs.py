"""National personal care microbeads by CHFS expenditure decile."""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "data"
OUTPUT = BASE_DIR / "result"


def read_shares():
    shares = pd.read_excel(DATA / "2019-CHFS.xlsx", sheet_name="Shares", index_col="Decile").sort_index()
    return shares.div(shares.sum(axis=0), axis=1)


def save(filename, deciles, national):
    OUTPUT.mkdir(exist_ok=True)
    book = Workbook()
    book.remove(book.active)
    for title, table in [("Deciles", deciles), ("National", national)]:
        sheet = book.create_sheet(title)
        sheet.append(list(table.columns))
        for row in table.itertuples(index=False, name=None):
            sheet.append(row)
    book.save(OUTPUT / filename)


PRODUCTS = ["toothpaste", "body_wash", "facial_scrub", "facial_cleanser"]
GROUPS = list(range(1, 11))
CONSUMPTION_COLS = [f"Consumption-{p}" for p in PRODUCTS]
PRICE_COLS = [f"PPUW-{p}" for p in PRODUCTS]
PM_FRACTION_COLS = [f"PMs-{p}" for p in PRODUCTS]
EF_COLS = [f"EF-{p}" for p in PRODUCTS]
GENERATION_COLS = [f"PMs_{p}" for p in PRODUCTS]

CONVERSION_FACTOR = 0.1  # 10^8 CNY / 10^9 mg/t
RINSED_OFF_FRACTION = 0.95


def main():
    tables = pd.read_excel(DATA / "2019-PMs.xlsx", sheet_name=None)
    spending = tables["National spending"].set_index("Product")
    national_consumption = spending.loc[PRODUCTS, "Spending_100m_CNY"].to_numpy(float)
    parameters = tables["Decile parameters"].set_index("Decile").loc[GROUPS]
    shares = read_shares().loc[GROUPS, "personcare"].to_numpy(float)
    consumption_by_group = shares[:, None] * national_consumption[None, :]


    # =========================
    # =========================
    prices = parameters[PRICE_COLS].to_numpy(float)
    pm_fractions = parameters[PM_FRACTION_COLS].to_numpy(float)
    emission_factors = parameters[EF_COLS].to_numpy(float)

    pm_generation = consumption_by_group / prices * pm_fractions * emission_factors * CONVERSION_FACTOR
    group_total = pm_generation.sum(axis=1)
    rinsed_off = group_total * RINSED_OFF_FRACTION

    result = pd.DataFrame({"Decile": GROUPS, "PCPpercent": shares})
    for i, col in enumerate(CONSUMPTION_COLS):
        result[col] = consumption_by_group[:, i]
    for i, col in enumerate(PRICE_COLS):
        result[col] = prices[:, i]
    for i, col in enumerate(GENERATION_COLS):
        result[col] = pm_generation[:, i]
    result["PMs_input_t"] = group_total
    result["PMs_rinsed_off_t"] = rinsed_off
    result["PMs_total_share"] = group_total / group_total.sum()

    national = pd.DataFrame({
        "Product": PRODUCTS + ["Total"],
        "Spending_100m_CNY": np.append(national_consumption, national_consumption.sum()),
        "PMs_input_t": np.append(pm_generation.sum(axis=0), pm_generation.sum()),
        "PMs_rinsed_off_t": np.append(pm_generation.sum(axis=0), pm_generation.sum()) * RINSED_OFF_FRACTION
    })
    save("2019-PMs-CHFS.xlsx", result, national)

if __name__ == "__main__":
    main()
