"""National tyre wear particle generation by CHFS expenditure decile."""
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


UNIT_FACTOR = 1e-5
PASSENGER = [
    ("small1", [("cityroadA", "M1"), ("ruralroadA", "M2"), ("highwayA", "M3")]),
    ("medium1", [("cityroadB", "M4"), ("ruralroadB", "M5"), ("highwayB", "M6")]),
    ("big1", [("cityroadC", "M7"), ("ruralroadC", "M8"), ("highwayC", "M9")]),
]
TRUCK = [
    ("small2", [("cityroadD", "M10"), ("ruralroadD", "M11"), ("highwayD", "M12")]),
    ("medium2", [("cityroadE", "M13"), ("ruralroadE", "M14"), ("highwayE", "M15")]),
    ("big2", [("cityroadF", "M16"), ("ruralroadF", "M17"), ("highwayF", "M18")]),
]


def point_vehicle(data, vehicle_types):
    total = np.zeros(len(data))
    for count, road_pairs in vehicle_types:
        wear = sum(data[distance].to_numpy(float) * data[factor].to_numpy(float)
                   for distance, factor in road_pairs)
        total += data[count].to_numpy(float) * wear
    return total * data["TCR"].to_numpy(float) * UNIT_FACTOR


def main():
    cities = pd.read_excel(DATA / "2019-TWP.xlsx", sheet_name="City inputs")
    totals = np.array([point_vehicle(cities, PASSENGER).sum(),
                       point_vehicle(cities, TRUCK).sum(),
                       cities["Airplaneinput"].sum()])
    ref = read_shares()
    # Freight uses the arithmetic mean of the 24 category-specific shares.
    shares = np.column_stack([ref["c7009aes"], ref.mean(axis=1), ref["passenger_transport"]])
    shares /= shares.sum(axis=0)
    amounts = shares * totals
    total = amounts.sum(axis=1)
    deciles = pd.DataFrame({
        "Decile": ref.index, "Passenger_share": shares[:, 0],
        "Truck_share": shares[:, 1], "Aircraft_share": shares[:, 2],
        "Passenger_t": amounts[:, 0], "Truck_t": amounts[:, 1],
        "Aircraft_t": amounts[:, 2], "TWP_total_t": total,
        "TWP_share": total / total.sum()
    })
    national = pd.DataFrame({
        "Source": ["Passenger vehicles", "Trucks", "Aircraft", "Total"],
        "TWP_t": np.append(totals, totals.sum()),
        "Allocation": ["c7009aes", "Mean of 24 expenditure shares", "passenger_transport", "All sources"]
    })
    save("2019-TWP-CHFS.xlsx", deciles, national)

if __name__ == "__main__":
    main()
