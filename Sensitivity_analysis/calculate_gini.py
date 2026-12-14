"""Six-scenario Gini coefficients across ten expenditure deciles."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SCENARIOS = ("UE1","UE2","UE3","AR1","AR2","AR3")
RESULT_TYPES = ("generation", "emission")
POP = "population_10000"
DECILES = list(range(1,11))
CLUSTERS = ("Megacities", "Extra-large cities", "Large cities", "Medium and small cities")
STAGE_MAP = {
    "Manufacturing": ("Production/kt", "Manufacture/kt"),
    "Use": ("TWP/kt", "MFs/kt", "PMs/kt"),
    "End-of-life": ("Landfill/kt", "Incineration/kt", "Recycling/kt", "Mismanagement/kt"),
}
STAGES = ("Total", *STAGE_MAP)



def scenario_paths(root):
    return {s: root / s / "results" / f"microplastics_2019_{s}.xlsx" for s in SCENARIOS}


def prepare_data(data):
    """Aggregate the nine sources into life-cycle stages."""
    data = data.copy()
    for stage, columns in STAGE_MAP.items():
        data[stage] = data[list(columns)].sum(axis=1)
    data["Total"] = data[list(STAGE_MAP)].sum(axis=1)
    return data


def gini_by_total_order(values, populations, ranking="total"):
    values = np.asarray(values, dtype=float)
    populations = np.asarray(populations, dtype=float)
    valid = populations > 0
    values, populations = values[valid], populations[valid]
    if not len(values):
        return np.nan
    if values.sum() == 0:
        return 0.0

    sort_key = values if ranking == "total" else values / populations
    order = np.argsort(sort_key, kind="stable")
    x = np.r_[0, np.cumsum(populations[order]) / populations.sum()]
    y = np.r_[0, np.cumsum(values[order]) / values.sum()]
    return float(1 - np.sum(np.diff(x) * (y[:-1] + y[1:])))


def summarize_deciles(grouped, context, ranking):
    if grouped.index.tolist() != DECILES:
        raise ValueError(f"{context} - Missing decile")
    if (grouped[POP] <= 0).any():
        raise ValueError(f"{context} - Nonpositive population")
    return {stage: gini_by_total_order(grouped[stage], grouped[POP], ranking) for stage in STAGES}


def calculate(data, context, ranking):
    columns = [POP, *STAGES]
    national = data.groupby("level", sort=True)[columns].sum()
    result = {"National": summarize_deciles(national, f"{context}/National", ranking)}
    for cluster in CLUSTERS:
        by_level = data.loc[data["city_group"] == cluster].groupby("level", sort=True)[columns].sum()
        result[cluster] = summarize_deciles(by_level, f"{context}/{cluster}", ranking)
    return result


def compute_all(root, ranking="total"):
    paths = scenario_paths(root)
    missing = [path for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing files\n" + "\n".join(map(str, missing)))

    results = {}
    for scenario, path in paths.items():
        results[scenario] = {}
        with pd.ExcelFile(path, engine="openpyxl") as book:
            for sheet in RESULT_TYPES:
                context = f"{path.name}/{sheet}"
                if sheet not in book.sheet_names:
                    raise ValueError(f"{context} - Missing worksheet")
                data = prepare_data(book.parse(sheet))
                results[scenario][sheet] = calculate(data, context, ranking)

    return results



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking", choices=["total","per-capita"], default="total")
    ranking = parser.parse_args().ranking
    results = compute_all(BASE_DIR, ranking)
    output = BASE_DIR / f"Gini_{ranking}.xlsx"
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        def save(name, rows):
            df = pd.DataFrame(rows)
            sheet = writer.book.add_worksheet(name)
            sheet.write_row(0, 0, df.columns.tolist())
            for row_number, row in enumerate(df.itertuples(index=False, name=None), 1):
                sheet.write_row(row_number, 0, row)

        national = []
        for stage in STAGES:
            rows = [{"Scenario":s, "Stage":stage, **{k:results[s][k]["National"][stage]
                     for k in RESULT_TYPES}} for s in SCENARIOS]
            save("National_"+stage, rows)
            if stage != "Total":
                national.extend(rows)
        save("National_stages", national)
        for k in RESULT_TYPES:
            for label, stages in (("total", STAGES[:1]), ("stages", STAGES[1:])):
                save(f"City_{label}_{k}", [
                    {"Scenario":s, "Stage":stage, **{c:results[s][k][c][stage] for c in CLUSTERS}}
                    for stage in stages for s in SCENARIOS])
    print(output)


if __name__ == "__main__":
    main()

