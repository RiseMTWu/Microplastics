"""Expenditure-to-activity attribution sensitivity analysis for China, 2019. Module units are documented in README.md."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SCENARIOS = ('AR1', 'AR2', 'AR3')
LEVELS = range(1, 11)
CITY_COUNT = 306
KEYS = ["province", "city", "level"]
BASE_COLUMNS = ["city", "city_group", "level", "population_10000", "province"]
PRODUCTION_SOURCES = ("Production", "Manufacture")
WASTE_SOURCES = ("Landfill", "Incineration", "Recycling", "Mismanagement")
SOURCE_COLUMNS = [f"{name}/kt" for name in (*PRODUCTION_SOURCES, "TWP", "MFs", "PMs", *WASTE_SOURCES)]
STAGES = {
    "Manufacturing/kt": ["Production/kt", "Manufacture/kt"],
    "Use/kt": ["TWP/kt", "MFs/kt", "PMs/kt"],
    "End-of-life/kt": [f"{name}/kt" for name in WASTE_SOURCES],
}
def checked(values):
    numbers = pd.to_numeric(values, errors="coerce").astype(float)
    invalid = ~np.isfinite(numbers.to_numpy()) | numbers.lt(0).to_numpy()
    if invalid.any():
        key = numbers.index[np.flatnonzero(invalid)[0]]
        raise ValueError(f"Invalid or negative {values.name} at {key}")
    return numbers


def fraction(values):
    return checked(values).clip(upper=1.0)


def normalize(values):
    denominator = sum(values)
    denominator = denominator.mask(denominator.eq(0), 1.0)
    return [value / denominator for value in values]


def branch(table, *columns):
    return normalize([checked(table[name]) for name in columns])


def vehicle_class(row, vehicle_column, road_letter, first_m):
    vehicle = checked(row[vehicle_column])
    urban = checked(row[f"cityroad{road_letter}"]) * checked(row[f"M{first_m}"])
    rural = checked(row[f"ruralroad{road_letter}"]) * checked(row[f"M{first_m + 1}"])
    highway = checked(row[f"highway{road_letter}"]) * checked(row[f"M{first_m + 2}"])
    return vehicle * (urban + rural + highway)


def calculate_twp(row):
    passenger = (
        vehicle_class(row, "small1", "A", 1)
        + vehicle_class(row, "medium1", "B", 4)
        + vehicle_class(row, "big1", "C", 7)
    )

    truck = (
        vehicle_class(row, "small2", "D", 10)
        + vehicle_class(row, "medium2", "E", 13)
        + vehicle_class(row, "big2", "F", 16)
    )

    passenger_ratio = fraction(row["Car"])
    truck_ratio = fraction(row["Truck"])
    tire_ratio = fraction(row["TCR"])
    airplane = checked(row["Airplaneinput"])

    passenger_twp = passenger * tire_ratio * passenger_ratio * 0.00001
    truck_twp = truck * tire_ratio * truck_ratio * 0.00001
    vehicle_twp = passenger_twp + truck_twp
    total_twp = vehicle_twp + airplane

    # ----------------------------------------------------
    # ----------------------------------------------------

    RTC13, RTC14, RTC15 = branch(row, "TC13", "TC14", "TC15")

    RTC23, RTC24, RTC25 = branch(row, "TC23", "TC24", "TC25")

    BOX3 = RTC13 * vehicle_twp + RTC23 * airplane
    BOX4 = RTC14 * vehicle_twp + RTC24 * airplane
    BOX5 = RTC15 * vehicle_twp + RTC25 * airplane
    soil, ocean, river = use_environment(row, BOX3, BOX4, BOX5)

    values = {
        "TWP": total_twp,
        "vehicle_TWP": vehicle_twp,
        "airplane_TWP": airplane,
        "TWP_soil": soil,
        "TWP_ocean": ocean,
        "TWP_river": river,
        "TWP_environment": soil + ocean + river,
    }
    return values


def use_environment(row, BOX3, BOX4, BOX5):
    RTC314 = fraction(row["TC314"])
    RTC413 = fraction(row["TC413"])

    RTC56, RTC57, RTC58, RTC59 = branch(row, "TC56", "TC57", "TC58", "TC59")

    RTC613 = fraction(row["TC613"])

    RTC710, RTC713 = branch(row, "TC710", "TC713")

    RTC810, RTC813 = branch(row, "TC810", "TC813")

    RTC910, RTC913 = branch(row, "TC910", "TC913")

    RTC1011, RTC1012 = branch(row, "TC1011", "TC1012")

    RTC1114 = fraction(row["TC1114"])

    RTC1315, RTC1316 = branch(row, "TC1315", "TC1316")

    RTC1415, RTC1417 = branch(row, "TC1415", "TC1417")

    RTC1516, RTC1518 = branch(row, "TC1516", "TC1518")

    # ----------------------------------------------------
    # ----------------------------------------------------

    BOX6, BOX7 = BOX5 * RTC56, BOX5 * RTC57
    BOX8, BOX9 = BOX5 * RTC58, BOX5 * RTC59

    BOX10 = BOX7 * RTC710 + BOX8 * RTC810 + BOX9 * RTC910
    BOX11, BOX12 = BOX10 * RTC1011, BOX10 * RTC1012

    BOX13 = BOX7 * RTC713 + BOX8 * RTC813 + BOX9 * RTC913 + BOX6 * RTC613 + BOX4 * RTC413
    BOX14 = BOX11 * RTC1114 + BOX3 * RTC314
    BOX15 = BOX13 * RTC1315 + BOX14 * RTC1415
    BOX16 = BOX13 * RTC1316 + BOX15 * RTC1516
    BOX17 = BOX14 * RTC1417
    BOX18 = BOX15 * RTC1518

    return BOX17, BOX16, BOX18


def calculate_mfs(row):
    population = checked(row["population"])
    synthetic = fraction(row["synthetic fibers"])
    machine = (
        population * synthetic * checked(row["FrequencyMW"])
        * checked(row["Load-MW"]) * checked(row["EF-MW"]) * 0.00001
    )
    hand = (
        population * synthetic * checked(row["FrequencyHW"])
        * checked(row["Load-HW"]) * checked(row["EF-HW"]) * 0.00001
    )
    RTC14, RTC15 = branch(row, "TC14", "TC15")
    RTC23, RTC24, RTC25 = branch(row, "TC23", "TC24", "TC25")
    soil, ocean, river = use_environment(
        row, RTC23 * hand, RTC14 * machine + RTC24 * hand, RTC15 * machine + RTC25 * hand
    )
    return {"MFs": machine + hand, "MFs_environment": soil + ocean + river}


def calculate_pms(row):
    Consumption_yagao = checked(row["Consumption-toothpaste"])
    Consumption_myl = checked(row["Consumption-body_wash"])
    Consumption_msg = checked(row["Consumption-facial_scrub"])
    Consumption_xmn = checked(row["Consumption-facial_cleanser"])

    PCPpercent = fraction(row["PCPpercent"])

    PPUW_yagao = checked(row["PPUW-toothpaste"])
    PPUW_myl = checked(row["PPUW-body_wash"])
    PPUW_msg = checked(row["PPUW-facial_scrub"])
    PPUW_xmn = checked(row["PPUW-facial_cleanser"])

    for price in (PPUW_yagao, PPUW_myl, PPUW_msg, PPUW_xmn):
        if price.eq(0).any():
            raise ValueError(f"Zero unit price {price.name} at {price.index[price.eq(0)][0]}")

    PMs_yagao_percent = fraction(row["PMs-toothpaste"])
    PMs_myl_percent = fraction(row["PMs-body_wash"])
    PMs_msg_percent = fraction(row["PMs-facial_scrub"])
    PMs_xmn_percent = fraction(row["PMs-facial_cleanser"])

    EF_yagao = checked(row["EF-toothpaste"])
    EF_myl = checked(row["EF-body_wash"])
    EF_msg = checked(row["EF-facial_scrub"])
    EF_xmn = checked(row["EF-facial_cleanser"])

    PMs_yagao = Consumption_yagao * PCPpercent / PPUW_yagao * PMs_yagao_percent * EF_yagao * 0.1
    PMs_myl = Consumption_myl * PCPpercent / PPUW_myl * PMs_myl_percent * EF_myl * 0.1
    PMs_msg = Consumption_msg * PCPpercent / PPUW_msg * PMs_msg_percent * EF_msg * 0.1
    PMs_xmn = Consumption_xmn * PCPpercent / PPUW_xmn * PMs_xmn_percent * EF_xmn * 0.1

    Input = PMs_yagao + PMs_myl + PMs_msg + PMs_xmn
    D1 = Input * 0.95

    # ----------------------------------------------------
    # D1 → D2 / D3
    # ----------------------------------------------------

    RTC12, RTC13 = branch(row, "TC12", "TC13")

    D2, D3 = D1 * RTC12, D1 * RTC13

    # ----------------------------------------------------
    # D2 → D11
    # ----------------------------------------------------

    D11_from_D2 = D2 * fraction(row["TC211"])

    # ----------------------------------------------------
    # D3 → D4 / D5 / D6 / D7
    # ----------------------------------------------------

    RTC34, RTC35, RTC36, RTC37 = branch(row, "TC34", "TC35", "TC36", "TC37")

    D4, D5, D6, D7 = D3 * RTC34, D3 * RTC35, D3 * RTC36, D3 * RTC37
    D11_from_D4 = D4 * fraction(row["TC411"])

    # ----------------------------------------------------
    # D5 → D11 / D8
    # ----------------------------------------------------

    RTC511, RTC58 = branch(row, "TC511", "TC58")

    D11_from_D5, D8_from_D5 = D5 * RTC511, D5 * RTC58

    # ----------------------------------------------------
    # D6 → D11 / D8
    # ----------------------------------------------------

    RTC611, RTC68 = branch(row, "TC611", "TC68")

    D11_from_D6, D8_from_D6 = D6 * RTC611, D6 * RTC68

    # ----------------------------------------------------
    # D7 → D11 / D8
    # ----------------------------------------------------

    RTC711, RTC78 = branch(row, "TC711", "TC78")

    D11_from_D7, D8_from_D7 = D7 * RTC711, D7 * RTC78

    # ----------------------------------------------------
    # D8 → D9 / D10
    # ----------------------------------------------------

    D8 = D8_from_D5 + D8_from_D6 + D8_from_D7

    RTC89, RTC810 = branch(row, "TC89", "TC810")

    D9, D10 = D8 * RTC89, D8 * RTC810

    # ----------------------------------------------------
    # D9 → D12
    # ----------------------------------------------------

    D12 = D9 * fraction(row["TC912"])

    # ----------------------------------------------------
    # D11 → D14 / D15
    # ----------------------------------------------------

    D11 = D11_from_D2 + D11_from_D4 + D11_from_D5 + D11_from_D6 + D11_from_D7

    RTC1114, RTC1115 = branch(row, "TC1114", "TC1115")

    D14_from_D11, D15_from_D11 = D11 * RTC1114, D11 * RTC1115

    # ----------------------------------------------------
    # D12 → D13 / D14
    # ----------------------------------------------------

    RTC1213, RTC1214 = branch(row, "TC1213", "TC1214")

    D13, D14_from_D12 = D12 * RTC1213, D12 * RTC1214

    # ----------------------------------------------------
    # D14 → D15 / D16
    # ----------------------------------------------------

    D14 = D14_from_D11 + D14_from_D12

    RTC1415, RTC1416 = branch(row, "TC1415", "TC1416")

    D15 = D15_from_D11 + D14 * RTC1415
    D16 = D14 * RTC1416

    total_environment = D13 + D15 + D16

    values = {
        "PMs_yagao": PMs_yagao,
        "PMs_myl": PMs_myl,
        "PMs_msg": PMs_msg,
        "PMs_xmn": PMs_xmn,
        "Input": Input,
        "D1_rinsed_off": D1,
        "D13_residual_soil": D13,
        "D15_ocean": D15,
        "D16_residual_river": D16,
        "total_environment": total_environment,
    }
    return values


def calculate_production(row):
    initial = {
        "Production": checked(row["pro_cbe/kt"]),
        "Manufacture": checked(row["manu_cbe/kt"])
    }

    A3 = {s: 0.0 for s in PRODUCTION_SOURCES}
    A4 = {s: 0.0 for s in PRODUCTION_SOURCES}
    A5 = {s: 0.0 for s in PRODUCTION_SOURCES}
    A6 = {s: 0.0 for s in PRODUCTION_SOURCES}
    A14 = {s: 0.0 for s in PRODUCTION_SOURCES}
    A15 = {s: 0.0 for s in PRODUCTION_SOURCES}
    A16 = {s: 0.0 for s in PRODUCTION_SOURCES}
    A17 = {s: 0.0 for s in PRODUCTION_SOURCES}
    A18 = {s: 0.0 for s in PRODUCTION_SOURCES}
    A19 = {s: 0.0 for s in PRODUCTION_SOURCES}

    RAG11, RAG12, RTC16 = branch(row, "AG11", "AG12", "TC16")

    G1_prod = initial["Production"] * RAG11
    G2_prod = initial["Production"] * RAG12
    A6["Production"] += initial["Production"] * RTC16

    RTC13, RTC14, RTC15 = branch(row, "TC13", "TC14", "TC15")

    RTC23, RTC24, RTC25 = branch(row, "TC23", "TC24", "TC25")

    A3["Production"] += G1_prod * RTC13 + G2_prod * RTC23
    A4["Production"] += G1_prod * RTC14 + G2_prod * RTC24
    A5["Production"] += G1_prod * RTC15 + G2_prod * RTC25

    RAG21, RAG22, RTC26 = branch(row, "AG21", "AG22", "TC26")

    G1_manu = initial["Manufacture"] * RAG21
    G2_manu = initial["Manufacture"] * RAG22
    A6["Manufacture"] += initial["Manufacture"] * RTC26

    A3["Manufacture"] += G1_manu * RTC13 + G2_manu * RTC23
    A4["Manufacture"] += G1_manu * RTC14 + G2_manu * RTC24
    A5["Manufacture"] += G1_manu * RTC15 + G2_manu * RTC25

    TC315 = fraction(row["TC315"])
    TC414 = fraction(row["TC414"])

    RTC614, RTC615 = branch(row, "TC614", "TC615")

    for source in PRODUCTION_SOURCES:
        A15[source] += A3[source] * TC315
        A14[source] += A4[source] * TC414 + A6[source] * RTC614
        A15[source] += A6[source] * RTC615

    RTC57, RTC58, RTC59, RTC510 = branch(row, "TC57", "TC58", "TC59", "TC510")

    TC714 = fraction(row["TC714"])
    RTC814, RTC811 = branch(row, "TC814", "TC811")
    RTC914, RTC911 = branch(row, "TC914", "TC911")
    RTC1014, RTC1011 = branch(row, "TC1014", "TC1011")
    RTC1112, RTC1113 = branch(row, "TC1112", "TC1113")
    TC1215 = fraction(row["TC1215"])

    for source in PRODUCTION_SOURCES:
        A7, A8 = A5[source] * RTC57, A5[source] * RTC58
        A9, A10 = A5[source] * RTC59, A5[source] * RTC510

        A14[source] += A7 * TC714
        A14[source] += A8 * RTC814 + A9 * RTC914 + A10 * RTC1014

        A11 = A8 * RTC811 + A9 * RTC911 + A10 * RTC1011
        A12 = A11 * RTC1112
        A15[source] += A12 * TC1215

    RTC1417, RTC1418 = branch(row, "TC1417", "TC1418")
    RTC1516, RTC1517 = branch(row, "TC1516", "TC1517")
    RTC1718, RTC1719 = branch(row, "TC1718", "TC1719")

    for source in PRODUCTION_SOURCES:
        A17[source] += A14[source] * RTC1417
        A18[source] += A14[source] * RTC1418
        A16[source] += A15[source] * RTC1516
        A17[source] += A15[source] * RTC1517
        A18[source] += A17[source] * RTC1718
        A19[source] += A17[source] * RTC1719

    total_soil = sum(A16[source] for source in PRODUCTION_SOURCES)
    total_ocean = sum(A18[source] for source in PRODUCTION_SOURCES)
    total_river = sum(A19[source] for source in PRODUCTION_SOURCES)

    values = {f"{source}_MP": initial[source] for source in PRODUCTION_SOURCES}
    values["total_MP"] = initial["Production"] + initial["Manufacture"]

    for source in PRODUCTION_SOURCES:
        values[f"{source}_soil"] = A16[source]
        values[f"{source}_ocean"] = A18[source]
        values[f"{source}_river"] = A19[source]
        values[f"{source}_environment"] = A16[source] + A18[source] + A19[source]

    values["total_soil"] = total_soil
    values["total_ocean"] = total_ocean
    values["total_river"] = total_river
    values["total_environment"] = total_soil + total_ocean + total_river
    return values


def calculate_waste(sheets):
    landfill, inc, rec, mis = (sheets[source] for source in WASTE_SOURCES)
    initial = {
        "Landfill": checked(landfill["Landfill/kt"])
                    * checked(landfill["Landfill-EF"]),

        "Incineration": checked(inc["Incineration/kt"])
                       * checked(inc["Incineration-EF"]),

        "Recycling": checked(rec["Recycling/kt"])
                     * checked(rec["Recycling-EF"]),

        "Mismanagement": checked(mis["Mismanagement/kt"])
                         * checked(mis["Mismanagement-EF"])
    }

    landfill_input = {s: 0.0 for s in WASTE_SOURCES}
    recycle_input = {s: 0.0 for s in WASTE_SOURCES}
    E5 = {s: 0.0 for s in WASTE_SOURCES}
    E6 = {s: 0.0 for s in WASTE_SOURCES}
    E7 = {s: 0.0 for s in WASTE_SOURCES}
    E8 = {s: 0.0 for s in WASTE_SOURCES}

    landfill_input["Landfill"] += initial["Landfill"]
    recycle_input["Recycling"] += initial["Recycling"]

    # ----------------------------------------------------
    # Incineration
    # ----------------------------------------------------
    REG221, REG222 = branch(inc, "EG221", "EG222")

    G21 = initial["Incineration"] * REG221
    G22 = initial["Incineration"] * REG222

    RGE211, RGE213 = branch(inc, "GE211", "GE213")

    landfill_input["Incineration"] += G21 * RGE211
    recycle_input["Incineration"] += G21 * RGE213

    RGG2223, RGG2224, RTC28 = branch(inc, "GG2223", "GG2224", "TC28")

    G23 = G22 * RGG2223
    G24 = G22 * RGG2224
    E8["Incineration"] += G22 * RTC28

    RGE231, RGE233 = branch(inc, "GE231", "GE233")

    landfill_input["Incineration"] += G23 * RGE231
    recycle_input["Incineration"] += G23 * RGE233
    E7["Incineration"] += G24 * fraction(inc["TC27"])

    # ----------------------------------------------------
    # Recycling
    # ----------------------------------------------------
    REG331, REG332, RTC38 = branch(rec, "EG331", "EG332", "TC38")

    GE311 = fraction(rec["GE311"])

    RTC35, RTC36, RTC37 = branch(rec, "TC35", "TC36", "TC37")

    for source in WASTE_SOURCES:
        G31 = recycle_input[source] * REG331
        G32 = recycle_input[source] * REG332

        E8[source] += recycle_input[source] * RTC38
        landfill_input[source] += G31 * GE311
        E5[source] += G32 * RTC35
        E6[source] += G32 * RTC36
        E7[source] += G32 * RTC37

    # ----------------------------------------------------
    # Landfill
    # ----------------------------------------------------
    EG11 = fraction(landfill["EG11"])

    RTC15, RTC16, RTC17 = branch(landfill, "TC15", "TC16", "TC17")

    for source in WASTE_SOURCES:
        G1 = landfill_input[source] * EG11
        E5[source] += G1 * RTC15
        E6[source] += G1 * RTC16
        E7[source] += G1 * RTC17

    # ----------------------------------------------------
    # Mismanagement
    # ----------------------------------------------------
    RTC45, RTC46, RTC47 = branch(mis, "TC45", "TC46", "TC47")

    E5["Mismanagement"] += initial["Mismanagement"] * RTC45
    E6["Mismanagement"] += initial["Mismanagement"] * RTC46
    E7["Mismanagement"] += initial["Mismanagement"] * RTC47

    # ----------------------------------------------------
    # ----------------------------------------------------
    TC517 = fraction(landfill["TC517"])
    TC616 = fraction(landfill["TC616"])

    RTC816, RTC817 = branch(inc, "TC816", "TC817")

    E16 = {s: 0.0 for s in WASTE_SOURCES}
    E17 = {s: 0.0 for s in WASTE_SOURCES}

    for source in WASTE_SOURCES:
        E17[source] += E5[source] * TC517
        E16[source] += E6[source] * TC616
        E16[source] += E8[source] * RTC816
        E17[source] += E8[source] * RTC817

    # ----------------------------------------------------
    # Wastewater treatment
    # ----------------------------------------------------
    RTC79, RTC710, RTC711, RTC712 = branch(landfill, "TC79", "TC710", "TC711", "TC712")

    TC916 = fraction(landfill["TC916"])

    RTC1013, RTC1016 = branch(landfill, "TC1013", "TC1016")

    RTC1113, RTC1116 = branch(landfill, "TC1113", "TC1116")

    RTC1213, RTC1216 = branch(landfill, "TC1213", "TC1216")

    RTC1314, RTC1315 = branch(landfill, "TC1314", "TC1315")

    TC1417 = fraction(landfill["TC1417"])

    for source in WASTE_SOURCES:
        E9 = E7[source] * RTC79
        E10 = E7[source] * RTC710
        E11 = E7[source] * RTC711
        E12 = E7[source] * RTC712

        E16[source] += E9 * TC916

        E13 = (
            E10 * RTC1013
            + E11 * RTC1113
            + E12 * RTC1213
        )

        E16[source] += (
            E10 * RTC1016
            + E11 * RTC1116
            + E12 * RTC1216
        )

        E14 = E13 * RTC1314
        E17[source] += E14 * TC1417

    # ----------------------------------------------------
    # Final fate
    # ----------------------------------------------------
    RTC1619, RTC1620 = branch(landfill, "TC1619", "TC1620")

    RTC1718, RTC1719 = branch(landfill, "TC1718", "TC1719")

    RTC1920, RTC1921 = branch(landfill, "TC1920", "TC1921")

    soil, ocean, river = {}, {}, {}

    for source in WASTE_SOURCES:
        E19_aquatic = E16[source] * RTC1619
        E20_aquatic = E16[source] * RTC1620

        soil[source] = E17[source] * RTC1718
        E19_soil = E17[source] * RTC1719
        E19 = E19_aquatic + E19_soil

        ocean[source] = E20_aquatic + E19 * RTC1920
        river[source] = E19 * RTC1921

    total_soil = sum(soil[source] for source in WASTE_SOURCES)
    total_ocean = sum(ocean[source] for source in WASTE_SOURCES)
    total_river = sum(river[source] for source in WASTE_SOURCES)

    values = {f"{source}_MP": initial[source] for source in WASTE_SOURCES}

    for source in WASTE_SOURCES:
        values[f"{source}_soil"] = soil[source]
        values[f"{source}_ocean"] = ocean[source]
        values[f"{source}_river"] = river[source]
        values[f"{source}_environment"] = soil[source] + ocean[source] + river[source]

    values["total_soil"] = total_soil
    values["total_ocean"] = total_ocean
    values["total_river"] = total_river
    values["total_environment"] = total_soil + total_ocean + total_river
    return values

def align(table, base, label):
    missing = base.index.difference(table.index)
    extra = table.index.difference(base.index)
    if len(missing) or len(extra):
        raise ValueError(f"{label} key mismatch. Missing {list(missing[:5])}, extra  {list(extra[:5])}")
    return table.reindex(base.index)

def module_result(values, base):
    frame = pd.DataFrame(values, index=base.index)
    return frame


def combine_lifecycle(base, production, twp, mfs, pms, waste):
    tables = {}
    for name, suffix, twp_key, mfs_key, pms_key in (
        ("generation", "MP", "TWP", "MFs", "D1_rinsed_off"),
        ("emission", "environment", "TWP_environment", "MFs_environment", "total_environment"),
    ):
        result = base[BASE_COLUMNS].copy()
        for source in PRODUCTION_SOURCES:
            result[f"{source}/kt"] = production[f"{source}_{suffix}"]
        result["TWP/kt"] = twp[twp_key] / 1000
        result["MFs/kt"] = mfs[mfs_key] / 1000
        result["PMs/kt"] = pms[pms_key] / 1000
        for source in WASTE_SOURCES:
            result[f"{source}/kt"] = waste[f"{source}_{suffix}"]
        result["Total/kt"] = result[SOURCE_COLUMNS].sum(axis=1)
        tables[name] = result.reset_index(drop=True)
    return tables


def summarize(results):
    tables = {}
    for label, keys in (("national", []), ("national_deciles", ["level"]), ("group_deciles", ["city_group", "level"])):
        source_parts, stage_parts = [], []
        for name, data in results.items():
            grouped = (
                data.groupby(keys, as_index=False, dropna=False)[SOURCE_COLUMNS].sum()
                if keys else pd.DataFrame([data[SOURCE_COLUMNS].sum()])
            )
            grouped["Total/kt"] = grouped[SOURCE_COLUMNS].sum(axis=1)
            grouped.insert(0, "measure", "generation" if name == "generation" else "emission")
            stages = grouped[["measure", *keys]].copy()
            for stage, sources in STAGES.items():
                stages[stage] = grouped[sources].sum(axis=1)
            stages["Total/kt"] = stages[list(STAGES)].sum(axis=1)
            source_parts.append(grouped)
            stage_parts.append(stages)
        tables[f"{label}_sources"] = pd.concat(source_parts, ignore_index=True)
        tables[f"{label}_stages"] = pd.concat(stage_parts, ignore_index=True)
    return tables




def index(frame):
    df = frame.copy()
    for k in ["city", "province"]:
        df[k] = df[k].str.strip()
        if df[k].isna().any() or df[k].eq("").any():
            raise ValueError(f"Empty {k}")
    if not df.level.isin(LEVELS).all() or len(df) != 3060 or len(df[["province","city"]].drop_duplicates()) != 306:
        raise ValueError("Expected 306 cities and ten expenditure deciles.")
    return df.set_index(KEYS, drop=False, verify_integrity=True)


def run(scenario, data=BASE_DIR):
    directory = data / scenario

    def read(filename):
        return index(pd.read_excel(directory / filename, engine="openpyxl"))

    print(f"Running {scenario}")
    base = read("2019-manufacturing.xlsx")
    if base.city_group.isna().any() or base.groupby(level=["province","city"]).city_group.nunique().ne(1).any():
        raise ValueError("Missing or inconsistent city group.")

    def get(filename):
        return align(read(filename), base, filename)

    fibres = get("2019-MFs.xlsx")
    base["population_10000"] = checked(fibres.population)
    sheets = pd.read_excel(directory / "2019-end_of_life.xlsx",
                           sheet_name=list(WASTE_SOURCES), engine="openpyxl")
    waste = {key: align(index(sheets[key]), base, key) for key in WASTE_SOURCES}
    modules = {
        "prod_manu_kt": calculate_production(base),
        "TWP_t": calculate_twp(get("2019-TWP.xlsx")),
        "MFs_t": calculate_mfs(fibres),
        "PMs_t": calculate_pms(get("2019-PMs.xlsx")),
        "waste_kt": calculate_waste(waste),
    }
    results = {k: module_result(v, base) for k,v in modules.items()}
    life = combine_lifecycle(base, results["prod_manu_kt"], results["TWP_t"],
                               results["MFs_t"], results["PMs_t"], results["waste_kt"])
    tables = {**life, **summarize(life)}
    for name, frame in results.items():
        tables[name] = pd.concat([base[BASE_COLUMNS], frame], axis=1).reset_index(drop=True)
    output = data / scenario / "results"
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"microplastics_2019_{scenario}.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        for name, frame in tables.items():
            sheet = writer.book.add_worksheet(name)
            sheet.write_row(0, 0, frame.columns.tolist())
            for row_number, row in enumerate(frame.itertuples(index=False, name=None), 1):
                sheet.write_row(row_number, 0, row)
    print(path)
    print(tables["national_stages"].to_string(index=False))
    return tables



INPUTS = ("2019-manufacturing.xlsx", "2019-TWP.xlsx", "2019-MFs.xlsx",
          "2019-PMs.xlsx", "2019-end_of_life.xlsx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="*", help="Optional list of scenario names")
    args = parser.parse_args()
    selected = args.scenarios or SCENARIOS
    for scenario in selected:
        if scenario not in SCENARIOS:
            parser.error(f"Unknown scenario {scenario}. Choose from {SCENARIOS}")
        missing = [name for name in INPUTS if not (BASE_DIR / scenario / name).is_file()]
        if missing:
            parser.error(f"{scenario} missing inputs: {missing}")
    for scenario in selected:
        run(scenario)


if __name__ == "__main__":
    main()
