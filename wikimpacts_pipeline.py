"""wikimpacts_pipeline.py
Steps 1-12 of the Wikimpacts vs EM-DAT assignment, following the group's notebook.
Used by BOTH the notebook and the GUI so they always produce the same outputs."""
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

CATEGORY_ORDER = ["Much less", "Less", "Close match", "More", "Much more"]
COLORS = ["#d73027", "#fc8d59", "#4daf4a", "#91bfdb", "#4575b4"]
# impact category -> (Wikimpacts column prefix, EM-DAT column)
IMPACTS = {"Deaths": ("Total_Deaths", "Total Deaths"),
           "Injuries": ("Total_Injuries", "No. Injured"),
           "Affected": ("Total_Affected", "No. Affected"),
           "Homeless": ("Total_Homeless", "No. Homeless"),
           "Damage": ("Total_Damage", "Total Damage ('000 US$)")}
RENAME = {"Start_Date_Month": "Start Month", "Start_Date_Year": "Start Year",
          "End_Date_Month": "End Month", "End_Date_Year": "End Year",
          "Start_Date_Day": "Start Day", "End_Date_Day": "End Day"}


# ---------------- functions from the notebook ----------------
def find_table(names, wanted):
    """Exact table name, ignoring '_' and capitals (avoids picking Insured_Damage for Damage)."""
    key = wanted.replace("_", "").lower()
    return next(n for n in names if n.replace("_", "").lower() == key)

def gid_to_iso_set(gid_text):
    """Original notebook helper: 'USA, MEX.1_1' -> {'USA', 'MEX'}. Only valid for TEXT input."""
    return {g.strip()[:3] for g in str(gid_text).split(",") if g.strip() and g.strip().lower() != "nan"}

def extract_country_codes(gid_value):
    if pd.isna(gid_value):
        return set()
    return set(re.findall(r"\b[A-Z]{3}(?=[._\d]|\b)", str(gid_value)))

def jaccard_distance(A, B):
    union = A.union(B)
    if len(union) == 0:
        return 1.0
    return 1 - len(A.intersection(B)) / len(union)

def compute_date_score(col1, col2, max_diff):
    diff = (col1 - col2).abs()
    score = np.minimum(diff, max_diff) / max_diff
    return score.fillna(1)

def assign_category(x):
    if x <= -0.5: return "Much less"
    elif x <= -0.3: return "Less"
    elif x < 0.3: return "Close match"
    elif x < 0.5: return "More"
    else: return "Much more"

def make_plot(table, category):
    counts = table["Category"].value_counts().reindex(CATEGORY_ORDER, fill_value=0)
    fig = Figure(figsize=(8, 5))
    ax = fig.add_subplot(111)
    ax.bar(counts.index, counts.values, color=COLORS)
    ax.set_xlabel("Relative difference category")
    ax.set_ylabel("Number of events")
    ax.set_title(f"{category} (n = {len(table)} matched events)")
    fig.tight_layout()
    return fig


def run_pipeline(db_path, emdat_path, out_dir, log=print, legacy_distance=False):
    """Run Steps 1-12. Saves CSVs and PNGs in out_dir.
    Returns (EM_DAT_Wikimpacts_comparison, [(category, Figure), ...])."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    save = lambda df, name: df.to_csv(out / f"{name}.csv", index=False)

    # ---- Step 1: load the Wikimpacts tables ----
    log("Step 1: loading Wikimpacts tables...")
    with sqlite3.connect(db_path) as conn:
        names = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)["name"].tolist()
        L1 = pd.read_sql(f'SELECT * FROM "{find_table(names, "TotalSummary")}"', conn)
        L2 = {c: pd.read_sql(f'SELECT * FROM "{find_table(names, "InstancePerAdministrativeAreas" + c)}"', conn)
              for c in IMPACTS}
    log(f"  L1: {L1.shape}")
    save(L1, "L1")
    for c, d in L2.items():
        log(f"  L2_{c}: {d.shape}"); save(d, f"L2_{c}")

    # ---- Step 3: tropical cyclone flood events ----
    log("Step 3: filtering tropical cyclone flood events...")
    L1_TC = L1[L1["Main_Event"] == "Tropical Storm/Cyclone"].copy()
    L1_TC_Flood = L1_TC[L1_TC["Hazards"].str.contains("Flood", na=False)].copy()
    event_ids = L1_TC_Flood["Event_ID"]
    L2_TC_Flood = {c: d[d["Event_ID"].isin(event_ids)].copy() for c, d in L2.items()}
    log(f"  L1_TC: {L1_TC.shape}"); log(f"  L1_TC_Flood: {L1_TC_Flood.shape}")
    save(L1_TC, "L1_TC"); save(L1_TC_Flood, "L1_TC_Flood")
    for c, d in L2_TC_Flood.items():
        log(f"  L2_{c}_TC_Flood: {d.shape}"); save(d, f"L2_{c}_TC_Flood")

    # ---- Step 4: events from 2000 onwards ----
    log("Step 4: filtering events from 2000 onwards...")
    L1_TC_Flood["Start_Date_Year"] = pd.to_numeric(L1_TC_Flood["Start_Date_Year"], errors="coerce")
    L1_TC_Flood_2000 = L1_TC_Flood[L1_TC_Flood["Start_Date_Year"] >= 2000].copy()
    event_ids_2000 = L1_TC_Flood_2000["Event_ID"]
    log(f"  L1_TC_Flood_2000: {L1_TC_Flood_2000.shape}")
    log(f"  First year: {L1_TC_Flood_2000['Start_Date_Year'].min()}, last year: {L1_TC_Flood_2000['Start_Date_Year'].max()}")
    save(L1_TC_Flood_2000, "L1_TC_Flood_2000")
    for c, d in L2_TC_Flood.items():
        d2000 = d[d["Event_ID"].isin(event_ids_2000)].copy()
        log(f"  L2_{c}_TC_Flood_2000: {d2000.shape}"); save(d2000, f"L2_{c}_TC_Flood_2000")

    # ---- Step 5: group EM-DAT by event ----
    log("Step 5: grouping EM-DAT...")
    emdat_path = str(emdat_path)
    df_EM_DAT = pd.read_csv(emdat_path) if emdat_path.lower().endswith(".csv") else pd.read_excel(emdat_path)
    df_EM_DAT["Event_No"] = df_EM_DAT["DisNo."].str[:9]
    df_EM_DAT_sorted = df_EM_DAT.sort_values(["Start Year", "Start Month", "Start Day",
                                              "End Year", "End Month", "End Day"])
    df_EM_DAT_flood = df_EM_DAT_sorted.groupby("Event_No", as_index=False).agg({
        "ISO": set,
        "Start Year": "first", "Start Month": "first", "Start Day": "first",
        "End Year": "last", "End Month": "last", "End Day": "last",
        "Total Deaths": "sum", "No. Injured": "sum", "No. Affected": "sum",
        "No. Homeless": "sum", "Total Damage ('000 US$)": "sum"})
    log(f"  EM_DAT_flood_grouped: {df_EM_DAT_flood.shape}")
    df_EM_DAT_flood.assign(ISO=df_EM_DAT_flood["ISO"].map(lambda s: ",".join(sorted(s)))).to_csv(
        out / "EM_DAT_flood_grouped.csv", index=False)

    # ---- Steps 6-7: pairs, location distance, time scores ----
    log("Steps 6-7: pairing events, distances and time scores...")
    df_Wikimpacts = pd.read_csv(out / "L1_TC_Flood_2000.csv")
    df_Wikimpacts = df_Wikimpacts.rename(columns=RENAME)
    df_Wikimpacts["Start Year"] = pd.to_numeric(df_Wikimpacts["Start Year"], errors="coerce")
    df_Wikimpacts = df_Wikimpacts[df_Wikimpacts["Start Year"] >= 2000].copy()      # 2000+ guard
    df_Wikimpacts = df_Wikimpacts.drop_duplicates(subset=["Event_ID"]).copy()
    log(f"  Wikimpacts events used (2000+, unique Event_ID): {len(df_Wikimpacts)}")
    df_EM_DAT_flood["Start Year"] = pd.to_numeric(df_EM_DAT_flood["Start Year"], errors="coerce")
    df_EM_DAT_flood = df_EM_DAT_flood[df_EM_DAT_flood["Start Year"] >= 2000].copy()  # 2000+ guard
    log(f"  EM-DAT events used (2000+): {len(df_EM_DAT_flood)}")
    df_Wikimpacts["Administrative_Areas_GID"] = df_Wikimpacts["Administrative_Areas_GID"].apply(extract_country_codes)
    df_pairs = pd.merge(df_Wikimpacts, df_EM_DAT_flood, on="Start Year", how="inner",
                        suffixes=("_Wiki", "_EMDAT"))
    log(f"  candidate pairs: {len(df_pairs)}")
    if legacy_distance:
        # exactly what the notebook did: gid_to_iso_set applied to columns that are already sets
        log("  (legacy distance: same as the notebook's original lambda)")
        df_pairs["Location_Distance"] = df_pairs.apply(
            lambda row: jaccard_distance(gid_to_iso_set(row["Administrative_Areas_GID"]),
                                         gid_to_iso_set(row["ISO"])), axis=1)
    else:
        # both columns already hold sets of country codes
        df_pairs["Location_Distance"] = df_pairs.apply(
            lambda row: jaccard_distance(row["Administrative_Areas_GID"], row["ISO"]), axis=1)
    df_pairs["Start_Year_Score"] = compute_date_score(df_pairs["Start Year"], df_pairs["Start Year"], max_diff=1)
    df_pairs["Start_Month_Score"] = compute_date_score(df_pairs["Start Month_Wiki"], df_pairs["Start Month_EMDAT"], max_diff=6)
    df_pairs["Start_Day_Score"] = compute_date_score(df_pairs["Start Day_Wiki"], df_pairs["Start Day_EMDAT"], max_diff=15)
    df_pairs["End_Year_Score"] = compute_date_score(df_pairs["End Year_Wiki"], df_pairs["End Year_EMDAT"], max_diff=1)
    df_pairs["End_Month_Score"] = compute_date_score(df_pairs["End Month_Wiki"], df_pairs["End Month_EMDAT"], max_diff=6)
    df_pairs["End_Day_Score"] = compute_date_score(df_pairs["End Day_Wiki"], df_pairs["End Day_EMDAT"], max_diff=15)

    # ---- Step 8: best match ----
    log("Step 8: selecting the best match per event...")
    df_sorted = df_pairs.sort_values(
        by=["Event_ID", "Start_Year_Score", "Location_Distance", "Start_Month_Score", "Start_Day_Score"],
        ascending=[True, True, True, True, True])
    top_candidates = df_sorted.drop_duplicates(subset=["Event_ID"], keep="first")
    log(f"  before filtering: {len(top_candidates)}")
    best_matches = top_candidates[top_candidates["Location_Distance"] < 1].copy()
    log(f"  matched events: {len(best_matches)} (years {int(best_matches['Start Year'].min())}-{int(best_matches['Start Year'].max())})")
    EM_DAT_Wikimpacts_comparison = best_matches[[
        "Event_ID", "Event_No", "Location_Distance",
        "Start_Year_Score", "Start_Month_Score", "Start_Day_Score",
        "End_Year_Score", "End_Month_Score", "End_Day_Score",
        "Total_Deaths_Min", "Total_Deaths_Max", "Total_Injuries_Min", "Total_Injuries_Max",
        "Total_Affected_Min", "Total_Affected_Max", "Total_Homeless_Min", "Total_Homeless_Max",
        "Total_Damage_Min", "Total_Damage_Max",
        "Total Deaths", "No. Injured", "No. Affected", "No. Homeless", "Total Damage ('000 US$)"]].copy()
    save(EM_DAT_Wikimpacts_comparison, "EM_DAT_Wikimpacts_comparison")

    # ---- Steps 9-12: impact comparison and plots ----
    log("Steps 9-12: comparing impacts and plotting...")
    figs = []
    for cat, (wiki_prefix, em_col) in IMPACTS.items():
        df_comparison = EM_DAT_Wikimpacts_comparison.copy()
        df_comparison[f"Wikimpacts_{cat}"] = (df_comparison[f"{wiki_prefix}_Min"] + df_comparison[f"{wiki_prefix}_Max"]) / 2
        df_comparison[f"EMDAT_{cat}"] = df_comparison[em_col] * (1000 if cat == "Damage" else 1)
        n0 = len(df_comparison)
        table = df_comparison.dropna(subset=[f"Wikimpacts_{cat}", f"EMDAT_{cat}"])
        n1 = len(table)
        table = table[table[f"EMDAT_{cat}"] != 0].copy()
        log(f"  {cat}: {n0} matched -> {n1} with both values -> {len(table)} after EM-DAT zero filter")
        table["Rel_Diff"] = (table[f"Wikimpacts_{cat}"] - table[f"EMDAT_{cat}"]) / table[f"EMDAT_{cat}"]
        table["Category"] = table["Rel_Diff"].apply(assign_category)
        save(table, f"Impact_comparison_{cat}")
        fig = make_plot(table, cat)
        fig.savefig(out / f"EM_DAT_Wikimpacts_{cat}_comparison.png", dpi=300)
        figs.append((cat, fig))
        log(f"  {cat}: {len(table)} matched events")
    log(f"Done. Files are in {out.resolve()}")
    return EM_DAT_Wikimpacts_comparison, figs
