# -*- coding: utf-8 -*-
# -----------------------------------------------------------
# Grafice ALL transfers (paid + free) — FRF 2024/25
# Dep: pandas, numpy, matplotlib (fara seaborn)
# Ruleaza: python generate_all_transfer_charts.py
# -----------------------------------------------------------

import os, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

# ======================= CONFIG =======================
TRANSFERS_ONLY = "players_stats_transfers_only_from_list.csv"  # doar transferatii
ALL_PLAYERS    = "players_stats_init.csv"                      # toti jucatorii (baseline)
POSSIBLE_AGG   = "transfers_agg_metrics.csv"                   # daca exista, e refolosit
OUT_DIR        = "out_all"

MIN_MINUTES = 360                    # prag eligibilitate (≈4 meciuri)
HIT_Z, MISS_Z = +0.50, -0.50        # praguri pentru HIT / MISS
TOP_ANN = 12                         # cate etichete in scattere

os.makedirs(OUT_DIR, exist_ok=True)

# ======= lista „paid” (cum ai dat-o) — pentru mapping fee =======
PAID_LIST = r"""
Daniel Bîrligea – €2.00m (de la CFR Cluj) 
Transfermarkt

Marius Ștefănescu – €1.30m (de la Sepsi) 
Transfermarkt

Ionuț Cercel – €500k (de la Farul) 
Transfermarkt

Alexandru Stoian – €500k (de la Farul) 
Transfermarkt

Jordan Gele – €300k (de la Unirea Slobozia) 
Transfermarkt

William Baeten – €300k (de la FC U Craiova 1948) 
Transfermarkt

Daniel Popa – €300k (de la U Cluj) 
Transfermarkt

Lukas Zima – €250k (de la Petrolul) 
Transfermarkt

Mihai Popescu – €250k (de la Farul) 
Transfermarkt

Juri Cisotti – €200k (de la Oțelul) 
Transfermarkt

Andrei Gheorghiță – taxă împrumut €120k (de la Poli Iași) 
Transfermarkt

FC Rapid 1923

Timotej Jambor – €1.00m (de la Žilina) 
Transfermarkt

Tobias Christensen – €700k (de la Fehérvár) 
Transfermarkt

Rareș Pop – €700k (de la UTA) 
Transfermarkt

Jakub Hromada – €500k (de la Slavia Praga) 
Transfermarkt

Constantin Grameni – €400k (de la Farul) 
Transfermarkt

Alexandru Pașcanu – €350k (de la Ponferradina) 
Transfermarkt

Filip Blažek – €250k (de la Baník Ostrava) 
Transfermarkt

Diogo Mendes – €200k (de la Marítimo) 
Transfermarkt

Kader Keita – taxă împrumut €200k (de la CFR Cluj) 
Transfermarkt

Elvir Koljić – €100k (de la CS U Craiova) 
Transfermarkt

Denis Ciobotariu – €50k (de la Sepsi) 
Transfermarkt

CFR Cluj

Louis Munteanu – €2.30m (de la Fiorentina) 
Transfermarkt

Luka Gojković – €150k (de la Javor-Matiš) 
Transfermarkt

Franz Stolz – €50k (de la Genoa – împrumut GK; fee indicat ca €50k) 
Transfermarkt

CS Universitatea Craiova

Denil Maldonado – €500k (de la Everton Viña del Mar) 
Transfermarkt

Jovo Lukić – €400k (de la Borac Banja Luka) 
Transfermarkt

Carlos Mora – €340k (de la LD Alajuelense) 
Transfermarkt

Dinamo

Alexandru Pop – €125k (de la Oțelul) 
Transfermarkt

Alexandru Roșca – €100k (de la CSC 1599 Șelimbăr) 
Transfermarkt

Andrei Mărginean – taxă împrumut €30k (de la Sassuolo) 
Transfermarkt

UTA Arad

Marinos Tzionis – €100k (de la Čukarički) 
Transfermarkt

FCV Farul Constanța

Fabinho – sumă nedivulgată (de la Mafra) 
Transfermarkt

George Merloi – sumă nedivulgată (de la FC Voluntari)
"""

# ======================= HELPERS =======================
def strip_diacritics(s):
    if s is None: return ""
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))

def norm_name(s):
    s = strip_diacritics(str(s)).lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def parse_paid_list(text):
    rows = []
    for line in text.splitlines():
        t = line.strip()
        if not t or t.lower() == "transfermarkt":
            continue
        if "–" in t and ("€" in t or "sumă nedivulgată" in t.lower()):
            name = t.split("–")[0].strip()
            fee = None
            m = re.search(r"€\s*([0-9]+(?:\.[0-9]+)?)\s*([mk])", t, flags=re.IGNORECASE)
            if m:
                val = float(m.group(1)); mult = m.group(2).lower()
                fee = val * (1_000_000 if mult=="m" else 1_000)
            rows.append({
                "name_raw": name,
                "name_norm": norm_name(name),
                "fee_eur": fee,
                "paid_unknown": ("sumă nedivulgată" in t.lower())
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["name_norm","fee_eur","paid_unknown","name_raw"])
    # dedupe by name_norm, keep max fee
    df = df.sort_values("fee_eur", ascending=False).groupby("name_norm", as_index=False).first()
    return df

def keep_existing(df, cols):
    return [c for c in cols if c in df.columns]

def aggregate_player_team(df):
    keys = [c for c in ["playerId","teams.name","seasonId"] if c in df.columns]
    g = df.groupby(keys, as_index=False)
    metric_cols = keep_existing(df, [
        "total.matches","total.minutesOnField","total.goals","total.assists",
        "total.xgShot","total.xgAssist","total.expectedGoals","total.expectedAssists",
        "total.keyPasses","total.progressivePasses","total.successfulProgressivePasses",
        "total.shots","total.shotsOnTarget",
        "total.duels","total.duelsWon","total.aerialDuels","total.aerialDuelsWon",
        "total.progressiveRun"
    ])
    agg_num = g[metric_cols].sum() if metric_cols else g.size().to_frame("rows").reset_index()

    # names
    def first_nonnull(s):
        for v in s:
            if pd.notna(v) and str(v).strip() != "":
                return v
        return np.nan
    name_cols = keep_existing(df, ["firstName","lastName","shortName"])
    agg = agg_num
    if name_cols:
        agg_names = g[name_cols].agg(first_nonnull)
        agg = agg.merge(agg_names, on=keys, how="left")

    # primary position
    if "positions.position.name" in df.columns:
        if "total.minutesOnField" in df.columns:
            def primary_pos(group):
                idx = group["total.minutesOnField"].idxmax()
                return pd.Series({
                    "primary_position_name": group.loc[idx,"positions.position.name"],
                    "primary_position_code": group.loc[idx,"positions.position.code"]
                })
        elif "positions.percent" in df.columns:
            def primary_pos(group):
                idx = group["positions.percent"].idxmax()
                return pd.Series({
                    "primary_position_name": group.loc[idx,"positions.position.name"],
                    "primary_position_code": group.loc[idx,"positions.position.code"]
                })
        pos = df.groupby(keys).apply(primary_pos).reset_index()
        agg = agg.merge(pos, on=keys, how="left")
    # full name
    agg["full_name"] = (agg.get("firstName","").fillna("").astype(str).str.strip() + " " +
                        agg.get("lastName","").fillna("").astype(str).str.strip()).str.strip()
    return agg

def with_per90(df):
    df = df.copy()
    mins = df.get("total.minutesOnField", pd.Series(0, index=df.index)).replace(0, np.nan)
    if "total.goals" in df.columns: df["g90"] = df["total.goals"] * 90 / mins
    if "total.assists" in df.columns: df["a90"] = df["total.assists"] * 90 / mins
    if "total.xgShot" in df.columns: df["xg90"] = df["total.xgShot"] * 90 / mins
    elif "total.expectedGoals" in df.columns: df["xg90"] = df["total.expectedGoals"] * 90 / mins
    if "total.xgAssist" in df.columns: df["xa90"] = df["total.xgAssist"] * 90 / mins
    elif "total.expectedAssists" in df.columns: df["xa90"] = df["total.expectedAssists"] * 90 / mins
    if "total.keyPasses" in df.columns: df["kp90"] = df["total.keyPasses"] * 90 / mins
    if "total.progressivePasses" in df.columns: df["progP90"] = df["total.progressivePasses"] * 90 / mins
    if "total.progressiveRun" in df.columns: df["progRun90"] = df["total.progressiveRun"] * 90 / mins
    if "total.duels" in df.columns and "total.duelsWon" in df.columns:
        df["duel_win_pct"] = df["total.duelsWon"] / df["total.duels"].replace(0, np.nan)
    if "total.aerialDuels" in df.columns and "total.aerialDuelsWon" in df.columns:
        df["aerial_win_pct"] = df["total.aerialDuelsWon"] / df["total.aerialDuels"].replace(0, np.nan)
    if "g90" in df.columns and "a90" in df.columns: df["ga90"] = df["g90"] + df["a90"]
    if "xg90" in df.columns and "xa90" in df.columns: df["xgxa90"] = df["xg90"] + df["xa90"]
    return df

def build_or_load_agg():
    if os.path.exists(POSSIBLE_AGG):
        tr = pd.read_csv(POSSIBLE_AGG, low_memory=False)
        if "minutes" not in tr.columns:
            tr["minutes"] = tr.get("total.minutesOnField", 0)
        return tr

    df_tr = pd.read_csv(TRANSFERS_ONLY, low_memory=False)
    df_all = pd.read_csv(ALL_PLAYERS,    low_memory=False)

    tr = aggregate_player_team(df_tr); al = aggregate_player_team(df_all)
    tr = with_per90(tr); al = with_per90(al)

    # z-scores vs liga
    metrics_for_z = [m for m in ["ga90","xgxa90","kp90","progP90","progRun90","duel_win_pct","aerial_win_pct"] if m in al.columns]
    league_stats = {}
    for m in metrics_for_z:
        ser = al[m].replace([np.inf,-np.inf], np.nan).dropna()
        league_stats[m] = {"mean": ser.mean(), "std": ser.std(ddof=0) if ser.std(ddof=0) > 0 else np.nan}

    def zscore(s, m):
        mu, sd = league_stats[m]["mean"], league_stats[m]["std"]
        if pd.isna(sd) or sd == 0: return pd.Series(np.nan, index=s.index)
        return (s - mu) / sd

    for m in metrics_for_z:
        tr[f"z_{m}"] = zscore(tr[m], m)

    # Impact Index
    W = {"z_ga90":0.35,"z_xgxa90":0.25,"z_kp90":0.10,"z_progP90":0.15,"z_progRun90":0.05,"z_duel_win_pct":0.07,"z_aerial_win_pct":0.03}
    used = {k:v for k,v in W.items() if k in tr.columns}
    s = sum(used.values()) or 1.0
    used = {k:v/s for k,v in used.items()}
    idx = pd.Series(0.0, index=tr.index)
    for k,w in used.items():
        idx = idx.add(tr[k].fillna(0)*w, fill_value=0)
    tr["impact_index"] = idx
    tr["minutes"] = tr.get("total.minutesOnField", 0)

    tr.to_csv(POSSIBLE_AGG, index=False)
    return tr

# ======================= LOAD & PREP =======================
tr = build_or_load_agg()
tr["name_norm"] = (tr.get("full_name","").fillna("")
                   .where(tr.get("full_name","").fillna("")!="", tr.get("shortName","").fillna(""))).map(norm_name)

fees = parse_paid_list(PAID_LIST)
merged = tr.merge(fees[["name_norm","fee_eur","paid_unknown"]], on="name_norm", how="left")
merged["fee_eur"] = merged["fee_eur"].fillna(0)
merged["transfer_type"] = np.where(merged["fee_eur"]>0, "paid",
                            np.where(merged["paid_unknown"].fillna(False), "paid_unknown", "free"))
merged["minutes"] = merged["minutes"].fillna(0)

# outcome (HIT/MISS) pe praguri + minute
merged["outcome"] = "unclear"
ok = merged["minutes"] >= MIN_MINUTES
merged.loc[ ok & (merged["impact_index"] >= HIT_Z),  "outcome"] = "HIT"
merged.loc[ ok & (merged["impact_index"] <= MISS_Z), "outcome"] = "MISS"

# ======================= CHARTS =======================
def savefig(fig, name):
    fig.tight_layout()
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("saved:", p)

# A) Top 20 FREE hits
free_hits = merged[(merged["transfer_type"]=="free") & (merged["minutes"]>=MIN_MINUTES)].sort_values("impact_index", ascending=False).head(20)
if not free_hits.empty:
    fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
    y = np.arange(len(free_hits))
    ax.barh(y, free_hits["impact_index"])
    ax.set_yticks(y); ax.set_yticklabels(free_hits["full_name"] + " (" + free_hits["teams.name"].astype(str) + ")")
    ax.set_xlabel("Impact Index"); ax.set_title("Top 20 — FREE transfers cu impact (≥360')")
    for yi, v in zip(y, free_hits["impact_index"].values):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    savefig(fig, "A_top20_free_hits.png")

# B) Bottom 15 FREE misses
free_miss = merged[(merged["transfer_type"]=="free") & (merged["minutes"]>=MIN_MINUTES)].sort_values("impact_index", ascending=True).head(15)
if not free_miss.empty:
    fig = plt.figure(figsize=(10,6)); ax = fig.add_subplot(111)
    y = np.arange(len(free_miss))
    ax.barh(y, free_miss["impact_index"])
    ax.set_yticks(y); ax.set_yticklabels(free_miss["full_name"] + " (" + free_miss["teams.name"].astype(str) + ")")
    ax.set_xlabel("Impact Index"); ax.set_title("Bottom 15 — FREE transfers cu impact mic (≥360')")
    for yi, v in zip(y, free_miss["impact_index"].values):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    savefig(fig, "B_bottom15_free_misses.png")

# C) ALL transfers — Minutes vs Impact (markere: paid/free/unknown) + praguri
fig = plt.figure(figsize=(10,6)); ax = fig.add_subplot(111)
for ttype, marker in [("paid","o"), ("free","x"), ("paid_unknown","^")]:
    sub = merged[merged["transfer_type"]==ttype]
    if len(sub)>0:
        ax.scatter(sub["minutes"], sub["impact_index"], marker=marker, label=ttype)
ax.axhline(HIT_Z, linestyle="--", linewidth=1)
ax.axhline(MISS_Z, linestyle="--", linewidth=1)
ax.set_xlabel("Minute jucate"); ax.set_ylabel("Impact Index")
ax.set_title("ALL transfers — Minutes vs Impact (marker by type)")
ax.legend(title="Transfer type"); ax.grid(True, linestyle=":", linewidth=0.6)
savefig(fig, "C_all_minutes_vs_impact_markers.png")

# D) ALL transfers — distributie pe pozitii (box + jitter)
if "primary_position_code" in merged.columns:
    pos_code = merged["primary_position_code"].fillna("U").apply(lambda s: str(s)[:1])
    merged_pos = merged.copy()
    merged_pos["pos_group"] = pos_code.replace({"F":"F","M":"M","D":"D","G":"G"}).where(pos_code.isin(["F","M","D","G"]), "U")

    groups, labels = [], []
    for lbl in ["F","M","D","G","U"]:
        vals = merged_pos.loc[merged_pos["pos_group"]==lbl, "impact_index"].dropna().values
        if len(vals)>0:
            groups.append(vals); labels.append(lbl)
    if groups:
        fig = plt.figure(figsize=(8,6)); ax = fig.add_subplot(111)
        ax.boxplot(groups, labels=labels, showfliers=False)
        for i, vals in enumerate(groups, start=1):
            x = np.random.normal(i, 0.04, size=len(vals))
            ax.scatter(x, vals, s=10, alpha=0.5)
        ax.set_title("Impact Index — distribuție pe poziții (ALL transfers)")
        ax.set_xlabel("Poziție primară (F/M/D/G/U)"); ax.set_ylabel("Impact Index")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
        savefig(fig, "D_impact_by_position_box.png")

# E) Harta rolurilor — xG+xA/90 vs pase progresive/90 (ALL transfers) + etichete outlieri
if "xgxa90" in merged.columns and "progP90" in merged.columns:
    fig = plt.figure(figsize=(10,6)); ax = fig.add_subplot(111)
    if "primary_position_code" in merged.columns:
        pos_code = merged["primary_position_code"].fillna("U").apply(lambda s: str(s)[:1])
        merged["pos_group"] = pos_code.replace({"F":"F","M":"M","D":"D","G":"G"}).where(pos_code.isin(["F","M","D","G"]), "U")
        for code, marker in [("F","o"), ("M","s"), ("D","^"), ("G","X"), ("U",".")]:
            sub = merged[merged["pos_group"]==code]
            if len(sub)>0:
                ax.scatter(sub["xgxa90"], sub["progP90"], marker=marker, label=code)
        ax.legend(title="Poz.")
    else:
        ax.scatter(merged["xgxa90"], merged["progP90"])
    sel = merged[merged["minutes"]>=MIN_MINUTES].copy()
    sel["score"] = sel["xgxa90"].fillna(0).rank(pct=True) + sel["progP90"].fillna(0).rank(pct=True)
    for _, r in sel.sort_values("score", ascending=False).head(15).iterrows():
        ax.annotate(str(r.get("full_name","")), (r["xgxa90"], r["progP90"]), xytext=(3,3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("xG+xA per 90"); ax.set_ylabel("Pase progresive per 90")
    ax.set_title("ALL transfers — creatori vs finalizatori")
    ax.grid(True, linestyle=":", linewidth=0.6)
    savefig(fig, "E_xgxa_vs_progP_all.png")

# F) FREE only — impact mediu pe club (cu n)
free_club = merged[merged["transfer_type"]=="free"].groupby("teams.name", as_index=False).agg(
    impact_mean=("impact_index","mean"),
    new_signings=("playerId","nunique")
).sort_values("impact_mean", ascending=False)
if not free_club.empty:
    fig = plt.figure(figsize=(10,6)); ax = fig.add_subplot(111)
    x = np.arange(len(free_club))
    ax.bar(x, free_club["impact_mean"])
    ax.set_xticks(x); ax.set_xticklabels(free_club["teams.name"], rotation=45, ha="right")
    ax.set_xlabel("Club"); ax.set_ylabel("Impact Index (medie)")
    ax.set_title("FREE only — impact mediu pe club")
    for xi, (mean_val, n) in enumerate(zip(free_club["impact_mean"], free_club["new_signings"])):
        ax.text(xi, mean_val, f" n={int(n)}", rotation=90, va="bottom", fontsize=8)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
    savefig(fig, "F_free_club_mean.png")

# G) FREE — heatmap HIT vs MISS (z-metrics)
cols_z = [c for c in ["z_ga90","z_xgxa90","z_kp90","z_progP90","z_progRun90","z_duel_win_pct","z_aerial_win_pct"] if c in merged.columns]
hit_free  = merged[(merged["transfer_type"]=="free") & (merged["outcome"]=="HIT")  & (merged["minutes"]>=MIN_MINUTES)]
miss_free = merged[(merged["transfer_type"]=="free") & (merged["outcome"]=="MISS") & (merged["minutes"]>=MIN_MINUTES)]
if len(hit_free)>0 and len(miss_free)>0 and len(cols_z)>0:
    v = np.vstack([[np.nanmean(hit_free[c]), np.nanmean(miss_free[c])] for c in cols_z]).T
    fig = plt.figure(figsize=(10,4)); ax = fig.add_subplot(111)
    im = ax.imshow(v, aspect="auto")
    ax.set_yticks([0,1]); ax.set_yticklabels(["HIT free (medie z)", "MISS free (medie z)"])
    ax.set_xticks(np.arange(len(cols_z))); ax.set_xticklabels(cols_z, rotation=30, ha="right")
    ax.set_title("FREE transfers — profiluri comparative (z-scores)")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i,j]:.2f}", ha="center", va="center", fontsize=8)
    savefig(fig, "G_heatmap_free_hit_vs_miss.png")

print("Done. PNG-urile sunt in:", os.path.abspath(OUT_DIR))
