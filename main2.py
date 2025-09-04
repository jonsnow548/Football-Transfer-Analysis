# -*- coding: utf-8 -*-
# ============================================================
# WOW Charts pentru prezentare FRF — Transferuri 2024/25
# Autor: tu + (GPT asistentul tău)
# Dependinte: pandas, numpy, matplotlib (fara seaborn)
# Ruleaza in folderul in care ai:
#   - players_stats_transfers_only_from_list.csv
#   - players_stats_init.csv
# Optional (daca ai deja): transfers_agg_metrics.csv
# ============================================================

import os, re, unicodedata, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------
# CONFIG
# -----------------------
TRANSFERS_ONLY = "players_stats_transfers_only_from_list.csv"
ALL_PLAYERS    = "players_stats_init.csv"
POSSIBLE_AGG   = "transfers_agg_metrics.csv"   # daca exista, il folosim direct
OUT_DIR        = "out_prez"
MIN_MINUTES    = 360            # ~4 meciuri intregi
HIT_Z          = +0.50          # prag impact pentru HIT
MISS_Z         = -0.50          # prag impact pentru MISS
TOP_K_ANNOT    = 12             # cate etichete pune pe grafice pentru outlieri

os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------
# Lista bruta (lipita exact cum ai dat-o)
# -----------------------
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

# -----------------------
# Helpers
# -----------------------
def strip_diacritics(s):
    if s is None: return ""
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))

def norm_name(s):
    s = strip_diacritics(s).lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def parse_paid_list(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower()=="transfermarkt":
            continue
        # gaseste linii cu "–" si fie "€" sau "sumă nedivulgată"
        if "–" in line and ("€" in line or "sumă nedivulgată" in line):
            name = line.split("–")[0].strip()
            loan = ("împrumut" in line.lower())
            fee = None
            if "€" in line:
                m = re.search(r"€\s*([0-9]+(?:\.[0-9]+)?)\s*([mk])", line, flags=re.IGNORECASE)
                if m:
                    val = float(m.group(1))
                    mult = m.group(2).lower()
                    if mult == "m": fee = val * 1_000_000
                    elif mult == "k": fee = val * 1_000
            # sumă nedivulgată -> None
            rows.append({
                "name_raw": name,
                "name_norm": norm_name(name),
                "fee_eur": fee,
                "loan": loan,
                "paid_list_flag": True,
                "paid_unknown": ("sumă nedivulgată" in line.lower())
            })
    # dedupe by name_norm, keep max fee (in caz de duplicat)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["name_raw","name_norm","fee_eur","loan","paid_list_flag","paid_unknown"])
    df = df.sort_values("fee_eur", ascending=False).groupby("name_norm", as_index=False).first()
    return df

def keep_existing(df, cols):
    return [c for c in cols if c in df.columns]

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
                    "primary_position_name": group.loc[idx, "positions.position.name"],
                    "primary_position_code": group.loc[idx, "positions.position.code"]
                })
        elif "positions.percent" in df.columns:
            def primary_pos(group):
                idx = group["positions.percent"].idxmax()
                return pd.Series({
                    "primary_position_name": group.loc[idx, "positions.position.name"],
                    "primary_position_code": group.loc[idx, "positions.position.code"]
                })
        else:
            primary_pos = None
        if primary_pos:
            pos = df.groupby(keys).apply(primary_pos).reset_index()
            agg = agg.merge(pos, on=keys, how="left")
        else:
            agg["primary_position_name"] = np.nan
            agg["primary_position_code"] = np.nan
    agg["full_name"] = (agg.get("firstName","").fillna("").astype(str).str.strip() + " " +
                        agg.get("lastName","").fillna("").astype(str).str.strip()).str.strip()
    return agg

def add_zscores(df_transfers, df_all):
    metrics_for_z = [m for m in ["ga90","xgxa90","kp90","progP90","progRun90","duel_win_pct","aerial_win_pct"]
                     if m in df_all.columns]
    league_stats = {}
    for m in metrics_for_z:
        ser = df_all[m].replace([np.inf,-np.inf], np.nan).dropna()
        league_stats[m] = {"mean": ser.mean(),
                           "std": ser.std(ddof=0) if ser.std(ddof=0) > 0 else np.nan}
    def zscore(series, m):
        mu, sd = league_stats[m]["mean"], league_stats[m]["std"]
        if pd.isna(sd) or sd == 0: return pd.Series(np.nan, index=series.index)
        return (series - mu) / sd
    out = df_transfers.copy()
    for m in metrics_for_z:
        out[f"z_{m}"] = zscore(out[m], m)
    return out, league_stats

def add_impact_index(df):
    weights = {
        "z_ga90": 0.35, "z_xgxa90": 0.25, "z_kp90": 0.10,
        "z_progP90": 0.15, "z_progRun90": 0.05, "z_duel_win_pct": 0.07, "z_aerial_win_pct": 0.03
    }
    used = {k:v for k,v in weights.items() if k in df.columns}
    s = sum(used.values()) or 1.0
    used = {k:v/s for k,v in used.items()}
    idx = pd.Series(0.0, index=df.index)
    for k,w in used.items():
        idx = idx.add(df[k].fillna(0)*w, fill_value=0)
    df = df.copy()
    df["impact_index"] = idx
    return df

# -----------------------
# 1) Construim dataset-ul agregat (sau citim daca exista deja)
# -----------------------
if os.path.exists(POSSIBLE_AGG):
    tr = pd.read_csv(POSSIBLE_AGG, low_memory=False)
    # asiguram minutes
    tr["minutes"] = tr.get("total.minutesOnField", 0)
else:
    df_tr = pd.read_csv(TRANSFERS_ONLY, low_memory=False)
    df_all = pd.read_csv(ALL_PLAYERS,    low_memory=False)
    tr = aggregate_player_team(df_tr)
    al = aggregate_player_team(df_all)
    tr = with_per90(tr); al = with_per90(al)
    tr, league_stats = add_zscores(tr, al)
    tr = add_impact_index(tr)
    tr["minutes"] = tr.get("total.minutesOnField", 0)
    tr.to_csv(POSSIBLE_AGG, index=False)

# cheia de match pe nume (ignorand diacritice)
tr["name_norm"] = (tr.get("full_name","").fillna("")\
                   .where(tr.get("full_name","").fillna("")!="", tr.get("shortName","").fillna(""))).map(norm_name)

# -----------------------
# 2) Parseaza lista cu fee si clasifica paid/free
# -----------------------
fees = parse_paid_list(PAID_LIST)

# mergem pe nume normalizat
merged = tr.merge(fees[["name_norm","fee_eur","loan","paid_list_flag","paid_unknown"]],
                  on="name_norm", how="left")

# daca nu e in lista cu bani => consideram free (fee=0)
merged["fee_eur"] = merged["fee_eur"].fillna(0)
merged["transfer_type"] = np.where(merged["fee_eur"]>0, "paid",
                            np.where(merged["paid_unknown"].fillna(False), "paid_unknown", "free"))

# -----------------------
# 3) Clasificare HIT / MISS
# -----------------------
eligible = merged[merged["minutes"]>=MIN_MINUTES].copy()
merged["outcome"] = "unclear"
merged.loc[(merged["minutes"]>=MIN_MINUTES) & (merged["impact_index"]>=HIT_Z), "outcome"] = "HIT"
merged.loc[(merged["minutes"]>=MIN_MINUTES) & (merged["impact_index"]<=MISS_Z), "outcome"] = "MISS"

# salvam tabelul final
merged.to_csv(os.path.join(OUT_DIR, "transfers_with_fees_scored.csv"), index=False)

# -----------------------
# 4) FIG 1 — Fee vs Impact Index (log-x), etichete pentru outlieri
# -----------------------
x = merged["fee_eur"].copy()
x_plot = x.replace(0, 1000)  # free -> 1k pentru a aparea pe log-scale
fig = plt.figure(figsize=(9,6))
ax = fig.add_subplot(111)
ax.scatter(x_plot, merged["impact_index"])
ax.set_xscale("log")
ax.set_xlabel("Taxă transfer (€) [log] (FREE la 1k)")
ax.set_ylabel("Impact Index")
ax.set_title("Fee vs Impact — cine merită banii?")
ax.grid(True, linestyle=":", linewidth=0.6)

# Anoteaza top „expensive hits” & „expensive misses”
cand = merged.copy()
cand["exp_val"] = cand["fee_eur"].rank(pct=True) + (cand["impact_index"].rank(pct=True))
for _, r in cand.sort_values("exp_val", ascending=False).head(TOP_K_ANNOT).iterrows():
    ax.annotate(str(r.get("full_name","")), (r["fee_eur"] if r["fee_eur"]>0 else 1000, r["impact_index"]),
                xytext=(3,3), textcoords="offset points", fontsize=8)

cand["exp_miss"] = cand["fee_eur"].rank(pct=True) + (-cand["impact_index"].rank(pct=True))
for _, r in cand.sort_values("exp_miss", ascending=False).head(TOP_K_ANNOT).iterrows():
    ax.annotate(str(r.get("full_name","")), (r["fee_eur"] if r["fee_eur"]>0 else 1000, r["impact_index"]),
                xytext=(3,-10), textcoords="offset points", fontsize=8)

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "01_fee_vs_impact.png"), dpi=180)
plt.close(fig)

# -----------------------
# 5) FIG 2 — Boxplot + swarm: Impact by transfer_type (paid/free/paid_unknown)
# -----------------------
t2 = merged.copy()
t2["transfer_type"] = t2["transfer_type"].fillna("unknown")

groups = []
labels = []
for lbl in ["paid","free","paid_unknown"]:
    vals = t2.loc[t2["transfer_type"]==lbl, "impact_index"].dropna().values
    if len(vals)>0:
        groups.append(vals); labels.append(lbl)

fig = plt.figure(figsize=(7,6))
ax = fig.add_subplot(111)
ax.boxplot(groups, labels=labels, showfliers=False)
# adauga puncte cu jitter (swarm-like)
for i, vals in enumerate(groups, start=1):
    xx = np.random.normal(i, 0.04, size=len(vals))
    ax.scatter(xx, vals, s=10, alpha=0.6)
ax.set_title("Impact Index — paid vs free")
ax.set_ylabel("Impact Index")
ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "02_box_swarm_paid_vs_free.png"), dpi=180)
plt.close(fig)

# -----------------------
# 6) FIG 3 — PCA map pe profiluri (fara sklearn)
# -----------------------
feat_cols = [c for c in ["ga90","xgxa90","kp90","progP90","progRun90","duel_win_pct","aerial_win_pct"] if c in merged.columns]
M = merged[feat_cols].replace([np.inf,-np.inf], np.nan).fillna(0).values
# standardizam pe coloane
M = (M - M.mean(axis=0, keepdims=True)) / (M.std(axis=0, keepdims=True) + 1e-9)
# PCA prin SVD
U, S, VT = np.linalg.svd(M, full_matrices=False)
Z = U[:, :2] * S[:2]  # primele 2 componente
merged["pc1"] = Z[:,0]; merged["pc2"] = Z[:,1]

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111)
ax.scatter(merged["pc1"], merged["pc2"])
ax.set_xlabel("PC1 (profil ofensiv / progresii)")
ax.set_ylabel("PC2 (dueluri / aeriene vs creativ)")
ax.set_title("Harta profilurilor (PCA) — HIT vs MISS")
# eticheteaza outlierii si coloreaza logic prin plot-uri separate (fara culori setate manual)
for outcome, marker in [("HIT","o"), ("MISS","x"), ("unclear","^")]:
    sub = merged[merged["outcome"]==outcome]
    ax.scatter(sub["pc1"], sub["pc2"], marker=marker, label=outcome)
ax.legend()
sel = merged[merged["minutes"]>=MIN_MINUTES].copy()
sel["score"] = sel["impact_index"].abs().rank(pct=True) + (sel["ga90"].fillna(0).rank(pct=True))
for _, r in sel.sort_values("score", ascending=False).head(TOP_K_ANNOT).iterrows():
    ax.annotate(str(r.get("full_name","")), (r["pc1"], r["pc2"]), xytext=(3,3), textcoords="offset points", fontsize=8)
ax.grid(True, linestyle=":", linewidth=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "03_pca_map_hit_miss.png"), dpi=180)
plt.close(fig)

# -----------------------
# -----------------------
# -----------------------
# FIG 4 — Sankey: Paid/Free → HIT/MISS (corect, fără erori)
# -----------------------
from matplotlib.sankey import Sankey
import numpy as np

tab = merged[merged["minutes"] >= MIN_MINUTES].groupby(["transfer_type", "outcome"]).size().unstack(fill_value=0)

def safe_count(ttype, outcome):
    try:
        return int(tab.loc[ttype].get(outcome, 0))
    except KeyError:
        return 0

paid_hit   = safe_count("paid", "HIT")
paid_miss  = safe_count("paid", "MISS")
paid_total = int(tab.loc["paid"].sum()) if "paid" in tab.index else 0
paid_unc   = max(0, paid_total - paid_hit - paid_miss)

free_hit   = safe_count("free", "HIT")
free_miss  = safe_count("free", "MISS")
free_total = int(tab.loc["free"].sum()) if "free" in tab.index else 0
free_unc   = max(0, free_total - free_hit - free_miss)

tot = paid_total + free_total

# sanity checks (opțional, ajută la debug)
assert paid_hit + paid_miss + paid_unc == paid_total, "Paid branch must close"
assert free_hit + free_miss + free_unc == free_total, "Free branch must close"
assert tot == paid_total + free_total, "Root must equal sum of branches"

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)

S = Sankey(ax=ax, unit=None, gap=0.6)  # poți pune și scale=1.0 dacă vrei

# 0) Rădăcina: intrare (tot) -> ieșiri (Paid, Free)
S.add(
    flows=[tot, -paid_total, -free_total],
    labels=["Transfers (≥360')", "Paid", "Free"],
    orientations=[0, 1, -1]
)

# 1) Ramura Paid conectată corect: prior index=1 (ieșirea 'Paid' din rădăcină) -> this index=0 (intrarea ramurii)
if paid_total > 0:
    S.add(
        flows=[paid_total, -paid_hit, -paid_miss, -paid_unc],
        labels=["", "HIT (paid)", "MISS (paid)", ""],
        orientations=[0, 1, -1, 0],
        prior=0, connect=(1, 0)     # <-- asta e cheia!
    )

# 2) Ramura Free: prior index=2 (ieșirea 'Free') -> this index=0 (intrarea ramurii Free)
if free_total > 0:
    S.add(
        flows=[free_total, -free_hit, -free_miss, -free_unc],
        labels=["", "HIT (free)", "MISS (free)", ""],
        orientations=[0, 1, -1, 0],
        prior=0, connect=(2, 0)     # <-- și asta!
    )

S.finish()
ax.set_title("Flux: Paid/Free → HIT/MISS (≥360')")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "04_sankey_paid_free_to_hit_miss.png"), dpi=180)
plt.close(fig)


# -----------------------
# 8) FIG 5 & 6 — Radar median: HIT vs MISS
# -----------------------
def group_median(vals_df, cols):
    return [np.nanmedian(vals_df[c].dropna()) if c in vals_df.columns else 0 for c in cols]

RADAR_COLS = [c for c in ["z_ga90","z_xgxa90","z_kp90","z_progP90","z_progRun90","z_duel_win_pct","z_aerial_win_pct"] if c in merged.columns]

def make_radar(vals, labels, title, fname):
    vals = [0 if (v is None or (isinstance(v,float) and np.isnan(v))) else float(v) for v in vals]
    N = len(labels)
    if N == 0: return
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    vals_c = vals + vals[:1]; angles_c = angles + angles[:1]
    fig = plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles_c, vals_c, linewidth=2)
    ax.fill(angles_c, vals_c, alpha=0.15)
    ax.set_thetagrids(np.degrees(angles), labels)
    lim = max(2.0, max(abs(v) for v in vals))
    ax.set_ylim(-lim, lim)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=180)
    plt.close(fig)

hit_med = group_median(merged[(merged["outcome"]=="HIT") & (merged["minutes"]>=MIN_MINUTES)], RADAR_COLS)
miss_med= group_median(merged[(merged["outcome"]=="MISS")& (merged["minutes"]>=MIN_MINUTES)], RADAR_COLS)
make_radar(hit_med, RADAR_COLS, "Profil median — HIT",  "05_radar_hit.png")
make_radar(miss_med,RADAR_COLS, "Profil median — MISS", "06_radar_miss.png")

# -----------------------
# 9) FIG 7 — Top 10 Expensive Misses (barh)
# -----------------------
cand = merged[merged["minutes"]>=MIN_MINUTES].copy()
cand = cand[cand["fee_eur"]>0].copy()
cand["score_miss"] = cand["fee_eur"].rank(pct=True) + (-cand["impact_index"].rank(pct=True))
exp_miss = cand.sort_values("score_miss", ascending=False).head(10)

fig = plt.figure(figsize=(9,6))
ax = fig.add_subplot(111)
y = np.arange(len(exp_miss))
ax.barh(y, exp_miss["impact_index"])
ax.set_yticks(y)
ax.set_yticklabels(exp_miss["full_name"] + " (" + exp_miss["teams.name"].astype(str) + ")")
ax.set_xlabel("Impact Index")
ax.set_title("Top 10 — Expensive MISS (fee mare, impact mic)")
for yi, v in zip(y, exp_miss["impact_index"].values):
    ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "07_top10_expensive_miss.png"), dpi=180)
plt.close(fig)

# -----------------------
# 10) FIG 8 — Top 10 Free Hits (barh)
# -----------------------
cand = merged[merged["minutes"]>=MIN_MINUTES].copy()
free_hits = cand[(cand["transfer_type"]=="free")].copy()
free_hits = free_hits.sort_values("impact_index", ascending=False).head(10)

fig = plt.figure(figsize=(9,6))
ax = fig.add_subplot(111)
y = np.arange(len(free_hits))
ax.barh(y, free_hits["impact_index"])
ax.set_yticks(y)
ax.set_yticklabels(free_hits["full_name"] + " (" + free_hits["teams.name"].astype(str) + ")")
ax.set_xlabel("Impact Index")
ax.set_title("Top 10 — Free HIT (impact mare, fee=0)")
for yi, v in zip(y, free_hits["impact_index"].values):
    ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "08_top10_free_hit.png"), dpi=180)
plt.close(fig)

print("Ok. Imagini salvate in:", os.path.abspath(OUT_DIR))
