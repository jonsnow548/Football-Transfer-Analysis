# -*- coding: utf-8 -*-
# Grafice clare & relevante — FRF Transferuri 2024/25
# Dep: pandas, numpy, matplotlib

import os, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

# ===================== CONFIG =====================
TRANSFERS_ONLY = "players_stats_transfers_only_from_list.csv"
ALL_PLAYERS    = "players_stats_init.csv"
POSSIBLE_AGG   = "transfers_agg_metrics.csv"   # dacă nu există, se calculează
OUT_DIR        = "out_prez_clar"

MIN_MINUTES    = 360
HIT_Z, MISS_Z  = +0.50, -0.50      # praguri pentru HIT / MISS
TOP_ANN        = 12                # câți outlieri etichetezi în ploturi

os.makedirs(OUT_DIR, exist_ok=True)

# ======= Lista plătitelor (cum mi-ai dat-o) =======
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

# ===================== PREP =====================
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
        t = line.strip()
        if not t or t.lower()=="transfermarkt": continue
        if "–" in t and ("€" in t or "sumă nedivulgată" in t.lower()):
            name = t.split("–")[0].strip()
            fee = None; loan = ("împrumut" in t.lower())
            if "€" in t:
                m = re.search(r"€\s*([0-9]+(?:\.[0-9]+)?)\s*([mk])", t, flags=re.IGNORECASE)
                if m:
                    val = float(m.group(1)); mult = m.group(2).lower()
                    fee = val * (1_000_000 if mult=="m" else 1_000)
            rows.append({
                "name_raw": name,
                "name_norm": norm_name(name),
                "fee_eur": fee,
                "paid_unknown": ("sumă nedivulgată" in t.lower()),
                "loan": loan
            })
    df = pd.DataFrame(rows)
    if df.empty: return pd.DataFrame(columns=["name_norm","fee_eur","paid_unknown","loan","name_raw"])
    # keep max fee if duplicated
    df = df.sort_values("fee_eur", ascending=False).groupby("name_norm", as_index=False).first()
    return df

# calc agregate + impact dacă nu ai deja transfers_agg_metrics.csv
def ensure_agg():
    if os.path.exists(POSSIBLE_AGG):
        tr = pd.read_csv(POSSIBLE_AGG, low_memory=False)
        if "minutes" not in tr.columns:
            tr["minutes"] = tr.get("total.minutesOnField", 0)
        return tr

    # altfel reconstruim din fișierele brute
    df_tr = pd.read_csv(TRANSFERS_ONLY, low_memory=False)
    df_all = pd.read_csv(ALL_PLAYERS,    low_memory=False)

    def keep_existing(df, cols): return [c for c in cols if c in df.columns]

    def aggregate_player_team(df):
        keys = [c for c in ["playerId","teams.name","seasonId"] if c in df.columns]
        g = df.groupby(keys, as_index=False)
        metric_cols = keep_existing(df, [
            "total.matches","total.minutesOnField","total.goals","total.assists",
            "total.xgShot","total.xgAssist","total.expectedGoals","total.expectedAssists",
            "total.keyPasses","total.progressivePasses","total.successfulProgressivePasses",
            "total.shots","total.shotsOnTarget","total.duels","total.duelsWon",
            "total.aerialDuels","total.aerialDuelsWon","total.progressiveRun"
        ])
        agg_num = g[metric_cols].sum() if metric_cols else g.size().to_frame("rows").reset_index()
        def first_nonnull(s):
            for v in s:
                if pd.notna(v) and str(v).strip()!="": return v
            return np.nan
        name_cols = keep_existing(df, ["firstName","lastName","shortName"])
        agg = agg_num
        if name_cols:
            agg_names = g[name_cols].agg(first_nonnull)
            agg = agg.merge(agg_names, on=keys, how="left")
        # primary pos by minutes (fallback percent)
        if "positions.position.name" in df.columns:
            if "total.minutesOnField" in df.columns:
                def primary_pos(group):
                    idx = group["total.minutesOnField"].idxmax()
                    return pd.Series({"primary_position_name": group.loc[idx,"positions.position.name"],
                                      "primary_position_code": group.loc[idx,"positions.position.code"]})
            elif "positions.percent" in df.columns:
                def primary_pos(group):
                    idx = group["positions.percent"].idxmax()
                    return pd.Series({"primary_position_name": group.loc[idx,"positions.position.name"],
                                      "primary_position_code": group.loc[idx,"positions.position.code"]})
            pos = df.groupby(keys).apply(primary_pos).reset_index()
            agg = agg.merge(pos, on=keys, how="left")
        agg["full_name"] = (agg.get("firstName","").fillna("").astype(str).str.strip()+" "+
                            agg.get("lastName","").fillna("").astype(str).str.strip()).str.strip()
        return agg

    def with_per90(df):
        df = df.copy()
        mins = df.get("total.minutesOnField", pd.Series(0, index=df.index)).replace(0, np.nan)
        if "total.goals" in df.columns: df["g90"] = df["total.goals"]*90/mins
        if "total.assists" in df.columns: df["a90"] = df["total.assists"]*90/mins
        if "total.xgShot" in df.columns: df["xg90"] = df["total.xgShot"]*90/mins
        elif "total.expectedGoals" in df.columns: df["xg90"] = df["total.expectedGoals"]*90/mins
        if "total.xgAssist" in df.columns: df["xa90"] = df["total.xgAssist"]*90/mins
        elif "total.expectedAssists" in df.columns: df["xa90"] = df["total.expectedAssists"]*90/mins
        if "total.keyPasses" in df.columns: df["kp90"] = df["total.keyPasses"]*90/mins
        if "total.progressivePasses" in df.columns: df["progP90"] = df["total.progressivePasses"]*90/mins
        if "total.progressiveRun" in df.columns: df["progRun90"] = df["total.progressiveRun"]*90/mins
        if "total.duels" in df.columns and "total.duelsWon" in df.columns:
            df["duel_win_pct"] = df["total.duelsWon"]/df["total.duels"].replace(0,np.nan)
        if "total.aerialDuels" in df.columns and "total.aerialDuelsWon" in df.columns:
            df["aerial_win_pct"] = df["total.aerialDuelsWon"]/df["total.aerialDuels"].replace(0,np.nan)
        if "g90" in df.columns and "a90" in df.columns: df["ga90"] = df["g90"]+df["a90"]
        if "xg90" in df.columns and "xa90" in df.columns: df["xgxa90"] = df["xg90"]+df["xa90"]
        return df

    tr = aggregate_player_team(df_tr); al = aggregate_player_team(df_all)
    tr = with_per90(tr); al = with_per90(al)

    # z-scores vs ligă
    metrics_for_z = [m for m in ["ga90","xgxa90","kp90","progP90","progRun90","duel_win_pct","aerial_win_pct"] if m in al.columns]
    league_stats = {m: {"mean": al[m].replace([np.inf,-np.inf],np.nan).dropna().mean(),
                        "std":  al[m].replace([np.inf,-np.inf],np.nan).dropna().std(ddof=0) or np.nan}
                    for m in metrics_for_z}
    def zscore(s, m):
        mu, sd = league_stats[m]["mean"], league_stats[m]["std"]
        if pd.isna(sd) or sd==0: return pd.Series(np.nan, index=s.index)
        return (s - mu)/sd
    for m in metrics_for_z:
        tr[f"z_{m}"] = zscore(tr[m], m)

    # Impact Index
    W = {"z_ga90":0.35,"z_xgxa90":0.25,"z_kp90":0.10,"z_progP90":0.15,"z_progRun90":0.05,"z_duel_win_pct":0.07,"z_aerial_win_pct":0.03}
    used = {k:v for k,v in W.items() if k in tr.columns}
    s = sum(used.values()); used = {k:v/s for k,v in used.items()}
    idx = pd.Series(0.0, index=tr.index)
    for k,w in used.items(): idx = idx.add(tr[k].fillna(0)*w, fill_value=0)
    tr["impact_index"] = idx
    tr["minutes"] = tr.get("total.minutesOnField", 0)
    tr.to_csv(POSSIBLE_AGG, index=False)
    return tr

tr = ensure_agg()
tr["name_norm"] = (tr.get("full_name","").fillna("")
                   .where(tr.get("full_name","").fillna("")!="", tr.get("shortName","").fillna(""))).map(norm_name)

fees = parse_paid_list(PAID_LIST)
merged = tr.merge(fees[["name_norm","fee_eur","paid_unknown"]], on="name_norm", how="left")
merged["fee_eur"] = merged["fee_eur"].fillna(0)
merged["transfer_type"] = np.where(merged["fee_eur"]>0, "paid",
                            np.where(merged["paid_unknown"].fillna(False),"paid_unknown","free"))
merged["minutes"] = merged["minutes"].fillna(0)

# Clasificare
merged["outcome"] = "unclear"
ok = merged["minutes"]>=MIN_MINUTES
merged.loc[ ok & (merged["impact_index"]>=HIT_Z),  "outcome"] = "HIT"
merged.loc[ ok & (merged["impact_index"]<=MISS_Z), "outcome"] = "MISS"

# ===================== GRAFICE =====================

# — formatter € pe axă log —
eur_fmt = FuncFormatter(lambda x,pos: "€{:.0f}k".format(x/1_000) if x<1_000_000 else "€{:.1f}m".format(x/1_000_000))
# 1) Fee vs Impact — cu praguri & cadrane (+ etichete HIDDEN GEMS)
def chart_fee_vs_impact(df):
    x = df["fee_eur"].copy()
    x_plot = x.replace(0, 1_000)  # free -> 1k ca să apară pe log
    fig = plt.figure(figsize=(10,6)); ax = fig.add_subplot(111)
    ax.scatter(x_plot, df["impact_index"])
    ax.set_xscale("log"); ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(eur_fmt)
    ax.set_xlabel("Taxă transfer (€)  — FREE map la €1k")
    ax.set_ylabel("Impact Index (z-blend vs ligă)")
    ax.set_title("Fee vs Impact")

    # Praguri
    ax.axhline(HIT_Z,  linestyle="--", linewidth=1); ax.text(x_plot.min(), HIT_Z,  " HIT threshold", va="bottom")
    ax.axhline(MISS_Z, linestyle="--", linewidth=1); ax.text(x_plot.min(), MISS_Z, " MISS threshold", va="top")

    # Mediană paid
    paid = df[df["fee_eur"]>0]["fee_eur"]
    if len(paid)>0:
        v = np.median(paid)
        ax.axvline(v, linestyle=":", linewidth=1); ax.text(v, ax.get_ylim()[1], " median fee", rotation=90, va="top", ha="right")

    # Helperi etichete
    seen = set()
    def annotate_once(name, xp, yp, dx, dy):
        if not name or name in seen: return
        seen.add(name)
        ax.annotate(name, (xp, yp), xytext=(dx,dy), textcoords="offset points", fontsize=8)

    def fallback_name(r):
        return (str(r.get("full_name","")) or str(r.get("shortName","")) or
                (str(r.get("firstName",""))+" "+str(r.get("lastName","")))).strip()

    # Outlieri (win & risk)
    cand = df.copy()
    cand["exp_val"]  = cand["fee_eur"].rank(pct=True) + cand["impact_index"].rank(pct=True)
    cand["exp_miss"] = cand["fee_eur"].rank(pct=True) - cand["impact_index"].rank(pct=True)
    for _, r in cand.sort_values("exp_val",  ascending=False).head(TOP_ANN).iterrows():
        xp = r["fee_eur"] if r["fee_eur"]>0 else 1_000
        annotate_once(fallback_name(r), xp, r["impact_index"], 4,  4)
    for _, r in cand.sort_values("exp_miss", ascending=False).head(TOP_ANN).iterrows():
        xp = r["fee_eur"] if r["fee_eur"]>0 else 1_000
        annotate_once(fallback_name(r), xp, r["impact_index"], 4, -10)

    # --- HIDDEN GEMS eligibili: FREE, ≥ MIN_MINUTES, impact ≥ HIT_Z ---
    gems_ok = df[(df["transfer_type"]=="free") &
                 (df["minutes"]>=MIN_MINUTES) &
                 (df["impact_index"]>=HIT_Z)].copy().sort_values("impact_index", ascending=False)

    for i, (_, r) in enumerate(gems_ok.iterrows()):
        name = fallback_name(r)
        xp = r["fee_eur"] if r["fee_eur"]>0 else 1_000*(0.96 + 0.08*((i % 6)/6.0))  # mic jitter pe FREE
        annotate_once(name, xp, r["impact_index"], 0, 7)

    # --- HIDDEN GEMS sub prag: FREE, < MIN_MINUTES, impact ≥ HIT_Z (cu asterisc) ---
    gems_sub = df[(df["transfer_type"]=="free") &
                  (df["minutes"]<MIN_MINUTES) &
                  (df["impact_index"]>=HIT_Z)].copy().sort_values("impact_index", ascending=False)

    if not gems_sub.empty:
        ax.text(0.02, 0.03, f"* <{MIN_MINUTES}' (neeligibil)", transform=ax.transAxes, fontsize=8)
        for i, (_, r) in enumerate(gems_sub.iterrows()):
            name = (fallback_name(r) + " *").strip()
            xp = 1_000*(0.94 + 0.12*((i % 6)/6.0))  # jitter pe FREE
            annotate_once(name, xp, r["impact_index"], 0, -12)

    ax.grid(True, linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR,"01_fee_vs_impact_quadrants.png"), dpi=180)
    plt.close(fig)

# 2) ROI leaderboard — impact per €m (doar plătite)
def chart_roi_paid(df):
    paid = df[(df["fee_eur"]>0) & (df["minutes"]>=MIN_MINUTES)].copy()
    if paid.empty: return
    paid["impact_per_million"] = paid["impact_index"] / (paid["fee_eur"]/1_000_000)
    top = paid.sort_values("impact_per_million", ascending=False).head(12)
    y = np.arange(len(top))
    fig = plt.figure(figsize=(10,6)); ax = fig.add_subplot(111)
    ax.barh(y, top["impact_per_million"])
    ax.set_yticks(y)
    ax.set_yticklabels(top["full_name"]+" ("+top["teams.name"].astype(str)+")")
    ax.set_xlabel("Impact Index per €1m")
    ax.set_title("Leaderboard ROI — paid (≥360’)")
    # valori la capăt + fee/min
    for yi, (v,fee,mins) in enumerate(zip(top["impact_per_million"], top["fee_eur"], top["minutes"])):
        ax.text(v, yi, f"  fee={fee/1e6:.2f}m | {int(mins)}'", va="center", fontsize=8)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,"02_roi_paid_barh.png"), dpi=180); plt.close(fig)

# 3) Free value leaderboard — top free după impact
def chart_free_hits(df):
    free = df[(df["transfer_type"]=="free") & (df["minutes"]>=MIN_MINUTES)].copy()
    if free.empty: return
    top = free.sort_values("impact_index", ascending=False).head(12)
    y = np.arange(len(top))
    fig = plt.figure(figsize=(10,6)); ax = fig.add_subplot(111)
    ax.barh(y, top["impact_index"])
    ax.set_yticks(y); ax.set_yticklabels(top["full_name"]+" ("+top["teams.name"].astype(str)+")")
    ax.set_xlabel("Impact Index")
    ax.set_title("Top free — impact mare (≥360’)")
    for yi, (v,mins) in enumerate(zip(top["impact_index"], top["minutes"])):  # valori la capăt
        ax.text(v, yi, f"  {v:.2f} | {int(mins)}'", va="center", fontsize=8)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,"03_free_hits_barh.png"), dpi=180); plt.close(fig)

# 4) Club ROI — x: fee total (m€), y: impact mediu (minute-ponderat), mărime: nr. transferuri
def chart_club_roi(df):
    grp = df.groupby("teams.name", as_index=False).agg(
        fee_total=("fee_eur","sum"),
        n_signings=("playerId","nunique"),
        minutes_sum=("minutes","sum"),
        imp_minutes=("impact_index","sum")
    )
    club_mean = df.groupby("teams.name")["impact_index"].mean().reset_index().rename(columns={"impact_index":"impact_mean"})
    grp = grp.merge(club_mean, on="teams.name", how="left")
    if grp.empty: return
    fig = plt.figure(figsize=(10,6)); ax = fig.add_subplot(111)
    size = (grp["n_signings"].fillna(0).values + 1) * 120.0
    ax.scatter(grp["fee_total"]/1e6, grp["impact_mean"], s=size, alpha=0.7, linewidths=0.5, edgecolors="face")
    ax.set_xlabel("Fee total (m€)")
    ax.set_ylabel("Impact Index (medie)")
    ax.set_title("ROI pe club — fee vs impact mediu; mărime = nr. transferuri")
    if len(grp)>1:
        ax.axvline(np.median(grp["fee_total"]/1e6), linestyle="--", linewidth=1)
        ax.axhline(np.median(grp["impact_mean"]),   linestyle="--", linewidth=1)
    for _,r in grp.iterrows():
        ax.annotate(str(r["teams.name"]), (r["fee_total"]/1e6, r["impact_mean"]), xytext=(4,4), textcoords="offset points", fontsize=8)
    ax.grid(True, linestyle=":", linewidth=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,"04_club_roi_scatter.png"), dpi=180); plt.close(fig)

# 5) 100% stacked — Paid vs Free: procente HIT/MISS
def chart_paid_free_100(df):
    tab = df[df["minutes"]>=MIN_MINUTES].groupby(["transfer_type","outcome"]).size().unstack(fill_value=0)
    def g(tt, oo):
        try: return int(tab.loc[tt].get(oo,0))
        except KeyError: return 0
    cats = ["paid","free"]
    totals = np.array([g("paid","HIT")+g("paid","MISS")+g("paid","unclear"),
                       g("free","HIT")+g("free","MISS")+g("free","unclear")], dtype=float)
    if totals.sum()==0: return
    hits   = np.array([g("paid","HIT"),  g("free","HIT")], dtype=float)
    misses = np.array([g("paid","MISS"), g("free","MISS")], dtype=float)
    uncs   = np.maximum(0, totals - hits - misses)
    ph, pm, pu = hits/totals, misses/totals, uncs/totals

    fig = plt.figure(figsize=(7,6)); ax = fig.add_subplot(111)
    x = np.arange(2)
    ax.bar(x, ph, label="HIT")
    ax.bar(x, pm, bottom=ph, label="MISS")
    ax.bar(x, pu, bottom=ph+pm, label="Unclear")
    ax.set_xticks(x); ax.set_xticklabels(["Paid","Free"])
    ax.set_ylim(0,1); ax.set_ylabel("Procent din jucători (≥360')")
    ax.set_title("Distribuție HIT/MISS — Paid vs Free (100%)")
    for i in range(2):
        ax.text(i, ph[i]/2,        f"{ph[i]:.0%}", ha="center", va="center", fontsize=9)
        ax.text(i, ph[i]+pm[i]/2,  f"{pm[i]:.0%}", ha="center", va="center", fontsize=9)
    ax.legend()
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,"05_paid_free_100pct.png"), dpi=180); plt.close(fig)

# 6) Heatmap diferențe HIT vs MISS pe profil (mean z-scores)
def chart_heatmap_profile(df):
    cols = [c for c in ["z_ga90","z_xgxa90","z_kp90","z_progP90","z_progRun90","z_duel_win_pct","z_aerial_win_pct"] if c in df.columns]
    hit = df[(df["outcome"]=="HIT") & (df["minutes"]>=MIN_MINUTES)]
    miss= df[(df["outcome"]=="MISS")& (df["minutes"]>=MIN_MINUTES)]
    if len(hit)==0 or len(miss)==0 or len(cols)==0: return
    v = np.vstack([ [np.nanmean(hit[c]), np.nanmean(miss[c])] for c in cols ]).T  # 2 x n
    fig = plt.figure(figsize=(10,4)); ax = fig.add_subplot(111)
    im = ax.imshow(v, aspect="auto")
    ax.set_yticks([0,1]); ax.set_yticklabels(["HIT median", "MISS median"])
    ax.set_xticks(np.arange(len(cols))); ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_title("Profiluri comparative (z-score) — HIT vs MISS")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i,j]:.2f}", ha="center", va="center", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,"06_heatmap_hit_vs_miss.png"), dpi=180); plt.close(fig)

# === rulează toate ===
chart_fee_vs_impact(merged)
chart_roi_paid(merged)
chart_free_hits(merged)
chart_club_roi(merged)
chart_paid_free_100(merged)
chart_heatmap_profile(merged)

print("Gata. Grafice salvate în:", os.path.abspath(OUT_DIR))
