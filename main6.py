# -*- coding: utf-8 -*-
# -----------------------------------------------------------
# ROM U21 transfers (born >= 2002-01-01) — charts + quantile HIT/MISS
# Dep: pandas, numpy, matplotlib (fara seaborn)
# Ruleaza: python u21_ro_charts.py
# -----------------------------------------------------------

import os, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =================== CONFIG ===================
TRANSFERS_ONLY = "players_stats_transfers_only_from_list.csv"  # brut (are birthDate, birthArea.name)
ALL_PLAYERS    = "players_stats_init.csv"                      # toata liga (baseline)
AGG_CACHE      = "transfers_agg_metrics.csv"                   # reutilizat daca exista
OUT_DIR        = "out_u21_ro"

CUTOFF_DATE = pd.Timestamp("2002-01-01")  # criteriu U21
MIN_MINUTES = 360                         # eligibilitate
CLASS_MODE  = "quantile"                  # "quantile" (recomandat) sau "fixed"

# Cuantile pe pozitie (pentru "quantile")
Q_HIT, Q_MISS = 0.65, 0.35
# Praguri fixe (pentru "fixed")
HIT_Z, MISS_Z = +0.50, -0.50

# Coloana exacta pentru "tara" + valoarea pentru Romania
NAT_COL   = "birthArea.name"
ROM_VALUE = "Romania"

os.makedirs(OUT_DIR, exist_ok=True)

# ======= lista 'paid' (mapping fee din mesajul tau) =======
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
Louis Munteanu – €2.30m (de la Fiorentina) 
Transfermarkt
Luka Gojković – €150k (de la Javor-Matiš) 
Transfermarkt
Franz Stolz – €50k (de la Genoa – împrumut GK; fee indicat ca €50k) 
Transfermarkt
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

# =================== HELPERS ===================
def strip_diacritics(s: str) -> str:
    if s is None: return ""
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))

def norm_name(s: str) -> str:
    s = strip_diacritics(s).lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def parse_paid_list(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        t = line.strip()
        if not t or t.lower()=="transfermarkt":
            continue
        if "–" in t and ("€" in t or "sumă nedivulgată" in t.lower()):
            name = t.split("–")[0].strip()
            fee = None
            m = re.search(r"€\s*([0-9]+(?:\.[0-9]+)?)\s*([mk])", t, flags=re.IGNORECASE)
            if m:
                val = float(m.group(1)); mult = m.group(2).lower()
                fee = val * (1_000_000 if mult=="m" else 1_000)
            rows.append({"name_norm": norm_name(name), "fee_eur": fee, "paid_unknown": ("sumă nedivulgată" in t.lower())})
    df = pd.DataFrame(rows)
    if df.empty: return pd.DataFrame(columns=["name_norm","fee_eur","paid_unknown"])
    return df.sort_values("fee_eur", ascending=False).groupby("name_norm", as_index=False).first()

def keep_existing(df, cols):
    return [c for c in cols if c in df.columns]

def aggregate_player_team(df: pd.DataFrame) -> pd.DataFrame:
    keys = [c for c in ["playerId","teams.name","seasonId"] if c in df.columns]
    g = df.groupby(keys, as_index=False)

    metric_cols = keep_existing(df, [
        "total.matches","total.minutesOnField","total.goals","total.assists",
        "total.xgShot","total.xgAssist","total.expectedGoals","total.expectedAssists",
        "total.keyPasses","total.progressivePasses","total.successfulProgressivePasses",
        "total.shots","total.shotsOnTarget","total.progressiveRun",
        "total.duels","total.duelsWon","total.aerialDuels","total.aerialDuelsWon"
    ])
    agg_num = g[metric_cols].sum() if metric_cols else g.size().to_frame("rows").reset_index()

    def first_nonnull(s):
        for v in s:
            if pd.notna(v) and str(v).strip()!="": return v
        return np.nan

    name_cols  = keep_existing(df, ["firstName","lastName","shortName"])
    birth_cols = keep_existing(df, ["birthDate","BirthDate","birthdate","dateOfBirth","teamPlayers.birthDate"])
    nat_cols   = keep_existing(df, [NAT_COL])

    agg = agg_num
    if name_cols:
        agg = agg.merge(g[name_cols].agg(first_nonnull), on=keys, how="left")
    if birth_cols:
        agg = agg.merge(g[birth_cols].agg(first_nonnull), on=keys, how="left")
    if nat_cols:
        agg = agg.merge(g[nat_cols].agg(first_nonnull), on=keys, how="left")

    # pozitie primara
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

    agg["full_name"] = (agg.get("firstName","").fillna("").astype(str).str.strip()+" "+
                        agg.get("lastName","").fillna("").astype(str).str.strip()).str.strip()
    return agg

def with_per90(df: pd.DataFrame) -> pd.DataFrame:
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

def build_or_load_agg() -> pd.DataFrame:
    if os.path.exists(AGG_CACHE):
        tr = pd.read_csv(AGG_CACHE, low_memory=False)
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
        league_stats[m] = {"mean": ser.mean(), "std": ser.std(ddof=0) if ser.std(ddof=0)>0 else np.nan}
    def zscore(s, m):
        mu, sd = league_stats[m]["mean"], league_stats[m]["std"]
        if pd.isna(sd) or sd==0: return pd.Series(np.nan, index=s.index)
        return (s - mu)/sd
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
    tr.to_csv(AGG_CACHE, index=False)
    return tr

# --- ROM U21 filter (birthDate + birthArea.name == Romania) ---
def attach_birth_nat_and_filter_u21_ro(tr: pd.DataFrame) -> pd.DataFrame:
    """Atașează birthDate + birthArea.name din brut dacă lipsesc și filtrează ROM U21."""
    need_birth = "birthDate" not in tr.columns
    need_nat   = NAT_COL not in tr.columns

    if need_birth or need_nat:
        header = pd.read_csv(TRANSFERS_ONLY, nrows=0)
        cols = [c for c in ["playerId","teams.name","seasonId","birthDate", NAT_COL] if c in header.columns]
        if "birthDate" not in cols or NAT_COL not in cols:
            raise ValueError("Fișierul brut nu conține coloanele necesare: 'birthDate' și/sau 'birthArea.name'.")
        raw = pd.read_csv(TRANSFERS_ONLY, usecols=cols, low_memory=False)

        keys = [c for c in ["playerId","teams.name","seasonId"] if c in tr.columns and c in raw.columns]
        def first_nonnull(s):
            for v in s:
                if pd.notna(v) and str(v).strip()!="": return v
            return np.nan
        g = raw.groupby(keys, as_index=False).agg({c:first_nonnull for c in cols if c not in keys})
        tr = tr.merge(g, on=keys, how="left")

    bd = pd.to_datetime(tr["birthDate"], errors="coerce")
    tr["birthDate_parsed"] = bd
    # Roman = exact "Romania" (case-insensitive, trim)
    tr["is_rom"] = tr[NAT_COL].astype(str).str.strip().str.casefold().eq(ROM_VALUE.casefold())

    out = tr[(bd >= CUTOFF_DATE) & (tr["is_rom"]==True)].copy()
    return out

def pos_group(val) -> str:
    s = str(val)[:1].upper()
    return s if s in {"F","M","D","G"} else "U"

def classify_quantile(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["minutes"] = out.get("minutes", out.get("total.minutesOnField", 0)).fillna(0)
    out["pos_group"] = out.get("primary_position_code", "U").apply(pos_group)
    out["outcome"] = "unclear"
    elig = out["minutes"] >= MIN_MINUTES

    def q_bounds(sub):
        vals = sub["impact_index"].replace([np.inf,-np.inf], np.nan).dropna().values
        if len(vals) < 5: return (np.nan, np.nan)
        return (np.nanpercentile(vals, Q_MISS*100),
                np.nanpercentile(vals, Q_HIT*100))

    bounds = {pg: q_bounds(sub) for pg, sub in out.loc[elig].groupby("pos_group")}
    overall = q_bounds(out.loc[elig])
    for pg, (q_miss, q_hit) in list(bounds.items()):
        if np.isnan(q_miss) or np.isnan(q_hit):
            bounds[pg] = overall

    for pg, (q_miss, q_hit) in bounds.items():
        m = elig & (out["pos_group"]==pg)
        out.loc[m & (out["impact_index"] <= q_miss), "outcome"] = "MISS"
        out.loc[m & (out["impact_index"] >= q_hit),  "outcome"] = "HIT"
    return out

def classify_fixed(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["minutes"] = out.get("minutes", out.get("total.minutesOnField", 0)).fillna(0)
    out["outcome"] = "unclear"
    elig = out["minutes"] >= MIN_MINUTES
    out.loc[elig & (out["impact_index"] >= HIT_Z),  "outcome"] = "HIT"
    out.loc[elig & (out["impact_index"] <= MISS_Z), "outcome"] = "MISS"
    return out

def savefig(fig, name):
    fig.tight_layout()
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("saved:", p)

# =================== MAIN ===================
if __name__ == "__main__":
    tr  = build_or_load_agg()
    ro_u21 = attach_birth_nat_and_filter_u21_ro(tr)

    # mapare paid/free (optional pentru graficele G)
    fees = parse_paid_list(PAID_LIST)
    ro_u21["name_norm"] = (ro_u21.get("full_name","").fillna("")
                           .where(ro_u21.get("full_name","").fillna("")!="", ro_u21.get("shortName","").fillna(""))).map(norm_name)
    ro_u21 = ro_u21.merge(fees, on="name_norm", how="left")
    ro_u21["fee_eur"] = ro_u21["fee_eur"].fillna(0)
    ro_u21["transfer_type"] = np.where(ro_u21["fee_eur"]>0, "paid",
                                np.where(ro_u21["paid_unknown"].fillna(False),"paid_unknown","free"))

    # clasificare
    classified = classify_quantile(ro_u21) if CLASS_MODE.lower()=="quantile" else classify_fixed(ro_u21)

    # ---------- GRAFICE ----------
    elig = classified["minutes"] >= MIN_MINUTES

    # C) Minutes vs Impact (cu nume pe puncte) — cerinta ta
    fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
    for outcome, marker in [("HIT","o"), ("MISS","x"), ("unclear","^")]:
        sub = classified[classified["outcome"]==outcome]
        if len(sub)>0:
            ax.scatter(sub["minutes"], sub["impact_index"], marker=marker, label=outcome)
            # eticheteaza fiecare punct cu numele
            for _, r in sub.iterrows():
                try:
                    ax.annotate(str(r.get("full_name","")), (float(r["minutes"]), float(r["impact_index"])),
                                xytext=(3,3), textcoords="offset points", fontsize=8)
                except Exception:
                    pass
    ax.axvline(MIN_MINUTES, linestyle="--", linewidth=1)
    ax.set_xlabel("Minute jucate"); ax.set_ylabel("Impact Index")
    ax.set_title("ROM U21 — Minute vs Impact (cu etichete)")
    ax.legend(title="Outcome")
    ax.grid(True, linestyle=":", linewidth=0.6)
    savefig(fig, "C_u21RO_minutes_vs_impact_names.png")

    # D) Top 12 ROM U21 dupa impact (eligibili)
    top12 = classified[elig].sort_values("impact_index", ascending=False).head(12)
    if len(top12)>0:
        fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
        y = np.arange(len(top12))[::-1]
        names = top12["full_name"].astype(str) + " (" + top12["teams.name"].astype(str) + ")"
        ax.barh(y, top12["impact_index"].values)
        ax.set_yticks(y); ax.set_yticklabels(names)
        ax.set_xlabel("Impact Index"); ax.set_title("ROM U21 — Top 12 impact (≥360')")
        for yi, v in zip(y, top12["impact_index"].values):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
        ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
        savefig(fig, "D_u21RO_top12_impact.png")

    # E) xG+xA/90 vs pase progresive/90 (eligibili), cu roluri + etichete outlieri
    if "xgxa90" in classified.columns and "progP90" in classified.columns:
        fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
        cls = classified[elig].copy()
        if "primary_position_code" in cls.columns:
            cls["pos_group"] = cls["primary_position_code"].apply(lambda v: pos_group(v))
            for code, marker in [("F","o"), ("M","s"), ("D","^"), ("G","X"), ("U",".")]:
                sub = cls[cls["pos_group"]==code]
                if len(sub)>0:
                    ax.scatter(sub["xgxa90"], sub["progP90"], marker=marker, label=code)
        else:
            ax.scatter(cls["xgxa90"], cls["progP90"])
        cls["score"] = cls["xgxa90"].fillna(0).rank(pct=True) + cls["progP90"].fillna(0).rank(pct=True)
        for _, r in cls.sort_values("score", ascending=False).head(10).iterrows():
            ax.annotate(str(r.get("full_name","")), (r["xgxa90"], r["progP90"]),
                        xytext=(3,3), textcoords="offset points", fontsize=8)
        ax.set_xlabel("xG+xA per 90"); ax.set_ylabel("Pase progresive per 90")
        ax.set_title("ROM U21 — creatori vs finalizatori (eligibili)")
        ax.legend(title="Poz.")
        ax.grid(True, linestyle=":", linewidth=0.6)
        savefig(fig, "E_u21RO_xgxa_vs_progP.png")

    # F) Impact mediu pe club (ROM U21 eligibili) + n
    club = classified[elig].groupby("teams.name", as_index=False).agg(
        impact_mean=("impact_index","mean"),
        n=("playerId","nunique")
    ).sort_values("impact_mean", ascending=False)
    if len(club)>0:
        fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
        x = np.arange(len(club))
        ax.bar(x, club["impact_mean"].values)
        ax.set_xticks(x); ax.set_xticklabels(club["teams.name"], rotation=45, ha="right")
        ax.set_xlabel("Club"); ax.set_ylabel("Impact Index (medie)")
        ax.set_title("ROM U21 — Impact mediu pe club (eligibili)")
        for xi, (mean_val, n) in enumerate(zip(club["impact_mean"], club["n"])):
            ax.text(xi, mean_val, f" n={int(n)}", rotation=90, va="bottom", fontsize=8)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
        savefig(fig, "F_u21RO_club_impact_mean.png")

    # G) (optional) PAID vs FREE — boxplot impact (eligibili)
    t2 = classified[elig].copy()
    t2["transfer_type"] = t2["transfer_type"].fillna("unknown")
    groups, labels = [], []
    for lbl in ["paid","free","paid_unknown","unknown"]:
        vals = t2.loc[t2["transfer_type"]==lbl, "impact_index"].replace([np.inf,-np.inf], np.nan).dropna().values
        if len(vals)>0:
            groups.append(vals); labels.append(lbl)
    if groups:
        fig = plt.figure(figsize=(8,5)); ax = fig.add_subplot(111)
        ax.boxplot(groups, labels=labels, showfliers=False)
        for i, vals in enumerate(groups, start=1):
            xj = np.random.normal(i, 0.04, size=len(vals))
            ax.scatter(xj, vals, s=10, alpha=0.6)
        ax.set_title("ROM U21 — Impact (eligibili) by transfer type")
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
        savefig(fig, "G_u21RO_impact_by_transfer_type.png")

    # ---------- CSV ----------
    cols_show = [c for c in [
        "full_name","teams.name","primary_position_name","primary_position_code",
        "birthDate", NAT_COL, "minutes","impact_index","ga90","xgxa90","kp90","progP90",
        "duel_win_pct","aerial_win_pct","outcome","transfer_type"
    ] if c in classified.columns]
    view = classified[cols_show].copy()
    view["eligible"] = (view["minutes"] >= MIN_MINUTES).astype(int)
    sort_keys, ascending = ["eligible","outcome","impact_index"], [False, True, False]
    if "impact_index" not in view.columns: sort_keys.remove("impact_index"); ascending.remove(False)
    view = view.sort_values(sort_keys, ascending=ascending).drop(columns=["eligible"], errors="ignore")

    out_csv = os.path.join(OUT_DIR, "u21RO_transfers_2002plus_classified.csv")
    view.to_csv(out_csv, index=False)
    print("\nCSV salvat:", os.path.abspath(out_csv))
