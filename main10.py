# -*- coding: utf-8 -*-
# -----------------------------------------------------------
# Superliga 2024/25 — Weighted Club Averages (minute-weighted)
# Ce face:
#  - Construiește agregatul (transferați) + Impact Index (z-blend vs ligă)
#  - Clasifică HIT/MISS (fixed sau quantile) cu prag de eligibilitate la minute
#  - Calculează pe club:
#       * impact_wmean = media Impact Index ponderată cu minute
#       * hit_balance_minutes = (min_HIT - min_MISS) / min_total   ∈ [-1, 1]
#  - Salvează CSV + 3 grafice principale + 2 grafice extra (clasament din CSV și
#    oglindă cu clasamentul real furnizat)
# Dep: pandas, numpy, matplotlib (fără seaborn)
# Rulează: python weighted_transfer_quality.py
# -----------------------------------------------------------

import os, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =================== CONFIG ===================
TRANSFERS_ONLY = "players_stats_transfers_only_from_list.csv"  # doar transferații (brut)
ALL_PLAYERS    = "players_stats_init.csv"                      # toată liga (baseline)
AGG_CACHE      = "transfers_agg_metrics.csv"                   # refolosit dacă există
OUT_DIR        = "out_weighted"

MIN_MINUTES = 360
CLASS_MODE  = "fixed"      # "fixed" (HIT_Z/MISS_Z) sau "quantile"
HIT_Z, MISS_Z = +0.50, -0.50
Q_HIT, Q_MISS = 0.65, 0.35 # folosit doar dacă CLASS_MODE="quantile"

os.makedirs(OUT_DIR, exist_ok=True)

# =================== HELPERI ===================
def keep_existing(df, cols):
    return [c for c in cols if c in df.columns]

def aggregate_player_team(df: pd.DataFrame) -> pd.DataFrame:
    """Agregare pe jucător x club x sezon + nume și poziție primară."""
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
    agg = agg_num
    if name_cols:
        agg = agg.merge(g[name_cols].agg(first_nonnull), on=keys, how="left")

    # Poziție primară (după cele mai multe minute; fallback pe percent)
    _primary_pos = None
    if "positions.position.name" in df.columns:
        if "total.minutesOnField" in df.columns:
            def _primary_pos(group):
                idx = group["total.minutesOnField"].idxmax()
                return pd.Series({
                    "primary_position_name": group.loc[idx,"positions.position.name"],
                    "primary_position_code": group.loc[idx,"positions.position.code"]
                })
        elif "positions.percent" in df.columns:
            def _primary_pos(group):
                idx = group["positions.percent"].idxmax()
                return pd.Series({
                    "primary_position_name": group.loc[idx,"positions.position.name"],
                    "primary_position_code": group.loc[idx,"positions.position.code"]
                })
    if _primary_pos is not None:
        pos = df.groupby(keys).apply(_primary_pos).reset_index()
        agg = agg.merge(pos, on=keys, how="left")

    # Nume complet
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
    """Construiește sau încarcă agregatul transferaților + Impact Index (z-blend vs ligă)."""
    if os.path.exists(AGG_CACHE):
        tr = pd.read_csv(AGG_CACHE, low_memory=False)
        if "minutes" not in tr.columns:
            tr["minutes"] = tr.get("total.minutesOnField", 0)
        return tr

    df_tr  = pd.read_csv(TRANSFERS_ONLY, low_memory=False)
    df_all = pd.read_csv(ALL_PLAYERS,    low_memory=False)

    tr = aggregate_player_team(df_tr)
    al = aggregate_player_team(df_all)

    tr = with_per90(tr); al = with_per90(al)

    # z-scores vs ligă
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

    # Impact Index (ponderi normalizate)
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

def pos_group(val) -> str:
    s = str(val)[:1].upper()
    return s if s in {"F","M","D","G"} else "U"

def classify_players(df: pd.DataFrame) -> pd.DataFrame:
    """HIT/MISS după CLASS_MODE (fixed sau quantile), cu eligibil ≥ MIN_MINUTES."""
    out = df.copy()
    out["minutes"] = out.get("minutes", out.get("total.minutesOnField", 0)).fillna(0)
    out["eligible"] = out["minutes"] >= MIN_MINUTES
    out["outcome"]  = "unclear"

    if CLASS_MODE.lower() == "fixed":
        out.loc[out["eligible"] & (out["impact_index"]>=HIT_Z),  "outcome"] = "HIT"
        out.loc[out["eligible"] & (out["impact_index"]<=MISS_Z), "outcome"] = "MISS"
        return out

    # quantile per poziție (fallback global)
    out["pos_group"] = out.get("primary_position_code","U").apply(pos_group)
    elig = out[out["eligible"]]
    def q_bounds(sub):
        v = sub["impact_index"].replace([np.inf,-np.inf], np.nan).dropna().values
        if len(v) < 5: return (np.nan, np.nan)
        return (np.nanpercentile(v, Q_MISS*100), np.nanpercentile(v, Q_HIT*100))
    bounds = {pg: q_bounds(s) for pg, s in elig.groupby("pos_group")}
    overall = q_bounds(elig)
    for pg,(L,H) in list(bounds.items()):
        if np.isnan(L) or np.isnan(H): bounds[pg] = overall

    for pg,(L,H) in bounds.items():
        m = out["eligible"] & (out["pos_group"]==pg)
        out.loc[m & (out["impact_index"]<=L), "outcome"] = "MISS"
        out.loc[m & (out["impact_index"]>=H), "outcome"] = "HIT"

    return out

def savefig(fig, name):
    fig.tight_layout()
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("saved:", p)

# =================== PLOTS DIN CSV (clasament) + OGLINDĂ CU CLASAMENTUL REAL ===================
def plot_rank_from_csv(csv_path: str, out_png: str):
    """Desenează un clasament (bară orizontală) pe baza 'impact_wmean' din CSV."""
    if not os.path.exists(csv_path):
        print(f"Skip rank_from_csv: nu există {csv_path}")
        return

    df_csv = pd.read_csv(csv_path, encoding="utf-8-sig")

    # găsește coloana cu numele echipei
    team_col = None
    for c in ["teams.name", "team", "club", "Club"]:
        if c in df_csv.columns:
            team_col = c
            break
    if team_col is None:
        print("Skip rank_from_csv: nu găsesc coloana de echipă (teams.name / team / club).")
        return

    metric = "impact_wmean"
    if metric not in df_csv.columns:
        print(f"Skip rank_from_csv: {metric} nu există în CSV.")
        return

    rank = df_csv[[team_col, metric] + [c for c in ["n_eligibles","minutes_tot"] if c in df_csv.columns]].copy()
    rank = rank.dropna(subset=[metric]).sort_values(metric, ascending=False).reset_index(drop=True)

    n = len(rank)
    fig = plt.figure(figsize=(11, max(6, 0.48 * n))); ax = fig.add_subplot(111)
    y = np.arange(n)[::-1]
    vals = rank.loc[::-1, metric].values
    clubs = rank.loc[::-1, team_col].astype(str).values

    ax.barh(y, vals)
    ax.set_yticks(y); ax.set_yticklabels(clubs)
    ax.set_xlabel("Impact Wmean (medie ponderată cu minute)")
    ax.set_title("Clasament — Impact Wmean (din CSV)")

    for yi, idx in enumerate(rank.index[::-1]):
        v = rank.loc[idx, metric]
        label = f"  {v:.2f}"
        if "n_eligibles" in rank.columns and pd.notna(rank.loc[idx, "n_eligibles"]):
            label += f"  | n={int(rank.loc[idx,'n_eligibles'])}"
        if "minutes_tot" in rank.columns and pd.notna(rank.loc[idx, "minutes_tot"]):
            label += f" · {int(rank.loc[idx,'minutes_tot'])}′"
        ax.text(v, yi, label, va="center", fontsize=9)

    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    fig.tight_layout(); fig.savefig(out_png, dpi=180); plt.close(fig)
    print(f"saved: {out_png}")

def plot_slope_vs_real(csv_path: str, out_png: str):
    """Oglindă: ranking după Impact Wmean vs clasamentul real (ordine furnizată)."""
    if not os.path.exists(csv_path):
        print(f"Skip slopegraph: nu există {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if "teams.name" not in df.columns or "impact_wmean" not in df.columns:
        print("Skip slopegraph: CSV-ul nu conține 'teams.name' și 'impact_wmean'.")
        return

    # rank 1 = cel mai mare impact_wmean
    eff = (df[["teams.name","impact_wmean"]]
           .dropna(subset=["impact_wmean"])
           .sort_values("impact_wmean", ascending=False)
           .reset_index(drop=True))
    eff["eff_rank"] = eff.index + 1

    # normalizare simplă pt match nume
    def strip_diacritics(s):
        return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))
    def norm(s):
        s = strip_diacritics(s).lower()
        s = re.sub(r"[^a-z0-9 ]+", " ", s)
        return re.sub(r"\s+", " ", s).strip()
    eff["name_norm"] = eff["teams.name"].map(norm)

    # clasamentul real (în ordinea dată de tine)
    REAL_ORDER_RAW = [
        "FCSB","CFR","CRAIOVA","U CLUJ","rapid","dinamo","hermanstad","otelul",
        "petrolul","uta","farul","botosani","iasi","slobozia","sepsi","buzau"
    ]
    ALIAS_TO_CSV = {
        "fcsb": "FCS Bucuresti",
        "cfr": "CFR Cluj",
        "craiova": "Universitatea Craiova",
        "u cluj": "Universitatea Cluj",
        "rapid": "Rapid Bucuresti",
        "dinamo": "Dinamo Bucuresti",
        "hermanstad": "Hermannstadt",
        "hermannstadt": "Hermannstadt",
        "otelul": "Otelul",
        "petrolul": "Petrolul 52",
        "uta": "UTA Arad",
        "farul": "Farul Constanta",
        "botosani": "Botosani",
        "iasi": "Poli Iasi",
        "slobozia": "Unirea Slobozia",
        "sepsi": "Sepsi",
        "buzau": "AS FC Buzau",
    }

    real_rows = []
    for i, raw in enumerate(REAL_ORDER_RAW, start=1):
        key = norm(raw)
        csv_name = ALIAS_TO_CSV.get(key, raw)
        real_rows.append({"real_rank": i, "name_norm": norm(csv_name), "label": csv_name})
    real = pd.DataFrame(real_rows)

    merged = real.merge(eff[["name_norm","teams.name","eff_rank"]], on="name_norm", how="left")
    if merged["eff_rank"].isna().any():
        missing = merged.loc[merged["eff_rank"].isna(), "label"].tolist()
        print("Atenție: nu s-au găsit în CSV (verifică mapping-ul):", missing)
        merged = merged.dropna(subset=["eff_rank"])

    if merged.empty:
        print("Skip slopegraph: nu am putut alinia niciun club.")
        return

    # slopegraph
    fig = plt.figure(figsize=(10, 9)); ax = fig.add_subplot(111)
    left_x, right_x = 0, 1
    y_left  = merged["eff_rank"].values
    y_right = merged["real_rank"].values
    labels  = merged["label"].astype(str).values

    ax.set_ylim(0.5, len(merged) + 0.5)
    ax.invert_yaxis()

    delta = y_right - y_left
    for yl, yr, name, d in zip(y_left, y_right, labels, delta):
        color = "#2ca02c" if d > 0 else ("#d62728" if d < 0 else "#7f7f7f")
        ax.plot([left_x, right_x], [yl, yr], color=color, linewidth=2, alpha=0.9)
        ax.text(left_x - 0.02, yl, f"{int(yl)}. {name}", ha="right", va="center", fontsize=9)
        ax.text(right_x + 0.02, yr, f"{int(yr)}. {name}", ha="left",  va="center", fontsize=9)
        ax.text(0.5, (yl+yr)/2, f"{int(d):+d}", ha="center", va="center", fontsize=8, color=color)

    ax.scatter([left_x]*len(y_left), y_left, s=10, color="black")
    ax.scatter([right_x]*len(y_right), y_right, s=10, color="black")
    ax.text(left_x, 0.1,  "Eficiența transferurilor\n(Impact Wmean — rank)", ha="center", va="bottom",
            fontsize=11, fontweight="bold")
    ax.text(right_x, 0.1, "Clasamentul real", ha="center", va="bottom",
            fontsize=11, fontweight="bold")

    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-0.15, 1.15)
    ax.set_title("Oglindă: Eficiența transferurilor vs Clasament real", pad=20)
    ax.grid(False)

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.tight_layout(); fig.savefig(out_png, dpi=180); plt.close(fig)
    print("saved:", out_png)

# =================== MAIN ===================
if __name__ == "__main__":
    # 1) Build/load agregat
    tr = build_or_load_agg()

    # 2) Clasificare HIT/MISS
    classified = classify_players(tr)

    # 3) Doar eligibili (≥ MIN_MINUTES) pentru indicatorii de club
    el = classified[classified["eligible"]].copy()

    # 4) Indicatori ponderați pe minute pe club
    def team_weighted(g):
        mt = g["minutes"].sum()
        mH = g.loc[g["outcome"]=="HIT",  "minutes"].sum()
        mM = g.loc[g["outcome"]=="MISS", "minutes"].sum()
        mU = g.loc[g["outcome"]=="unclear","minutes"].sum()
        impact_wmean = (g["impact_index"]*g["minutes"]).sum()/mt if mt>0 else np.nan
        hit_balance  = (mH - mM)/mt if mt>0 else np.nan
        return pd.Series({
            "n_eligibles": len(g),
            "minutes_tot": mt,
            "hit_rate_raw": (g["outcome"]=="HIT").mean(),   # % jucători (context)
            "miss_rate_raw": (g["outcome"]=="MISS").mean(),
            "hit_rate_w": mH/mt if mt>0 else 0.0,           # % minute HIT
            "miss_rate_w": mM/mt if mt>0 else 0.0,          # % minute MISS
            "unclear_rate_w": mU/mt if mt>0 else 0.0,       # % minute UNCLEAR
            "impact_wmean": impact_wmean,                   # media Impact Index ponderată cu minute
            "hit_balance_minutes": hit_balance              # (-1..+1)
        })

    clubW = el.groupby("teams.name").apply(team_weighted).reset_index()

    # 5) Salvează scoreboard (ponderat cu minute)
    out_cols = ["teams.name","impact_wmean","hit_balance_minutes",
                "hit_rate_w","miss_rate_w","unclear_rate_w",
                "n_eligibles","minutes_tot","hit_rate_raw","miss_rate_raw"]
    clubW[out_cols].sort_values(["impact_wmean","hit_balance_minutes","n_eligibles"],
                                ascending=[False, False, False])\
                   .to_csv(os.path.join(OUT_DIR, "teams_transfer_scoreboard_WEIGHTED.csv"), index=False)

    # =================== GRAFICE PRINCIPALE ===================
    # E1) CLASAMENT VIZUAL — după impact_wmean
    rankC = clubW.sort_values("impact_wmean", ascending=False).reset_index(drop=True)
    y = np.arange(len(rankC))[::-1]  # locul 1 sus
    fig = plt.figure(figsize=(11, max(6, 0.48*len(rankC)))); ax = fig.add_subplot(111)
    vals  = rankC.loc[::-1, "impact_wmean"].values
    clubs = rankC.loc[::-1, "teams.name"].astype(str).values
    ax.barh(y, vals)
    ax.set_yticks(y); ax.set_yticklabels(clubs)
    ax.set_xlabel("Impact Index — medie ponderată cu minute (eligibili ≥360’)")
    ax.set_title("Clasament pe club: cât bine au produs, în volum, noii veniți")
    for yi,(v,n,mt) in enumerate(zip(vals,
                                     rankC.loc[::-1,"n_eligibles"].values,
                                     rankC.loc[::-1,"minutes_tot"].values)):
        if not np.isnan(v):
            ax.text(v, yi, f"  {v:.2f} | n={int(n)} | {int(mt)}′", va="center", fontsize=9)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    savefig(fig, "R_weighted_rank_impact_wmean.png")

    # E2) BALANȚĂ HIT–MISS pe minute ([-1 … +1])
    bal = clubW.sort_values("hit_balance_minutes", ascending=False).reset_index(drop=True)
    y = np.arange(len(bal))[::-1]
    fig = plt.figure(figsize=(11, max(6, 0.48*len(bal)))); ax = fig.add_subplot(111)
    vals  = bal.loc[::-1, "hit_balance_minutes"].values
    clubs = bal.loc[::-1, "teams.name"].astype(str).values
    ax.barh(y, vals)
    ax.set_yticks(y); ax.set_yticklabels(clubs)
    ax.set_xlabel("Balanță HIT–MISS pe minute  ((min_HIT − min_MISS) / min_tot)")
    ax.set_title("Cine a dat minute jucătorilor care au confirmat (mai mult HIT decât MISS)")
    for yi,(v,n,mt) in enumerate(zip(vals,
                                     bal.loc[::-1,"n_eligibles"].values,
                                     bal.loc[::-1,"minutes_tot"].values)):
        if not np.isnan(v):
            ax.text(v, yi, f"  {v:+.2f} | n={int(n)} | {int(mt)}′", va="center", fontsize=9)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    savefig(fig, "R_weighted_balance_hit_miss.png")

    # E3) 100% STACKED — compoziție din minute (HIT / MISS / Unclear) în ordinea E1
    stack = clubW.set_index("teams.name").loc[rankC["teams.name"]].reset_index()
    H = stack["hit_rate_w"].values
    M = stack["miss_rate_w"].values
    U = stack["unclear_rate_w"].values
    y = np.arange(len(stack))[::-1]
    fig = plt.figure(figsize=(11, max(6, 0.48*len(stack)))); ax = fig.add_subplot(111)
    ax.barh(y, H, label="HIT (minute)")
    ax.barh(y, M, left=H, label="MISS (minute)")
    ax.barh(y, U, left=H+M, label="Unclear (minute)")
    ax.set_yticks(y); ax.set_yticklabels(stack.loc[::-1,"teams.name"])
    ax.set_xlim(0,1); ax.set_xlabel("Compoziție din minutele noilor veniți (eligibili, 100%)")
    ax.set_title("Distribuția minutelor jucate: HIT / MISS / Unclear (ponderat pe minute)")
    for yi,(h,m) in enumerate(zip(H[::-1], M[::-1])):
        ax.text(h/2, y[::-1][yi], f"{h:.0%}", ha="center", va="center", fontsize=8)
        ax.text(h+m/2, y[::-1][yi], f"{m:.0%}", ha="center", va="center", fontsize=8)
    ax.legend(loc="lower right"); ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    savefig(fig, "R_weighted_100pct_minutes.png")

    print("\nCSV (minute-weighted):", os.path.abspath(os.path.join(OUT_DIR, "teams_transfer_scoreboard_WEIGHTED.csv")))
    print("Imagini în:", os.path.abspath(OUT_DIR))

    # =================== GRAFICE EXTRA DIN CSV ===================
    csv_file = os.path.join(OUT_DIR, "teams_transfer_scoreboard_WEIGHTED.csv")
    plot_rank_from_csv(csv_file, os.path.join(OUT_DIR, "RANK_from_csv.png"))
    plot_slope_vs_real(csv_file, os.path.join(OUT_DIR, "R_compare_efficiency_vs_real.png"))
