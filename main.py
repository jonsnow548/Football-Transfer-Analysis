# =======================
# CONFIG
# =======================
TRANSFERS_CSV = "players_stats_transfers_only_from_list.csv"  # doar jucători transferați
ALLPLAYERS_CSV = "players_stats_init.csv"                     # toată liga (baseline)
OUT_DIR = "out_figs"                                          # unde salvăm graficele
MIN_MINUTES_SOLID = 360                                       # prag pt. top/bottom liste

# Dacă ai META opțional (pentru plătit vs gratis), pune aici:
# Coloane așteptate: full_name, teams.name, transfer_type (paid/free), fee_eur (numeric sau 0)
META_CSV = None  # ex: "transfer_metadata.csv" sau lasă None


# =======================
# IMPORTS
# =======================
import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs(OUT_DIR, exist_ok=True)

# =======================
# UTILS
# =======================
def keep_existing(df, cols):
    return [c for c in cols if c in df.columns]

def with_per90(df):
    df = df.copy()
    mins = df.get("total.minutesOnField", pd.Series(0, index=df.index)).replace(0, np.nan)

    if "total.goals" in df.columns: df["g90"] = df["total.goals"] * 90 / mins
    if "total.assists" in df.columns: df["a90"] = df["total.assists"] * 90 / mins

    if "total.xgShot" in df.columns:
        df["xg90"] = df["total.xgShot"] * 90 / mins
    elif "total.expectedGoals" in df.columns:
        df["xg90"] = df["total.expectedGoals"] * 90 / mins

    if "total.xgAssist" in df.columns:
        df["xa90"] = df["total.xgAssist"] * 90 / mins
    elif "total.expectedAssists" in df.columns:
        df["xa90"] = df["total.expectedAssists"] * 90 / mins

    if "total.keyPasses" in df.columns: df["kp90"] = df["total.keyPasses"] * 90 / mins
    if "total.shots" in df.columns: df["shots90"] = df["total.shots"] * 90 / mins
    if "total.shotsOnTarget" in df.columns: df["sot90"] = df["total.shotsOnTarget"] * 90 / mins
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

    # numeric sum
    metric_cols = keep_existing(df, [
        "total.matches","total.minutesOnField","total.goals","total.assists",
        "total.xgShot","total.xgAssist","total.expectedGoals","total.expectedAssists",
        "total.keyPasses","total.progressivePasses","total.successfulProgressivePasses",
        "total.shots","total.shotsOnTarget",
        "total.duels","total.duelsWon","total.aerialDuels","total.aerialDuelsWon",
        "total.progressiveRun"
    ])
    agg_num = g[metric_cols].sum() if metric_cols else g.size().to_frame("rows").reset_index()

    # names (pick first non-null)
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

    # primary position (by max minutes if available, altfel max positions.percent)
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
    else:
        agg["primary_position_name"] = np.nan
        agg["primary_position_code"] = np.nan

    # full_name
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
    # Greutăți implicite (normalizează automat după disponibilitate)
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

def label_points(ax, data, xcol, ycol, namecol, n=15):
    # Anotează top n și bottom n după ycol (impact_index)
    d = data.sort_values(ycol, ascending=False)
    for _, r in d.head(n).iterrows():
        ax.annotate(str(r[namecol]), (r[xcol], r[ycol]), xytext=(3,3), textcoords="offset points", fontsize=8)
    d = data.sort_values(ycol, ascending=True)
    for _, r in d.head(n).iterrows():
        ax.annotate(str(r[namecol]), (r[xcol], r[ycol]), xytext=(3,-10), textcoords="offset points", fontsize=8)

# =======================
# LOAD & PREP
# =======================
df_tr = pd.read_csv(TRANSFERS_CSV, low_memory=False)
df_all = pd.read_csv(ALLPLAYERS_CSV, low_memory=False)

tr = aggregate_player_team(df_tr)
al = aggregate_player_team(df_all)

tr = with_per90(tr)
al = with_per90(al)

tr, league_stats = add_zscores(tr, al)
tr = add_impact_index(tr)
tr["minutes"] = tr.get("total.minutesOnField", 0)

# Optional: meta merge (paid/free/fee)
if META_CSV and os.path.exists(META_CSV):
    meta = pd.read_csv(META_CSV)
    # merge pe nume+club ca să evităm confuziile la nume comune
    tr = tr.merge(meta, on=["full_name","teams.name"], how="left")
else:
    tr["transfer_type"] = np.nan
    tr["fee_eur"] = np.nan

# =======================
# CHART 1 — Scatter Minutes vs Impact Index (cu etichete top/bottom)
# =======================
fig = plt.figure()
ax = fig.add_subplot(111)
ax.scatter(tr["minutes"], tr["impact_index"])
ax.set_xlabel("Minute jucate")
ax.set_ylabel("Impact Index (z-blend vs ligă)")
ax.set_title("Transferuri 2024/25 — Minute vs Impact Index")
label_points(ax, tr[tr["minutes"]>=MIN_MINUTES_SOLID], "minutes", "impact_index", "full_name", n=12)
ax.grid(True, linestyle=":", linewidth=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "01_scatter_minutes_vs_impact.png"), dpi=160)
plt.close(fig)

# =======================
# CHART 2 — Top 15 (impact mare) & CHART 3 — Bottom 15 (impact mic)
# =======================
eligible = tr[tr["minutes"]>=MIN_MINUTES_SOLID].copy()
show_cols = ["full_name","teams.name","minutes","ga90","xgxa90","kp90","progP90","duel_win_pct","impact_index"]
top15 = eligible.sort_values("impact_index", ascending=False).head(15)
bot15 = eligible.sort_values("impact_index", ascending=True).head(15)

def hbar_list(df, title, fname):
    names = df["full_name"].astype(str) + "  (" + df["teams.name"].astype(str) + ")"
    vals = df["impact_index"].values
    y = np.arange(len(df))[::-1]  # invers pentru a avea top sus
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    ax.barh(y, vals)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel("Impact Index")
    ax.set_title(title)
    # valori la capăt
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname), dpi=160)
    plt.close(fig)

hbar_list(top15, "Top 15 transferuri — Impact mare (≥360’)", "02_top15_impact.png")
hbar_list(bot15, "Bottom 15 transferuri — Impact mic (≥360’)", "03_bottom15_impact.png")

# =======================
# CHART 4 — Clasament cluburi după impactul mediu al noilor veniți
# =======================
# =======================
# CHART 4 — Clasament cluburi după impactul mediu al noilor veniți
# (fără warning-ul de FixedFormatter)
# =======================
club = tr.groupby("teams.name", as_index=False).agg(
    impact_index_mean=("impact_index","mean"),
    impact_index_median=("impact_index","median"),
    new_signings=("playerId","nunique"),
    minutes_total=("minutes","sum")
).sort_values("impact_index_mean", ascending=False)

x = np.arange(len(club))  # poziții fixe pentru tichete
fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111)

ax.bar(x, club["impact_index_mean"])
ax.set_xlabel("Club")
ax.set_ylabel("Impact Index (medie)")
ax.set_title("Eficiența cluburilor — impact mediu al noilor veniți")

# setezi atât locatorul cât și formatterul
ax.set_xticks(x)
ax.set_xticklabels(club["teams.name"], rotation=45, ha="right")

# anotează nr. de veniri deasupra barelor
for xi, (club_name, n_sign) in enumerate(club[["teams.name","new_signings"]].values):
    ax.text(xi, club.loc[club["teams.name"]==club_name, "impact_index_mean"].item(),
            f"  n={int(n_sign)}", rotation=90, va="bottom", fontsize=8)

ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "04_club_impact_mean.png"), dpi=160)
plt.close(fig)


# =======================
# CHART 5 — xG+xA/90 vs pase progresive/90 (profil creatori vs finalizatori)
# marker by position code dacă există
# =======================
fig = plt.figure()
ax = fig.add_subplot(111)
xcol, ycol = "xgxa90", "progP90"
if xcol in tr.columns and ycol in tr.columns:
    # marker diferit pe poziții (dacă există)
    pos = tr.get("primary_position_code")
    if pos is not None:
        markers = {"F":"o","M":"s","D":"^","G":"X"}
        # fallback generic: primele litere din code
        for code in sorted(tr["primary_position_code"].fillna("U").apply(lambda s: str(s)[:1]).unique()):
            sub = tr[tr["primary_position_code"].fillna("U").apply(lambda s: str(s)[:1]) == code]
            ax.scatter(sub[xcol], sub[ycol], marker=markers.get(code,"o"), label=code)
        ax.legend(title="Poz.")
    else:
        ax.scatter(tr[xcol], tr[ycol])
    # Anotează câțiva outlieri
    sel = tr[tr["minutes"]>=MIN_MINUTES_SOLID].copy()
    sel["score"] = sel[xcol].fillna(0).rank(pct=True) + sel[ycol].fillna(0).rank(pct=True)
    for _, r in sel.sort_values("score", ascending=False).head(12).iterrows():
        ax.annotate(str(r["full_name"]), (r[xcol], r[ycol]), xytext=(3,3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("xG+xA per 90")
    ax.set_ylabel("Pase progresive per 90")
    ax.set_title("Profil creatori vs finalizatori (transferuri)")
    ax.grid(True, linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "05_xgxa_vs_progP_scatter.png"), dpi=160)
    plt.close(fig)

# =======================
# CHART 6 — Histograme comparative: duel win % și aerial win %
# =======================
for m, title in [("duel_win_pct","Raport victorii în dueluri"), ("aerial_win_pct","Raport victorii aeriene")]:
    if m in tr.columns:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.hist(tr[m].dropna(), bins=25)
        ax.set_xlabel(title)
        ax.set_ylabel("Număr jucători (transferuri)")
        ax.set_title(f"Distribuție — {title}")
        ax.grid(True, linestyle=":", linewidth=0.6)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"06_hist_{m}.png"), dpi=160)
        plt.close(fig)

# =======================
# (OPȚIONAL) CHART 7 — Paid vs Free (dacă avem META_CSV)
# =======================
if META_CSV and os.path.exists(META_CSV):
    t2 = tr.copy()
    t2["transfer_type"] = t2["transfer_type"].fillna("unknown")
    # violin nu e super lizibil în matplotlib simplu -> facem boxplot + scatter
    for metric in ["impact_index","ga90","xgxa90","progP90"]:
        if metric in t2.columns:
            fig = plt.figure()
            ax = fig.add_subplot(111)
            groups = []
            labels = []
            for lbl in ["paid","free","unknown"]:
                vals = t2.loc[t2["transfer_type"]==lbl, metric].dropna().values
                if len(vals)>0:
                    groups.append(vals)
                    labels.append(lbl)
            ax.boxplot(groups, labels=labels, showfliers=False)
            # un mic swarm-like: puncte cu jitter pe axa x
            for i, vals in enumerate(groups, start=1):
                x = np.random.normal(i, 0.04, size=len(vals))
                ax.scatter(x, vals, s=10, alpha=0.6)
            ax.set_title(f"{metric} — paid vs free")
            ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT_DIR, f"07_{metric}_by_type.png"), dpi=160)
            plt.close(fig)

print(f"Grafice salvate în: {os.path.abspath(OUT_DIR)}")
