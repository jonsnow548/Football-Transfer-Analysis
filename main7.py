# -*- coding: utf-8 -*-
# -----------------------------------------------------------
# Superliga 2024/25 — Team Transfer Quality Dashboard (ALL TEAMS)
# Grafice pe echipe + scoreboard CSV
# Dep: pandas, numpy, matplotlib (fara seaborn)
# Ruleaza: python team_transfer_quality_all.py
# -----------------------------------------------------------

import os, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =================== CONFIG ===================
TRANSFERS_ONLY = "players_stats_transfers_only_from_list.csv"  # doar transferatii (brut)
ALL_PLAYERS    = "players_stats_init.csv"                      # toata liga (baseline)
AGG_CACHE      = "transfers_agg_metrics.csv"                   # reutilizat daca exista
OUT_DIR        = "out_teams_all"

MIN_MINUTES = 360
CLASS_MODE  = "quantile"   # "quantile" (per pozitie) sau "fixed"
Q_HIT, Q_MISS = 0.65, 0.35 # pt. "quantile"
HIT_Z, MISS_Z = +0.50, -0.50  # pt. "fixed"

os.makedirs(OUT_DIR, exist_ok=True)

# ======= lista 'paid' (cum ai furnizat-o) =======
PAID_LIST = r"""(pastreaza aici lista ta exact cum era)"""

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
        if not t or t.lower()=="transfermarkt": continue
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
    agg = agg_num
    if name_cols:
        agg = agg.merge(g[name_cols].agg(first_nonnull), on=keys, how="left")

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

    tr = aggregate_player_team(df_tr)
    al = aggregate_player_team(df_all)

    tr = with_per90(tr); al = with_per90(al)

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

    W = {"z_ga90":0.35,"z_xgxa90":0.25,"z_kp90":0.10,"z_progP90":0.15,"z_progRun90":0.05,"z_duel_win_pct":0.07,"z_aerial_win_pct":0.03}
    used = {k:v for k,v in W.items() if k in tr.columns}
    s = sum(used.values()) or 1.0
    used = {k:v/s for k,v in used.items()}
    idx = pd.Series(0.0, index=tr.index)
    for k,w in used.items(): idx = idx.add(tr[k].fillna(0)*w, fill_value=0)
    tr["impact_index"] = idx
    tr["minutes"] = tr.get("total.minutesOnField", 0)

    tr.to_csv(AGG_CACHE, index=False)
    return tr

def pos_group(val) -> str:
    s = str(val)[:1].upper()
    return s if s in {"F","M","D","G"} else "U"

def classify_quantile(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["minutes"] = out.get("minutes", out.get("total.minutesOnField", 0)).fillna(0)
    out["pos_group"] = out.get("primary_position_code","U").apply(pos_group)
    out["outcome"] = "unclear"
    elig = out["minutes"] >= MIN_MINUTES

    def q_bounds(sub):
        vals = sub["impact_index"].replace([np.inf,-np.inf], np.nan).dropna().values
        if len(vals) < 5: return (np.nan, np.nan)
        return (np.nanpercentile(vals, Q_MISS*100), np.nanpercentile(vals, Q_HIT*100))

    bounds = {pg: q_bounds(s) for pg,s in out.loc[elig].groupby("pos_group")}
    overall = q_bounds(out.loc[elig])
    for pg,(ql, qh) in list(bounds.items()):
        if np.isnan(ql) or np.isnan(qh): bounds[pg] = overall

    for pg,(ql, qh) in bounds.items():
        m = elig & (out["pos_group"]==pg)
        out.loc[m & (out["impact_index"]<=ql), "outcome"] = "MISS"
        out.loc[m & (out["impact_index"]>=qh), "outcome"] = "HIT"
    return out

def classify_fixed(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["minutes"] = out.get("minutes", out.get("total.minutesOnField", 0)).fillna(0)
    out["outcome"] = "unclear"
    elig = out["minutes"] >= MIN_MINUTES
    out.loc[elig & (out["impact_index"]>=HIT_Z),  "outcome"] = "HIT"
    out.loc[elig & (out["impact_index"]<=MISS_Z), "outcome"] = "MISS"
    return out

def savefig(fig, name):
    fig.tight_layout()
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("saved:", p)

# =================== MAIN ===================
if __name__ == "__main__":
    # 1) Build/load agregat
    tr = build_or_load_agg()

    # 2) Mapare PAID / FREE
    fees = parse_paid_list(PAID_LIST)
    tr["name_norm"] = (tr.get("full_name","").fillna("")
                       .where(tr.get("full_name","").fillna("")!="", tr.get("shortName","").fillna(""))).map(norm_name)
    tr = tr.merge(fees, on="name_norm", how="left")
    tr["fee_eur"] = tr["fee_eur"].fillna(0)
    tr["transfer_type"] = np.where(tr["fee_eur"]>0, "paid",
                            np.where(tr["paid_unknown"].fillna(False),"paid_unknown","free"))

    # 3) Clasificare HIT/MISS
    classified = classify_quantile(tr) if CLASS_MODE.lower()=="quantile" else classify_fixed(tr)
    classified["eligible"] = (classified["minutes"]>=MIN_MINUTES)

    # 4) Agregare pe club
    def safe_mean(x):
        x = pd.Series(x).replace([np.inf,-np.inf], np.nan).dropna()
        return x.mean() if len(x) else np.nan

    club = (classified
            .groupby("teams.name", as_index=False)
            .agg(
                new_signings=("playerId","nunique"),
                eligible_signings=("eligible","sum"),
                impact_mean=("impact_index", safe_mean),
                impact_median=("impact_index", lambda s: pd.Series(s).replace([np.inf,-np.inf], np.nan).median()),
                minutes_total=("minutes","sum"),
                minutes_avg=("minutes","mean"),
                paid_signings=("transfer_type", lambda s: (s=="paid").sum()),
                free_signings=("transfer_type", lambda s: (s=="free").sum()),
                fee_total=("fee_eur", "sum")
            ))

    el = classified[classified["eligible"]].copy()
    hit = el.groupby("teams.name")["outcome"].apply(lambda s: (s=="HIT").mean()).rename("hit_rate")
    miss= el.groupby("teams.name")["outcome"].apply(lambda s: (s=="MISS").mean()).rename("miss_rate")
    club = club.merge(hit, on="teams.name", how="left").merge(miss, on="teams.name", how="left")
    club["hit_rate"] = club["hit_rate"].fillna(0.0)
    club["miss_rate"]= club["miss_rate"].fillna(0.0)
    club["unclear_rate"] = (club["eligible_signings"].replace(0,np.nan) -
                            (club["hit_rate"]*club["eligible_signings"] + club["miss_rate"]*club["eligible_signings"])) / club["eligible_signings"]
    club["unclear_rate"] = club["unclear_rate"].fillna(0.0)

    paid = classified[(classified["transfer_type"]=="paid") & classified["eligible"] & (classified["fee_eur"]>0)].copy()
    if not paid.empty:
        paid["roi_per_m"] = paid["impact_index"] / (paid["fee_eur"]/1_000_000)
        roi = paid.groupby("teams.name")["roi_per_m"].mean().rename("roi_per_m_mean")
        club = club.merge(roi, on="teams.name", how="left")

    # CSV scoreboard (TOATE echipele)
    club_out = club.sort_values(["impact_mean","hit_rate","new_signings"], ascending=[False, False, False])
    club_out.to_csv(os.path.join(OUT_DIR, "teams_transfer_scoreboard.csv"), index=False)

    # ----------------- GRAFICE (TOATE ECHIPELE) -----------------

    n_clubs = len(club_out)

    # 1) Lollipop — Impact mediu (TOATE)
    top = club_out.copy()
    y = np.arange(len(top))[::-1]
    fig = plt.figure(figsize=(10, max(6, 0.45*len(top)))); ax = fig.add_subplot(111)
    ax.hlines(y, 0, top["impact_mean"].values)
    ax.scatter(top["impact_mean"].values, y, s=40)
    ax.set_yticks(y); ax.set_yticklabels(top["teams.name"])
    ax.set_xlabel("Impact Index (medie noii veniți)")
    ax.set_title("Impact mediu pe club — TOATE echipele (lollipop)")
    for yi, (club_name, n) in enumerate(zip(top["teams.name"], top["new_signings"])):
        ax.text(0, yi, f"  n={int(n)}", va="center", fontsize=8)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    savefig(fig, "01_lollipop_impact_mean_ALL.png")

    # 2) Butterfly — HIT vs MISS (TOATE)
    bf = club.sort_values("hit_rate", ascending=True)
    y = np.arange(len(bf))
    fig = plt.figure(figsize=(11, max(6, 0.45*len(bf)))); ax = fig.add_subplot(111)
    ax.barh(y,  bf["hit_rate"].values, label="HIT")
    ax.barh(y, -bf["miss_rate"].values, label="MISS")
    ax.set_yticks(y); ax.set_yticklabels(bf["teams.name"])
    ax.set_xlabel("Proporție (HIT la dreapta / MISS la stânga)")
    ax.set_title("HIT vs MISS ")
    for yi, (h, m) in enumerate(zip(bf["hit_rate"].values, bf["miss_rate"].values)):
        ax.text(h, yi, f" {h:.0%}", va="center", fontsize=8)
        ax.text(-m, yi, f"{m:.0%} ", va="center", ha="right", fontsize=8)
    ax.axvline(0, linewidth=1); ax.legend(loc="lower right")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
    savefig(fig, "02_butterfly_hit_vs_miss_ALL.png")

    # 3) Dumbbell — FREE vs PAID (TOATE cu ambele disponibile)
    dd = classified.copy()
    dd["eligible"] = dd["minutes"]>=MIN_MINUTES
    dd = dd[dd["eligible"]]
    free_mean = dd[dd["transfer_type"]=="free"].groupby("teams.name")["impact_index"].mean().rename("free_mean")
    paid_mean = dd[dd["transfer_type"]=="paid"].groupby("teams.name")["impact_index"].mean().rename("paid_mean")
    dumb = club[["teams.name"]].merge(free_mean, on="teams.name", how="left").merge(paid_mean, on="teams.name", how="left")
    dumb = dumb.dropna(subset=["free_mean","paid_mean"]).sort_values("paid_mean", ascending=True)
    if not dumb.empty:
        y = np.arange(len(dumb))
        fig = plt.figure(figsize=(11, max(6, 0.45*len(dumb)))); ax = fig.add_subplot(111)
        for yi,(f,p) in enumerate(zip(dumb["free_mean"].values, dumb["paid_mean"].values)):
            ax.plot([f,p],[yi,yi], linewidth=2)
        ax.scatter(dumb["free_mean"].values, y, marker="o", label="FREE")
        ax.scatter(dumb["paid_mean"].values, y, marker="s", label="PAID")
        ax.set_yticks(y); ax.set_yticklabels(dumb["teams.name"])
        ax.set_xlabel("Impact Index (medie pe jucători eligibili)")
        ax.set_title("FREE vs PAID — Impact mediu per club (TOATE)")
        ax.legend()
        ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
        savefig(fig, "03_dumbbell_free_vs_paid_ALL.png")

    # 4) Heatmap — scoreboard normalizat (TOATE)
    hm = club.copy()
    cols = ["impact_mean","hit_rate","minutes_avg","roi_per_m_mean"]
    for c in cols:
        if c in hm.columns:
            v = hm[c].replace([np.inf,-np.inf], np.nan)
            mn, mx = np.nanmin(v), np.nanmax(v)
            if np.isfinite(mn) and np.isfinite(mx) and mx>mn:
                hm[c+"_norm"] = (v - mn) / (mx - mn)
            else:
                hm[c+"_norm"] = np.nan
    score_cols = [c+"_norm" for c in cols if c in hm.columns]
    hm["score_composite"] = hm[score_cols].mean(axis=1, skipna=True)
    hm = hm.sort_values("score_composite", ascending=False)
    matrix = hm[score_cols].to_numpy()
    fig = plt.figure(figsize=(10, max(6, 0.40*len(hm)))); ax = fig.add_subplot(111)
    im = ax.imshow(matrix, aspect="auto")
    ax.set_yticks(np.arange(len(hm))); ax.set_yticklabels(hm["teams.name"])
    ax.set_xticks(np.arange(len(score_cols))); ax.set_xticklabels([c.replace("_norm","") for c in score_cols], rotation=45, ha="right")
    ax.set_title("Scoreboard normalizat — TOATE echipele (heatmap)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i,j]
            if not np.isnan(val):
                ax.text(j,i,f"{val:.2f}",ha="center",va="center",fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig(fig, "04_heatmap_scoreboard_ALL.png")

    # 5) Scatter — ROI (paid) vs volum (TOATE cu ROI disponibil)
    if ("roi_per_m_mean" in club.columns) and club["roi_per_m_mean"].notna().any():
        sc = club.dropna(subset=["roi_per_m_mean"]).copy()
        fig = plt.figure(figsize=(10, 7));
        ax = fig.add_subplot(111)
        sizes = (sc["hit_rate"].fillna(0) * 300) + 30
        ax.scatter(sc["paid_signings"], sc["roi_per_m_mean"], s=sizes)
        for _, r in sc.iterrows():
            ax.annotate(str(r["teams.name"]), (r["paid_signings"], r["roi_per_m_mean"]),
                        xytext=(3, 3), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Număr transferuri plătite")
        ax.set_ylabel("ROI mediu (Impact / €1m)")
        ax.set_title("ROI (doar PAID) vs volum — TOATE cluburile (dimensiune = hit-rate)")
        ax.grid(True, linestyle=":", linewidth=0.6)
        savefig(fig, "05_scatter_roi_vs_paid_volume_ALL.png")
    else:
        print("skip 05_scatter_roi_vs_paid_volume_ALL: nu există date ROI (paid eligibili cu fee>0).")
