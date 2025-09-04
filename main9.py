# -*- coding: utf-8 -*-
# -----------------------------------------------------------
# Superliga 2024/25 — WOW Studies (pattern-uri între HIT vs MISS)
# Ruleaza: python wow_studies.py
# Dep: pandas, numpy, matplotlib (fara seaborn)
# -----------------------------------------------------------

import os, re, unicodedata, math, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# =================== CONFIG ===================
TRANSFERS_ONLY = "players_stats_transfers_only_from_list.csv"  # transferatii (raw, include birthDate)
ALL_PLAYERS    = "players_stats_init.csv"                      # toata liga (baseline)
OUT_DIR        = "out_wow"

MIN_MINUTES    = 360               # eligibilitate
Q_HIT, Q_MISS  = 0.65, 0.35        # cuantile pt clasificare HIT/MISS
AGE_REF_DATE   = pd.Timestamp("2025-06-01")  # referinta pt varsta (ajusteaza daca vrei)

plt.rcParams.update({"figure.dpi": 180, "font.size": 11})
os.makedirs(OUT_DIR, exist_ok=True)

# ======= lista 'paid' (din discuție) =======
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
def keep_existing(df, cols):
    return [c for c in cols if c in df.columns]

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
    agg = agg_num
    if name_cols:
        agg = agg.merge(g[name_cols].agg(first_nonnull), on=keys, how="left")
    if birth_cols:
        agg = agg.merge(g[birth_cols].agg(first_nonnull), on=keys, how="left")

    # pozitie primara (max minute sau max percent)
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

def build_impact_index(df_transfers: pd.DataFrame, df_all: pd.DataFrame) -> pd.DataFrame:
    tr = aggregate_player_team(df_transfers)
    al = aggregate_player_team(df_all)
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

    # Impact Index (ponderi normalize)
    W = {"z_ga90":0.35,"z_xgxa90":0.25,"z_kp90":0.10,"z_progP90":0.15,"z_progRun90":0.05,"z_duel_win_pct":0.07,"z_aerial_win_pct":0.03}
    used = {k:v for k,v in W.items() if k in tr.columns}
    s = sum(used.values()) or 1.0
    used = {k:v/s for k,v in used.items()}
    idx = pd.Series(0.0, index=tr.index)
    for k,w in used.items():
        idx = idx.add(tr[k].fillna(0)*w, fill_value=0)
    tr["impact_index"] = idx
    tr["minutes"] = tr.get("total.minutesOnField", 0).fillna(0)
    return tr

def classify_hit_miss(df: pd.DataFrame, min_minutes=360, q_hit=0.65, q_miss=0.35) -> pd.DataFrame:
    out = df.copy()
    out["minutes"] = out["minutes"].fillna(0)
    out["pos_group"] = out.get("primary_position_code","U").astype(str).str[:1].str.upper()
    out["pos_group"] = out["pos_group"].where(out["pos_group"].isin(list("FMDG")), "U")
    out["outcome"] = "unclear"
    elig = out["minutes"] >= min_minutes

    def q_bounds(sub):
        vals = sub["impact_index"].replace([np.inf,-np.inf], np.nan).dropna().values
        if len(vals) < 5: return (np.nan, np.nan)
        return (np.nanpercentile(vals, q_miss*100), np.nanpercentile(vals, q_hit*100))

    bounds = {pg: q_bounds(s) for pg,s in out.loc[elig].groupby("pos_group")}
    overall = q_bounds(out.loc[elig])
    for pg,(ql,qh) in list(bounds.items()):
        if np.isnan(ql) or np.isnan(qh): bounds[pg] = overall
    for pg,(ql,qh) in bounds.items():
        m = elig & (out["pos_group"]==pg)
        out.loc[m & (out["impact_index"]<=ql), "outcome"] = "MISS"
        out.loc[m & (out["impact_index"]>=qh), "outcome"] = "HIT"
    out["eligible"] = elig
    return out

def add_age(df: pd.DataFrame, birth_col="birthDate", ref_date=AGE_REF_DATE) -> pd.DataFrame:
    d = df.copy()
    if birth_col not in d.columns:
        # incearca sa o aduca din raw transfers
        raw_header = pd.read_csv(TRANSFERS_ONLY, nrows=0)
        if birth_col in raw_header.columns:
            keys = [c for c in ["playerId","teams.name","seasonId"] if c in d.columns and c in raw_header.columns]
            raw = pd.read_csv(TRANSFERS_ONLY, usecols=keys+[birth_col], low_memory=False)
            def first_nonnull(s):
                for v in s:
                    if pd.notna(v) and str(v).strip()!="": return v
                return np.nan
            g = raw.groupby(keys, as_index=False).agg({birth_col:first_nonnull})
            d = d.merge(g, on=keys, how="left")
        else:
            d[birth_col] = np.nan
    bd = pd.to_datetime(d[birth_col], errors="coerce")
    age_years = (pd.to_datetime(ref_date) - bd).dt.days/365.25
    d["age"] = age_years
    return d

def cohen_d(a, b):
    a = pd.Series(a).replace([np.inf,-np.inf], np.nan).dropna()
    b = pd.Series(b).replace([np.inf,-np.inf], np.nan).dropna()
    if len(a)<2 or len(b)<2:
        return np.nan
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    s = np.sqrt(((na-1)*va + (nb-1)*vb) / (na+nb-2)) if (na+nb-2)>0 else np.nan
    if s==0 or np.isnan(s): return np.nan
    return (a.mean() - b.mean())/s

def savefig(fig, name):
    fig.tight_layout()
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("saved:", p)

# =================== MAIN ===================
if __name__ == "__main__":
    # 1) Impact Index + clasificare + vârste
    df_tr  = pd.read_csv(TRANSFERS_ONLY, low_memory=False)
    df_all = pd.read_csv(ALL_PLAYERS,    low_memory=False)
    tr = build_impact_index(df_tr, df_all)
    tr = classify_hit_miss(tr, min_minutes=MIN_MINUTES, q_hit=Q_HIT, q_miss=Q_MISS)
    tr = add_age(tr, birth_col="birthDate", ref_date=AGE_REF_DATE)

    # 2) fee / transfer_type
    fees = parse_paid_list(PAID_LIST)
    tr["name_norm"] = (tr.get("full_name","").fillna("")
                       .where(tr.get("full_name","").fillna("")!="", tr.get("shortName","").fillna(""))
                       ).map(norm_name)
    tr = tr.merge(fees, on="name_norm", how="left")
    tr["fee_eur"] = tr["fee_eur"].fillna(0)
    tr["transfer_type"] = np.where(tr["fee_eur"]>0, "paid",
                            np.where(tr["paid_unknown"].fillna(False), "paid_unknown", "free"))

    # 3) DEDUP: un rând / jucator–echipa–sezon (prioritizeaza mai multe minute)
    dedup_keys = [k for k in ["playerId","teams.name","seasonId"] if k in tr.columns]
    if not dedup_keys:
        dedup_keys = ["name_norm","teams.name"]
    tr = (tr.sort_values("minutes", ascending=False)
            .drop_duplicates(subset=dedup_keys, keep="first"))

    # ===================== STUDIU 1 — Cost vs Impact (ROI & riscuri) =====================
    s1 = tr[tr["eligible"]].copy()
    s1["fee_m"] = s1["fee_eur"]/1_000_000.0
    s1["roi_per_m"] = np.where(s1["fee_eur"]>0,
                               s1["impact_index"].astype(float)/(s1["fee_eur"]/1_000_000.0),
                               np.nan)
    fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
    paid = s1.loc[s1["transfer_type"]=="paid"].copy()
    paid = (paid.sort_values("minutes", ascending=False)
                .drop_duplicates(subset=dedup_keys, keep="first"))
    ax.scatter(paid["fee_m"], paid["impact_index"])
    if paid["fee_m"].notna().any():
        ax.axvline(paid["fee_m"].median(), linestyle="--", linewidth=1)
    ax.axhline(paid["impact_index"].median(), linestyle="--", linewidth=1)
    paid["roi_rank"] = paid["roi_per_m"].rank(pct=True)
    hi = paid.sort_values("roi_per_m", ascending=False).head(10)
    hc = paid.sort_values(["fee_m","impact_index"], ascending=[False, True]).head(8)
    to_annot = pd.concat([hi, hc], ignore_index=True)
    to_annot = (to_annot.sort_values("minutes", ascending=False)
                        .drop_duplicates(subset=dedup_keys, keep="first"))
    for _, r in to_annot.iterrows():
        ax.annotate(str(r.get("full_name","")),
                    (r["fee_m"], r["impact_index"]),
                    xytext=(3,3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Taxă de transfer (mil. €)")
    ax.set_ylabel("Impact Index (eligibili)")
    ax.set_title("Frontiera Cost vs Impact (doar PAID) — ROI & riscuri")
    ax.grid(True, linestyle=":", linewidth=0.6)
    savefig(fig, "S1_cost_vs_impact.png")

    # ===================== STUDIU 2 — Radare HIT vs MISS pe roluri =====================
    al = aggregate_player_team(df_all); al = with_per90(al)
    radar_metrics = [c for c in ["ga90","xgxa90","kp90","progP90","progRun90","duel_win_pct","aerial_win_pct"] if c in al.columns]
    rad_norm = {}
    for m in radar_metrics:
        v = al[m].replace([np.inf,-np.inf], np.nan)
        rad_norm[m] = (np.nanmin(v), np.nanmax(v))
    def norm01(series, m):
        mn, mx = rad_norm[m]
        return (series - mn)/(mx-mn) if (mx is not None and mn is not None and mx>mn) else series*0+np.nan

    for pg in ["F","M","D","G"]:
        sub = tr[(tr["eligible"]) & (tr["pos_group"]==pg)].copy()
        if len(sub)<4:
            continue
        hit = sub[sub["outcome"]=="HIT"]
        miss= sub[sub["outcome"]=="MISS"]
        if hit.empty or miss.empty:
            continue
        radar_hit  = []
        radar_miss = []
        labels     = []
        for m in radar_metrics:
            labels.append(m)
            radar_hit.append(norm01(hit[m], m).mean())
            radar_miss.append(norm01(miss[m], m).mean())
        theta = np.linspace(0, 2*np.pi, len(labels), endpoint=False)
        radar_hit.append(radar_hit[0]); radar_miss.append(radar_miss[0])
        theta_c = np.append(theta, theta[0])
        fig = plt.figure(figsize=(7,7)); ax = fig.add_subplot(111, projection="polar")
        ax.plot(theta_c, radar_hit);  ax.fill(theta_c, radar_hit, alpha=0.2)
        ax.plot(theta_c, radar_miss); ax.fill(theta_c, radar_miss, alpha=0.2)
        ax.set_xticks(theta); ax.set_xticklabels(labels)
        ax.set_title(f"Profiluri normalizate — {pg}: HIT vs MISS")
        savefig(fig, f"S2_radar_{pg}_hit_vs_miss.png")

    # ===================== STUDIU 3 — „Mismatch de stil” =====================
    style_cols = [c for c in ["progP90","progRun90","kp90"] if c in al.columns]
    if len(style_cols)>=2:
        team_style = (al.groupby("teams.name")[style_cols].median()
                        .rename(columns={c: f"team_{c}" for c in style_cols}))
        s3 = tr.merge(team_style, on="teams.name", how="left")
        for c in style_cols:
            s3[f"diff_{c}"] = s3[c] - s3[f"team_{c}"]
        diffs = [f"diff_{c}" for c in style_cols]
        s3["style_mismatch"] = np.sqrt(np.sum(np.square(s3[diffs].fillna(0)), axis=1))
        el = s3[s3["eligible"]].copy()
        if not el.empty:
            fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
            ax.scatter(el["style_mismatch"], el["impact_index"])
            el["score_bad"] = el["style_mismatch"].rank(pct=True) + (-el["impact_index"]).rank(pct=True)
            for _, r in el.sort_values("score_bad", ascending=False).head(10).iterrows():
                ax.annotate(str(r.get("full_name","")), (r["style_mismatch"], r["impact_index"]),
                            xytext=(3,3), textcoords="offset points", fontsize=8)
            ax.set_xlabel("Mismatch de stil (jucător vs mediană echipei)")
            ax.set_ylabel("Impact Index (eligibili)")
            ax.set_title("Potrivire profil jucător–stil echipă")
            ax.grid(True, linestyle=":", linewidth=0.6)
            savefig(fig, "S3_style_mismatch_vs_impact.png")

    # ===================== STUDIU 4 — Vârsta vs Impact (curbă) =====================
    s4 = tr[tr["eligible"] & tr["age"].notna()].copy()
    if not s4.empty:
        fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
        ax.scatter(s4["age"], s4["impact_index"])
        try:
            x = s4["age"].values.astype(float)
            y = s4["impact_index"].values.astype(float)
            coeffs = np.polyfit(x, y, 2)
            xs = np.linspace(np.nanmin(x), np.nanmax(x), 200)
            ys = coeffs[0]*xs**2 + coeffs[1]*xs + coeffs[2]
            ax.plot(xs, ys)
        except Exception:
            pass
        ax.set_xlabel("Vârsta (ani)")
        ax.set_ylabel("Impact Index (eligibili)")
        ax.set_title("Curba vârstă–impact (polinom grad 2)")
        ax.grid(True, linestyle=":", linewidth=0.6)
        savefig(fig, "S4_age_vs_impact_curve.png")

    # ===================== STUDIU 5 — Heatmap (poziție × tip) =====================
    s5 = tr[tr["eligible"]].copy()
    if not s5.empty:
        s5["type_simple"] = s5["transfer_type"].replace({"paid_unknown":"paid"})
        s5["pos_group"] = s5["pos_group"].replace({"U":"M"})
        pivot = s5.pivot_table(index="pos_group", columns="type_simple",
                               values="outcome", aggfunc=lambda s: np.mean(s=="HIT")).fillna(0.0)
        pos = list(pivot.index); typ = list(pivot.columns); mat = pivot.values
        fig = plt.figure(figsize=(7,6)); ax = fig.add_subplot(111)
        im = ax.imshow(mat, aspect="auto")
        ax.set_yticks(np.arange(len(pos))); ax.set_yticklabels(pos)
        ax.set_xticks(np.arange(len(typ))); ax.set_xticklabels(typ)
        ax.set_title("HIT-rate pe (poziție × tip transfer)")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i,j]:.0%}", ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        savefig(fig, "S5_heatmap_pos_x_type_hit.png")

    # ===================== STUDIU 6 — Quadrants creator vs finisher =====================
    s6 = tr[tr["eligible"]].copy()
    if "xgxa90" in s6.columns and "progP90" in s6.columns and not s6.empty:
        x_med = s6["xgxa90"].median(); y_med = s6["progP90"].median()
        fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
        markers = {"HIT":"o","MISS":"x","unclear":"^"}
        for outc, mk in markers.items():
            sub = s6[s6["outcome"]==outc]
            if len(sub)>0:
                ax.scatter(sub["xgxa90"], sub["progP90"], marker=mk, label=outc)
        ax.axvline(x_med, linestyle="--", linewidth=1)
        ax.axhline(y_med, linestyle="--", linewidth=1)
        q1 = s6.loc[(s6["xgxa90"]>=x_med) & (s6["progP90"]>=y_med)].copy()
        q1["score"] = q1["xgxa90"].rank(pct=True)+q1["progP90"].rank(pct=True)
        for _, r in q1.sort_values("score", ascending=False).head(12).iterrows():
            ax.annotate(str(r.get("full_name","")), (r["xgxa90"], r["progP90"]),
                        xytext=(3,3), textcoords="offset points", fontsize=8)
        ax.set_xlabel("xG+xA / 90"); ax.set_ylabel("Pase progresive / 90")
        ax.set_title("Quadrants — creatori vs finisheri (cu outcome)")
        ax.legend(title="Outcome")
        ax.grid(True, linestyle=":", linewidth=0.6)
        savefig(fig, "S6_quadrants_xgxa_vs_progP.png")

    # ===================== STUDIU 7 — Minutes share vs HIT-rate (club) =====================
    all_agg = aggregate_player_team(df_all)
    team_minutes_total = (all_agg.groupby("teams.name", as_index=False)["total.minutesOnField"]
                          .sum().rename(columns={"total.minutesOnField":"team_minutes_total"}))
    g_new = tr.groupby("teams.name", as_index=False).agg(minutes_new_total=("minutes","sum"))
    el = tr[tr["eligible"]]
    hit = el.groupby("teams.name")["outcome"].apply(lambda s: (s=="HIT").mean()).rename("hit_rate").reset_index()
    s7 = g_new.merge(team_minutes_total, on="teams.name", how="left").merge(hit, on="teams.name", how="left")
    s7["minutes_share"] = np.where(s7["team_minutes_total"]>0, s7["minutes_new_total"]/s7["team_minutes_total"], np.nan)
    fig = plt.figure(figsize=(10,7)); ax = fig.add_subplot(111)
    sizes = (s7["hit_rate"].fillna(0)*300) + 30
    ax.scatter(s7["minutes_share"], s7["hit_rate"], s=sizes)
    s7["score"] = s7["minutes_share"].rank(pct=True) + s7["hit_rate"].rank(pct=True)
    for _, r in s7.sort_values("score", ascending=False).head(12).iterrows():
        ax.annotate(str(r["teams.name"]), (r["minutes_share"], r["hit_rate"]), xytext=(3,3),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Pondere minute noii veniți din totalul echipei")
    ax.set_ylabel("HIT-rate (eligibili)")
    ax.set_title("Cât au jucat noii veniți vs cât de bine au performat (per club)")
    ax.grid(True, linestyle=":", linewidth=0.6)
    savefig(fig, "S7_minutes_share_vs_hit_rate.png")

    # ===================== STUDIU 8 — Effect size (HIT vs MISS) =====================
    metrics = [m for m in ["ga90","xgxa90","kp90","progP90","progRun90","duel_win_pct","aerial_win_pct","minutes","age"] if m in tr.columns]
    eff_rows = []
    hit_vals  = tr[(tr["eligible"]) & (tr["outcome"]=="HIT")]
    miss_vals = tr[(tr["eligible"]) & (tr["outcome"]=="MISS")]
    for m in metrics:
        d = cohen_d(hit_vals[m], miss_vals[m])
        eff_rows.append({"metric": m, "cohen_d_HIT_minus_MISS": d})
    eff = pd.DataFrame(eff_rows).sort_values("cohen_d_HIT_minus_MISS", ascending=False)
    eff_csv = os.path.join(OUT_DIR, "S8_effect_sizes_hit_vs_miss.csv")
    eff.to_csv(eff_csv, index=False)
    print("CSV effect sizes:", os.path.abspath(eff_csv))

    # ===================== STUDIU 9 — Watchlist: high cost, low impact =====================
    s9 = tr[(tr["eligible"]) & (tr["transfer_type"]=="paid")].copy()
    if not s9.empty:
        s9["fee_m"] = s9["fee_eur"]/1_000_000.0
        s9["watch_score"] = s9["fee_m"].rank(pct=True) + (-s9["impact_index"]).rank(pct=True)
        watch = s9.sort_values("watch_score", ascending=False).head(12)
        fig = plt.figure(figsize=(9,6)); ax = fig.add_subplot(111)
        y = np.arange(len(watch))[::-1]
        labels = watch["full_name"].astype(str) + " (" + watch["teams.name"].astype(str) + ")"
        ax.barh(y, watch["watch_score"].values)
        ax.set_yticks(y); ax.set_yticklabels(labels)
        ax.set_xlabel("Scor risc (fee ↑, impact ↓)")
        ax.set_title("Watchlist — High cost, low impact (eligibili, PAID)")
        for yi, v in zip(y, watch["watch_score"].values):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
        ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
        savefig(fig, "S9_watchlist_highcost_lowimpact.png")
        # CSV
        watch_csv = os.path.join(OUT_DIR, "S9_watchlist_highcost_lowimpact.csv")
        watch[["full_name","teams.name","fee_eur","impact_index","watch_score"]].to_csv(watch_csv, index=False)

    # ===================== STUDIU 10 — Hidden gems: FREE/cheap cu impact mare =====================
    s10 = tr[(tr["eligible"]) & ((tr["transfer_type"]=="free") | (tr["fee_eur"]<=150_000))].copy()
    if not s10.empty:
        s10["gem_score"] = s10["impact_index"].rank(pct=True) + (-s10["fee_eur"]).rank(pct=True)
        gems = s10.sort_values("gem_score", ascending=False).head(12)
        fig = plt.figure(figsize=(9,6)); ax = fig.add_subplot(111)
        y = np.arange(len(gems))[::-1]
        labels = gems["full_name"].astype(str) + " (" + gems["teams.name"].astype(str) + ")"
        ax.barh(y, gems["gem_score"].values)
        ax.set_yticks(y); ax.set_yticklabels(labels)
        ax.set_xlabel("Scor valoare (impact ↑, cost ↓)")
        ax.set_title("Hidden gems — FREE/cheap cu impact mare")
        for yi, v in zip(y, gems["gem_score"].values):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8)
        ax.grid(True, axis="x", linestyle=":", linewidth=0.6)
        savefig(fig, "S10_hidden_gems_free_or_cheap.png")
        # CSV
        gems_csv = os.path.join(OUT_DIR, "S10_hidden_gems_free_or_cheap.csv")
        gems[["full_name","teams.name","fee_eur","impact_index","gem_score"]].to_csv(gems_csv, index=False)

    # ===================== PDF cu toate figurile din pachet =====================
    pdf_path = os.path.join(OUT_DIR, "WOW_pack_all_figs.pdf")
    pngs = sorted(glob.glob(os.path.join(OUT_DIR, "S*.png")))
    if pngs:
        with PdfPages(pdf_path) as pdf:
            for p in pngs:
                img = plt.imread(p)
                fig = plt.figure(figsize=(11, 8.5))
                ax = fig.add_subplot(111)
                ax.imshow(img); ax.axis('off')
                ax.set_title(os.path.basename(p))
                pdf.savefig(fig, dpi=200)
                plt.close(fig)
        print("PDF creat:", pdf_path)

    print("\nWOW pack gata. Imagini & CSV-uri in:", os.path.abspath(OUT_DIR))
