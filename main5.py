# -*- coding: utf-8 -*-
# -----------------------------------------------------------
# Age-focused patterns (HIT/MISS) — FRF 2024/25
# Dep: pandas, numpy, matplotlib (fara seaborn)
# Ruleaza: python age_patterns.py
# -----------------------------------------------------------

import os, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =================== CONFIG ===================
TRANSFERS_ONLY = "players_stats_transfers_only_from_list.csv"  # setul cu jucatorii transferati (brut)
ALL_PLAYERS    = "players_stats_init.csv"                      # toata liga (baseline)
AGG_CACHE      = "transfers_agg_metrics.csv"                   # daca exista, e refolosit
OUT_DIR        = "out_age"

MIN_MINUTES = 360                # prag pt. clasificare HIT/MISS
HIT_Z, MISS_Z = +0.50, -0.50     # praguri impact
REF_DATE = pd.Timestamp("2024-09-01")  # referinta pt. varsta (inceput sezon)

os.makedirs(OUT_DIR, exist_ok=True)

# ======= lista „paid” (fee mapping, cum ai dat-o) =======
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
    # dedupe: pastreaza cea mai mare taxa pe nume
    df = df.sort_values("fee_eur", ascending=False).groupby("name_norm", as_index=False).first()
    return df

def keep_existing(df, cols):
    return [c for c in cols if c in df.columns]

def aggregate_player_team(df: pd.DataFrame) -> pd.DataFrame:
    """Agregare pe jucator x club x sezon + nume, pozitie, birthDate (pt. varsta)."""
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
    """Construiește sau încarcă agregatul transferaților cu Impact Index."""
    # cache?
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

    # z-scores vs liga (pe ALL_PLAYERS)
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
    tr["minutes"] = tr.get("total.minutesOnField", 0)

    tr.to_csv(AGG_CACHE, index=False)
    return tr

def attach_age(tr: pd.DataFrame, raw_transfers_csv: str, ref_date: pd.Timestamp = REF_DATE) -> pd.DataFrame:
    """
    Adaugă coloanele 'age_years' și 'age_band' în dataframe-ul agregat 'tr'.
    Dacă 'birthDate' nu e prezent în 'tr', îl ia din fișierul brut cu transferați și îl îmbină.
    """
    def add_bands(df):
        bins   = [0, 21, 24, 27, 30, 33, 200]
        labels = ["U21", "21-23", "24-26", "27-29", "30-32", "33+"]
        df["age_band"] = pd.cut(df["age_years"], bins=bins, labels=labels, right=False)
        return df

    # 1) Daca avem deja birthDate in agregat
    if "birthDate" in tr.columns:
        bd = pd.to_datetime(tr["birthDate"], errors="coerce")
        tr["age_years"] = ((ref_date - bd).dt.days / 365.25).round(2)
        return add_bands(tr)

    # 2) Altfel, citim doar coloanele necesare din fisierul brut
    header = pd.read_csv(raw_transfers_csv, nrows=0)
    needed = [c for c in ["playerId", "teams.name", "seasonId", "birthDate"] if c in header.columns]
    if "birthDate" not in needed:
        raise ValueError("În fișierul brut nu există coloana 'birthDate'.")

    raw = pd.read_csv(raw_transfers_csv, usecols=needed, low_memory=False)
    raw["birthDate"] = pd.to_datetime(raw["birthDate"], errors="coerce")
    raw["age_years"] = ((ref_date - raw["birthDate"]).dt.days / 365.25).round(2)

    keys = [c for c in ["playerId", "teams.name", "seasonId"] if c in tr.columns and c in raw.columns]
    if not keys:
        keys = [c for c in ["playerId"] if c in tr.columns and c in raw.columns]

    raw_age = raw.groupby(keys, as_index=False)["age_years"].first()
    tr = tr.merge(raw_age, on=keys, how="left")

    return add_bands(tr)

def savefig(fig, name):
    fig.tight_layout()
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print("saved:", p)

# =================== MAIN ===================
if __name__ == "__main__":
    # 1) Build/load agregat + ataseaza varsta din birthDate
    tr = build_or_load_agg()
    tr = attach_age(tr, TRANSFERS_ONLY, REF_DATE)

    # 2) Mapare paid/free
    tr["name_norm"] = (tr.get("full_name","").fillna("")
                       .where(tr.get("full_name","").fillna("")!="", tr.get("shortName","").fillna(""))).map(norm_name)
    fees = parse_paid_list(PAID_LIST)
    df = tr.merge(fees, on="name_norm", how="left")
    df["fee_eur"] = df["fee_eur"].fillna(0)
    df["transfer_type"] = np.where(df["fee_eur"]>0, "paid",
                            np.where(df["paid_unknown"].fillna(False),"paid_unknown","free"))

    # 3) Clasificare HIT/MISS
    df["outcome"] = "unclear"
    ok = df.get("minutes", df.get("total.minutesOnField", 0)).fillna(0) >= MIN_MINUTES
    df["minutes"] = df.get("minutes", df.get("total.minutesOnField", 0)).fillna(0)
    df.loc[ ok & (df["impact_index"]>=HIT_Z),  "outcome"] = "HIT"
    df.loc[ ok & (df["impact_index"]<=MISS_Z), "outcome"] = "MISS"

    # 4) Grafice pe varsta
    order_bands = ["U21","21-23","24-26","27-29","30-32","33+"]

    def hit_table(sub):
        t = sub[sub["minutes"]>=MIN_MINUTES].groupby("age_band")["outcome"].value_counts().unstack(fill_value=0)
        for col in ["HIT","MISS","unclear"]:
            if col not in t.columns: t[col]=0
        t["total"] = t.sum(axis=1)
        t["hit_rate"] = t["HIT"] / t["total"].replace(0, np.nan)
        return t.reindex(order_bands)

    for subset, name, fname in [
        (df, "HIT rate pe grupe de vârstă — ALL transfers", "01_hit_rate_by_age_all.png"),
        (df[df["transfer_type"]=="paid"], "HIT rate pe grupe — PAID", "01b_hit_rate_by_age_paid.png"),
        (df[df["transfer_type"]=="free"], "HIT rate pe grupe — FREE", "01c_hit_rate_by_age_free.png"),
    ]:
        tab = hit_table(subset)
        if tab is None or (tab["total"].fillna(0).sum()==0):
            continue
        x = np.arange(len(order_bands))
        ph = tab["hit_rate"].values
        fig = plt.figure(figsize=(8,5)); ax = fig.add_subplot(111)
        ax.bar(x, ph)
        ax.set_xticks(x); ax.set_xticklabels(order_bands)
        ax.set_ylim(0,1); ax.set_ylabel("Hit rate"); ax.set_title(name)
        for i,(p,n) in enumerate(zip(ph, tab["total"].values)):
            if not np.isnan(p):
                ax.text(i, min(0.98, p+0.02), f"{p:.0%}\n(n={int(n)})", ha="center", va="bottom", fontsize=9)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
        savefig(fig, fname)

    # Scatter Impact vs varsta + trend
    sc = df.dropna(subset=["age_years","impact_index"])
    if len(sc)>3:
        fig = plt.figure(figsize=(9,6)); ax = fig.add_subplot(111)
        ax.scatter(sc["age_years"], sc["impact_index"])
        aa, yy = sc["age_years"].values, sc["impact_index"].values
        z = np.polyfit(aa, yy, deg=2)
        xgrid = np.linspace(np.nanmin(aa), np.nanmax(aa), 200)
        yhat = np.polyval(z, xgrid)
        ax.plot(xgrid, yhat, linewidth=2)
        ax.axhline(HIT_Z, linestyle="--", linewidth=1); ax.axhline(MISS_Z, linestyle="--", linewidth=1)
        ax.set_xlabel("Vârsta (ani)"); ax.set_ylabel("Impact Index")
        ax.set_title("Impact vs vârstă")
        ax.grid(True, linestyle=":", linewidth=0.6)
        savefig(fig, "02_scatter_impact_vs_age.png")

    # HIT rate pe vârstă × poziție
    if "primary_position_code" in df.columns:
        df["pos_group"] = df["primary_position_code"].fillna("U").apply(lambda s: str(s)[:1]).replace(
            {"F":"F","M":"M","D":"D","G":"G"}).where(lambda s: s.isin(["F","M","D","G"]), "U")
        pivot = (df[df["minutes"]>=MIN_MINUTES]
                 .groupby(["pos_group","age_band"])["outcome"].apply(lambda s: (s=="HIT").mean())
                 .unstack().reindex(index=["F","M","D","G","U"], columns=order_bands))
        if pivot.notna().any().any():
            fig = plt.figure(figsize=(10,6)); ax = fig.add_subplot(111)
            im = ax.imshow(pivot.values, aspect="auto")
            ax.set_yticks(np.arange(len(pivot.index))); ax.set_yticklabels(pivot.index)
            ax.set_xticks(np.arange(len(order_bands))); ax.set_xticklabels(order_bands)
            ax.set_title("HIT rate pe vârstă × poziție")
            for i in range(pivot.shape[0]):
                for j in range(pivot.shape[1]):
                    val = pivot.values[i,j]
                    if not np.isnan(val):
                        ax.text(j,i,f"{val:.0%}",ha="center",va="center",fontsize=9)
            savefig(fig, "03_heat_hit_by_age_pos.png")

    # Minute medii pe cohorte
    mins_tab = df.groupby("age_band")["minutes"].mean().reindex(order_bands)
    if mins_tab.notna().any():
        fig = plt.figure(figsize=(8,5)); ax = fig.add_subplot(111)
        x = np.arange(len(order_bands))
        ax.bar(x, mins_tab.values)
        ax.set_xticks(x); ax.set_xticklabels(order_bands)
        ax.set_ylabel("Minute medii"); ax.set_title("Minute jucate — medie pe grupe de vârstă")
        for i,v in enumerate(mins_tab.values):
            if not np.isnan(v):
                ax.text(i, v, f"{int(v)}'", ha="center", va="bottom", fontsize=9)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6)
        savefig(fig, "04_minutes_by_age_band.png")

    # ROI (paid): impact per €1m vs varsta
    paid = df[(df["fee_eur"]>0) & (df["minutes"]>=MIN_MINUTES)].dropna(subset=["age_years"])
    if len(paid)>1:
        paid = paid.copy()
        paid["roi_per_m"] = paid["impact_index"] / (paid["fee_eur"]/1_000_000).replace(0, np.nan)
        fig = plt.figure(figsize=(9,6)); ax = fig.add_subplot(111)
        ax.scatter(paid["age_years"], paid["roi_per_m"])
        z = np.polyfit(paid["age_years"], paid["roi_per_m"], deg=1)
        xg = np.linspace(paid["age_years"].min(), paid["age_years"].max(), 200)
        ax.plot(xg, np.polyval(z, xg), linewidth=2)
        ax.set_xlabel("Vârsta (ani)"); ax.set_ylabel("Impact / €1m")
        ax.set_title("ROI (doar paid): impact per €1m vs vârstă")
        ax.grid(True, linestyle=":", linewidth=0.6)
        savefig(fig, "05_roi_per_m_vs_age_paid.png")

    # CSV sinteza pe cohorte (ALL / PAID / FREE)
    def cohort_summary(dff, label):
        d = dff[dff["minutes"]>=MIN_MINUTES].copy()
        grp = d.groupby("age_band").agg(
            n=("playerId","nunique"),
            hit_rate=("outcome", lambda s: (s=="HIT").mean()),
            impact_mean=("impact_index","mean"),
            minutes_mean=("minutes","mean")
        ).reindex(order_bands)
        grp["subset"] = label
        return grp.reset_index()

    summ = []
    summ.append(cohort_summary(df, "all"))
    summ.append(cohort_summary(df[df["transfer_type"]=="paid"], "paid"))
    summ.append(cohort_summary(df[df["transfer_type"]=="free"], "free"))
    summary_df = pd.concat(summ, ignore_index=True)
    summary_df.to_csv(os.path.join(OUT_DIR, "age_cohorts_summary.csv"), index=False)

    print("Gata. Grafice si CSV in:", os.path.abspath(OUT_DIR))
