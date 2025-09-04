# -*- coding: utf-8 -*-
# Simulare transferuri (Superliga): scrii in consola "Nume Jucator | Echipa Tinta"
# Model logistic: probabilitatea de HIT in noul context
#
# Dep: pandas, numpy, scikit-learn (pip install scikit-learn)

import os, re, unicodedata, difflib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ===================== CONFIG =====================
ALL_PLAYERS_CSV = "players_stats_init.csv"                  # setul mare FRF (selectie jucatori + stil echipa)
TRANSFERS_CSV   = "players_stats_transfers_only_from_list.csv"  # pt. etichetare HIT/MISS la antrenare

MIN_MINUTES = 360
HIT_Z, MISS_Z = +0.50, -0.50   # praguri de performanta pentru etichete
RANDOM_STATE = 42

STYLE_BASE = ["ga90","xgxa90","kp90","progP90","progRun90","duel_win_pct","aerial_win_pct"]
# ===================================================

def strip_diacritics(s):
    if s is None: return ""
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))

def norm_txt(s):
    s = strip_diacritics(s).lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+"," ", s).strip()
    return s

def keep_existing(df, cols):
    return [c for c in cols if c in df.columns]

def aggregate_player_team(df):
    # grupare jucator–echipa–sezon si sumare metrici; alegem prima aparitie pt. campuri non-numerice
    keys = [c for c in ["playerId","teams.name","seasonId"] if c in df.columns]
    g = df.groupby(keys, as_index=False)

    metric_cols = keep_existing(df, [
        "total.matches","total.minutesOnField","total.goals","total.assists",
        "total.xgShot","total.expectedGoals","total.xgAssist","total.expectedAssists",
        "total.keyPasses","total.progressivePasses","total.progressiveRun",
        "total.duels","total.duelsWon","total.aerialDuels","total.aerialDuelsWon"
    ])
    agg_num = g[metric_cols].sum() if metric_cols else g.size().to_frame("rows").reset_index()

    def first_nonnull(s):
        for v in s:
            if pd.notna(v) and str(v).strip()!="":
                return v
        return np.nan

    name_cols = keep_existing(df, ["firstName","lastName","shortName",
                                   "positions.position.code","positions.position.name","birthDate"])
    agg = agg_num
    if name_cols:
        agg_names = g[name_cols].agg(first_nonnull)
        agg = agg.merge(agg_names, on=keys, how="left")

    agg["full_name"] = (
        agg.get("firstName","").fillna("").astype(str).str.strip()+" "+
        agg.get("lastName","").fillna("").astype(str).str.strip()
    ).str.strip()

    return agg

def add_per90(df):
    out = df.copy()
    mins = out.get("total.minutesOnField", pd.Series(0, index=out.index)).replace(0, np.nan)

    if "total.goals" in out.columns: out["g90"] = out["total.goals"]*90/mins
    if "total.assists" in out.columns: out["a90"] = out["total.assists"]*90/mins

    if "total.xgShot" in out.columns:
        out["xg90"] = out["total.xgShot"]*90/mins
    elif "total.expectedGoals" in out.columns:
        out["xg90"] = out["total.expectedGoals"]*90/mins

    if "total.xgAssist" in out.columns:
        out["xa90"] = out["total.xgAssist"]*90/mins
    elif "total.expectedAssists" in out.columns:
        out["xa90"] = out["total.expectedAssists"]*90/mins

    if "total.keyPasses" in out.columns: out["kp90"] = out["total.keyPasses"]*90/mins
    if "total.progressivePasses" in out.columns: out["progP90"] = out["total.progressivePasses"]*90/mins
    if "total.progressiveRun" in out.columns: out["progRun90"] = out["total.progressiveRun"]*90/mins

    if "total.duels" in out.columns and "total.duelsWon" in out.columns:
        out["duel_win_pct"] = out["total.duelsWon"]/out["total.duels"].replace(0, np.nan)
    if "total.aerialDuels" in out.columns and "total.aerialDuelsWon" in out.columns:
        out["aerial_win_pct"] = out["total.aerialDuelsWon"]/out["total.aerialDuels"].replace(0, np.nan)

    out["ga90"] = out.get("g90",0) + out.get("a90",0)
    out["xgxa90"] = out.get("xg90",0) + out.get("xa90",0)
    out["minutes"] = out.get("total.minutesOnField", 0)
    return out

def add_age(df, ref_date="2025-01-01"):
    out = df.copy()
    if "birthDate" in out.columns:
        bd = pd.to_datetime(out["birthDate"], errors="coerce")
        ref = pd.Timestamp(ref_date)
        out["age"] = (ref - bd).dt.days/365.25
    else:
        out["age"] = np.nan
    return out

def zscore_series(ser):
    s = ser.replace([np.inf,-np.inf], np.nan).dropna()
    mu = s.mean(); sd = s.std(ddof=0)
    return mu, (sd if sd>0 else np.nan)

def add_zscores_for_impact(df, league_df):
    cols = [c for c in ["ga90","xgxa90","kp90","progP90","progRun90","duel_win_pct","aerial_win_pct"] if c in league_df.columns]
    stats = {}
    for c in cols:
        mu, sd = zscore_series(league_df[c])
        stats[c] = (mu, sd)
    out = df.copy()
    for c in cols:
        mu, sd = stats[c]
        if not (pd.isna(sd) or sd==0):
            out[f"z_{c}"] = (out[c]-mu)/sd
        else:
            out[f"z_{c}"] = np.nan
    # impact index (aceeași rețetă ca în raport)
    W = {"z_ga90":0.35,"z_xgxa90":0.25,"z_kp90":0.10,"z_progP90":0.15,"z_progRun90":0.05,"z_duel_win_pct":0.07,"z_aerial_win_pct":0.03}
    W = {k:v for k,v in W.items() if k in out.columns}
    s = sum(W.values()) or 1.0
    W = {k:v/s for k,v in W.items()}
    idx = pd.Series(0.0, index=out.index)
    for k,w in W.items():
        idx = idx.add(out[k].fillna(0)*w, fill_value=0)
    out["impact_index"] = idx
    return out

def cosine(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if np.any(np.isnan(a)) or np.any(np.isnan(b)): return np.nan
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na==0 or nb==0: return np.nan
    return float(np.dot(a,b)/(na*nb))

# ===================== LOAD & PREP =====================
# 1) incarca ALL PLAYERS (pentru selectie & stil de echipa)
all_raw = pd.read_csv(ALL_PLAYERS_CSV, low_memory=False)
all_agg = add_age(add_per90(aggregate_player_team(all_raw)))

# 2) calculeaza stilul fiecarei echipe (media pe STYLE_BASE)
STYLE_COLS = [c for c in STYLE_BASE if c in all_agg.columns]
team_style = (all_agg.groupby("teams.name")[STYLE_COLS].mean()
              .rename(columns={c:f"team_{c}" for c in STYLE_COLS}))

# 3) incarca TRANSFERS pentru a construi etichete (HIT/MISS) la antrenare
tr_raw = pd.read_csv(TRANSFERS_CSV, low_memory=False)
tr_agg = add_age(add_per90(aggregate_player_team(tr_raw)))

# z-score + impact fata de LIGA (folosim all_agg ca referinta de liga)
tr_agg = add_zscores_for_impact(tr_agg, all_agg)
tr_agg["eligible"] = tr_agg["minutes"] >= MIN_MINUTES
tr_agg["label"] = np.where(tr_agg["eligible"] & (tr_agg["impact_index"]>=HIT_Z), 1,
                    np.where(tr_agg["eligible"] & (tr_agg["impact_index"]<=MISS_Z), 0, np.nan))

# pastram doar observatiile clare HIT/MISS
train_df = tr_agg[tr_agg["label"].notna()].copy()

# 4) features pentru model (NU folosim impact la input!)
# - vector stil jucator (STYLE_COLS)
# - varsta
# - pozitie (prima litera din code: F/M/D/G)
# - similaritate jucator–echipa curenta (informativ la antrenare)
# - la predicție vom folosi similaritatea cu echipa-țintă
all_agg["pos_bucket"] = all_agg.get("positions.position.code","U").astype(str).str[:1].replace({"": "U"})
train_df["pos_bucket"] = train_df.get("positions.position.code","U").astype(str).str[:1].replace({"": "U"})

for p in ["F","M","D","G","U"]:
    train_df[f"pos_{p}"] = (train_df["pos_bucket"]==p).astype(int)

# similaritate cu echipa curenta (pentru antrenare)
cur_team_style = team_style.copy()
train_df = train_df.merge(cur_team_style, left_on="teams.name", right_index=True, how="left")
train_df["style_sim_cur"] = [
    cosine(train_df.loc[i, STYLE_COLS], train_df.loc[i, [f"team_{c}" for c in STYLE_COLS]])
    for i in train_df.index
]

FEATURES = ["style_sim_cur","age","pos_F","pos_M","pos_D","pos_G"] + [c for c in STYLE_COLS if c not in []]
X = (train_df[FEATURES].replace([np.inf,-np.inf], np.nan).fillna(0.0)).values
y = train_df["label"].astype(int).values

# 5) antreneaza modelul
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=600, C=1.0, class_weight="balanced", random_state=RANDOM_STATE))
])
pipe.fit(X, y)

# ===================== UTILS PENTRU CAUTARE =====================
# indici auxiliari
all_agg["name_norm"] = all_agg.apply(
    lambda r: norm_txt(r["full_name"] if str(r.get("full_name","")).strip() else r.get("shortName","")),
    axis=1
)
teams_available = sorted([t for t in all_agg["teams.name"].dropna().unique().tolist() if str(t).strip()])

def pick_player_by_name(q, topn=8):
    qn = norm_txt(q)
    # cautare exacta
    exact = all_agg[all_agg["name_norm"]==qn]
    if not exact.empty:
        # daca acelasi jucator are mai multe randuri (sezoane/echipe), luam varianta cu cele mai multe minute
        exact = exact.sort_values("minutes", ascending=False)
        return exact.iloc[0:1]

    # altfel fuzzy pe nume complet (norm)
    pool = all_agg.dropna(subset=["name_norm"]).copy()
    choices = pool["name_norm"].unique().tolist()
    matches = difflib.get_close_matches(qn, choices, n=topn, cutoff=0.6)
    cand = pool[pool["name_norm"].isin(matches)].copy()
    # prefera observatia cu cele mai multe minute
    if not cand.empty:
        cand = cand.sort_values(["name_norm","minutes"], ascending=[True,False]).drop_duplicates("name_norm", keep="first")
    return cand.head(topn)

def pick_team_by_name(q_team):
    # match simplu: exact sau fuzzy pe nume
    if q_team in teams_available:
        return q_team
    matches = difflib.get_close_matches(q_team, teams_available, n=1, cutoff=0.5)
    return matches[0] if matches else None

def predict_transfer(player_row, target_team):
    """
    player_row: Series din all_agg (o singura inregistrare)
    target_team: str, nume echipa tinta exact (din teams_available)
    return: dict cu prob_hit, verdict, explicatii
    """
    # vector stil jucator
    v_player = player_row[STYLE_COLS].astype(float).values
    # vector stil echipa tinta
    v_team = team_style.loc[target_team, [f"team_{c}" for c in STYLE_COLS]].astype(float).values
    # similaritate
    sim = cosine(v_player, v_team)

    # pozitie
    pos_code = str(player_row.get("positions.position.code","U"))[:1] if pd.notna(player_row.get("positions.position.code")) else "U"
    pos_F = 1 if pos_code=="F" else 0
    pos_M = 1 if pos_code=="M" else 0
    pos_D = 1 if pos_code=="D" else 0
    pos_G = 1 if pos_code=="G" else 0

    age = float(player_row.get("age", np.nan))
    feats = [sim, age, pos_F, pos_M, pos_D, pos_G] + [float(player_row.get(c,0.0)) for c in STYLE_COLS]

    Xq = np.asarray(feats, dtype=float).reshape(1, -1)
    prob_hit = float(pipe.predict_proba(Xq)[0,1])

    # reguli simple pentru verdict
    if prob_hit >= 0.60:
        verdict = "HIT (probabila reusita)"
    elif prob_hit <= 0.40:
        verdict = "MISS (risc de nereusita)"
    else:
        verdict = "UNCLEAR (zona gri)"

    # expunem cateva semnale utile
    info = {
        "player": (player_row.get("full_name") or player_row.get("shortName")),
        "current_team": player_row.get("teams.name"),
        "target_team": target_team,
        "age": None if np.isnan(age) else round(age,1),
        "pos_code": pos_code,
        "style_similarity": None if np.isnan(sim) else round(sim,3),
        "prob_hit": round(prob_hit,3),
        "verdict": verdict
    }
    return info

def print_player_candidates(df_cand):
    print("\nCandidati gasiti (alege exact numele la input):")
    for _, r in df_cand.iterrows():
        nm = r.get("full_name") or r.get("shortName")
        tm = r.get("teams.name")
        mn = int(r.get("minutes",0))
        pos = str(r.get("positions.position.code",""))
        print(f" - {nm}  [{tm}]  {mn}'  ({pos})")

# ===================== BUCLE CONSOLA =====================
print("\n=== SIMULATOR TRANSFERURI (Superliga) ===")
print("Scrie la prompt:  Nume Jucator | Echipa Tinta")
print("Exemple:  Louis Munteanu | CFR Cluj")
print("          Valentin Costache | Rapid")
print("Tasteaza ENTER gol sau 'exit' pentru iesire.\n")

while True:
    try:
        line = input(">> ").strip()
    except EOFError:
        break

    if not line or line.lower() in ("exit","quit"):
        print("Bye!")
        break

    if "|" not in line:
        print("Format asteptat:  Nume Jucator | Echipa Tinta")
        continue

    p_name, t_name = [x.strip() for x in line.split("|", 1)]

    # 1) identifica jucatorul
    cand = pick_player_by_name(p_name, topn=8)
    if cand.empty:
        print("Nu am gasit jucatorul in baza Superligii.")
        continue
    # daca avem mai multi cu acelasi nume, luam pe cel cu cele mai multe minute (afisam si optiuni)
    if len(cand) > 1:
        # daca unul e match perfect (dupa normalizare) il alegem
        exact = cand[cand["name_norm"]==norm_txt(p_name)]
        pick = exact.iloc[0] if not exact.empty else cand.sort_values("minutes", ascending=False).iloc[0]
        if exact.empty:
            print_player_candidates(cand)
            print(f"\nAm ales automat: {(pick.get('full_name') or pick.get('shortName'))} [{pick.get('teams.name')}] cu cele mai multe minute.")
        player_row = pick
    else:
        player_row = cand.iloc[0]

    # 2) echipa tinta
    target_team = pick_team_by_name(t_name)
    if not target_team:
        print("Nu recunosc echipa tinta. Echipe disponibile (ex.):")
        print(", ".join(teams_available[:12]) + ", ...")
        continue

    # 3) prezice
    info = predict_transfer(player_row, target_team)

    # 4) afiseaza rezultat
    print("\n=== Rezultat simulare ===")
    print(f"Jucator:       {info['player']}  (varsta: {info['age']}, poz: {info['pos_code']})")
    print(f"Echipa curenta: {player_row.get('teams.name')}")
    print(f"Echipa tinta:   {info['target_team']}")
    print(f"Similaritate stil jucator–echipa: {info['style_similarity']}")
    print(f"Probabilitate HIT: {info['prob_hit']}")
    print(f"Verdict: {info['verdict']}")
    print("Nota: Modelul foloseste semnale per-90 si potrivirea de stil; nu garanteaza reusita, dar ofera un scor comparativ.\n")
