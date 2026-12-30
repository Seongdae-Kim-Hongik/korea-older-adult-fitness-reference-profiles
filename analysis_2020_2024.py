#!/usr/bin/env python3
"""Reference centiles (chair stand, TUG, sit-and-reach), latent class analysis of functional impairment,
and Oaxaca-Blinder decompositions in Korean adults aged 65+ (National Fitness 100, 2020-2024)."""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.special import logsumexp
import statsmodels.api as sm

warnings.filterwarnings("ignore")


DATA_P = os.environ["NF100_SENIOR_PARQUET"]   # merged MDIS National Fitness 100 senior microdata
OUT_DIR = os.environ.get("OUT_DIR", "results")
os.makedirs(OUT_DIR, exist_ok=True)

raw = pd.read_parquet(DATA_P)
print(f"=== LOADED NATIONAL FITNESS 100 SENIOR COHORT: N={len(raw):,} (Years={sorted(raw['연도'].unique().tolist())}) ===")

def to_num(s):
    v = pd.to_numeric(s, errors="coerce")
    # Remove known MDIS missing sentinels (>=999 or <=-99)
    v = v.where((v > -90) & (v < 900), np.nan)
    return v

def coalesce_num(df, cols, lo=None, hi=None):
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for c in cols:
        if c in df.columns:
            v = to_num(df[c])
            if lo is not None: v = v.where(v >= lo, np.nan)
            if hi is not None: v = v.where(v <= hi, np.nan)
            out = out.fillna(v)
    return out

# 1. Coalesce all year-specific column aliases cleanly
df = pd.DataFrame(index=raw.index)
df["year"] = pd.to_numeric(raw["연도"], errors="coerce").astype(int)

# Age band: verify exact 2017 mapping first!
m17 = raw["연도"] == 2017
print("2017 age-band verification (연령집단 -> min/max 연령(만)):")
print(raw.loc[m17].groupby("연령집단")["연령(만)"].agg(["count", "min", "max"]).to_string())

age_raw = pd.Series(np.nan, index=raw.index, dtype=float)
for c in ["연령구간", "연령집단", "연령_구간", "연령코드", "측정연령수", "연령구분"]:
    if c in raw.columns:
        v = pd.to_numeric(raw[c], errors="coerce")
        v = v.where(v.isin([10, 11, 12, 13]), np.nan)
        age_raw = age_raw.fillna(v)
df["age_band"] = age_raw  # 10=65-69, 11=70-74, 12=75-79, 13=80+

# Measurements coalesced with strict physiological plausibility bounds
df["height"] = coalesce_num(raw, ["신장", "신장(cm)", "신장cm", "측정항목값__신장(cm)"], lo=120, hi=210)
df["weight"] = coalesce_num(raw, ["체중", "체중(kg)", "체중kg", "측정항목값__체중(kg)"], lo=25, hi=150)
df["bmi"] = coalesce_num(raw, ["bmi", "BMI", "신체질량지수", "신체질량지수(BMI)", "BMI(kg)", "BMIkg", "측정항목값__BMI(kg)"], lo=12, hi=50)
df["bmi"] = df["bmi"].fillna(df["weight"] / ((df["height"] / 100.0) ** 2))
df["bf_pct"] = coalesce_num(raw, ["체지방", "체지방률", "체지방(율)", "체지방율", "체지방율(%)", "측정항목값__체지방율(%)"], lo=5, hi=65)
df["waist"] = coalesce_num(raw, ["허리둘레", "허리둘레(cm)", "허리둘레cm", "측정항목값__허리둘레(cm)"], lo=45, hi=150)

# Grip strength (max / dominant hand in kg)
grip_l = coalesce_num(raw, ["악력(좌)", "악력좌kg", "악력(좌)(kg)", "측정항목값__악력_좌(kg)", "악력(ND)"], lo=3, hi=80)
grip_r = coalesce_num(raw, ["악력(우)", "악력우kg", "악력(우)(kg)", "측정항목값__악력_우(kg)", "악력(D)"], lo=3, hi=80)
grip_lr_max = np.fmax(grip_l, grip_r)
df["grip"] = coalesce_num(raw, ["절대악력", "측정항목값__절대악력(kg)", "악력majorhand", "악력_max", "악력", "악력_D"], lo=3, hi=80).fillna(grip_lr_max)
df["grip_asym_pct"] = np.where(grip_l.notna() & grip_r.notna() & (grip_lr_max > 5), np.abs(grip_r - grip_l) / grip_lr_max * 100.0, np.nan)

# 30-second chair stand (reps)
df["chair30"] = coalesce_num(raw, [
    "의자에_앉아_일어서기", "의자에서일어섰다앉기", "의자에서일어섰다앉기_(회30초)_-_65세_이상_노인체력항목",
    "측정항목값__의자에앉았다일어서기(회)", "의자에서앉고일어서기(회)", "의자에서앉고일어서기회", "의자에서_앉고_일어서기(회)"
], lo=1, hi=50)

# 3m Timed Up-and-Go / Target Turn (seconds, lower = faster/better)
df["tug3m"] = coalesce_num(raw, [
    "의자에_앉아_3미터", "3m_표적돌아오기", "3m_표적_돌아오기_-_65세_이상_노인체력항목",
    "측정항목값__의자에앉아_3M표적_돌아오기(초)", "의자에앉아3m표적돌아오기(초)", "의자에앉아3m표적돌아오기초", "의자에_앉아_3m_표적_돌아오기(초)"
], lo=2.0, hi=25.0)

# Sit-and-reach flexibility (cm)
df["flex"] = coalesce_num(raw, [
    "앉아_윗몸앞으로_굽히기", "앉아윗몸앞으로굽히기", "측정항목값__앉아윗몸앞으로굽히기(cm)",
    "앉아윗몸앞으로굽히기(cm)", "앉아윗몸앞으로굽히기cm", "앉아_윗몸앞으로_굽히기(cm)"
], lo=-30, hi=45)

# Forensic Sex Verification per Year using Height & Grip Strength!
sex_raw = pd.Series("", index=raw.index, dtype=str)
for c in ["성별", "성별코드", "성별구분코드"]:
    if c in raw.columns:
        s = raw[c].astype(str).str.strip().replace({"nan": "", "None": ""})
        sex_raw = sex_raw.where(sex_raw != "", s)
df["sex_raw"] = sex_raw

print("\n=== FORENSIC SEX POLARITY VERIFICATION BY YEAR (MEAN HEIGHT & GRIP) ===")
female_vec = np.full(len(df), np.nan)
for yr, g in df.groupby("year"):
    stats_y = g.groupby("sex_raw")[["height", "grip"]].agg(["count", "mean"])
    # Taller & stronger group = Male (0), shorter & lower grip = Female (1)
    grp_means = g.groupby("sex_raw")["height"].mean().dropna()
    if len(grp_means) == 2:
        male_code = grp_means.idxmax()
        fem_code = grp_means.idxmin()
        female_vec[g.index[g["sex_raw"] == male_code]] = 0.0
        female_vec[g.index[g["sex_raw"] == fem_code]] = 1.0
        print(f"  {yr}: Male='{male_code}' (h={grp_means[male_code]:.1f}cm, grip={g.loc[g['sex_raw']==male_code,'grip'].mean():.1f}kg, n={(g['sex_raw']==male_code).sum():,}) | Female='{fem_code}' (h={grp_means[fem_code]:.1f}cm, grip={g.loc[g['sex_raw']==fem_code,'grip'].mean():.1f}kg, n={(g['sex_raw']==fem_code).sum():,})")
df["female"] = female_vec

# Clean core analytic cohort: valid age_band, sex, grip, chair30, tug3m, bf_pct, flex
print("\n=== NON-MISSING COUNTS AFTER COALESCING ===")
for c in ["age_band", "female", "height", "weight", "bmi", "bf_pct", "grip", "chair30", "tug3m", "flex", "grip_asym_pct"]:
    print(f"  {c:16s}: {df[c].notna().sum():>7,} ({df[c].notna().mean()*100:5.1f}%)")

core = df.dropna(subset=["age_band", "female", "grip", "chair30", "tug3m", "bf_pct", "flex", "bmi", "height"]).copy()
print(f"\n=== COMPLETE 5-BIOMARKER GERIATRIC COHORT: N={len(core):,} (Years={core['year'].value_counts().sort_index().to_dict()}) ===")

# Restriction: 2019 handgrip was recorded as integers and was consistently lower than in other years,
# so the analytic sample is limited to 2020-2024 (0.1-kg bilateral-maximum protocol).
core = core[core["year"].between(2020, 2024)].copy()
print(f"2020-2024 analytic sample: N={len(core):,}", core["year"].value_counts().sort_index().to_dict())

# 2. National Normative Reference Centiles (P5, P10, P25, P50, P75, P90, P95) by Sex x Age-Band
age_labels = {10.0: "65–69", 11.0: "70–74", 12.0: "75–79", 13.0: "80+"}
centiles = {}
print("\n=== NATIONAL NORMATIVE MEDIANS (P50) BY SEX x AGE BAND ===")
for sx, sx_lbl in [(0.0, "Men"), (1.0, "Women")]:
    centiles[sx_lbl] = {}
    for ab, ab_lbl in age_labels.items():
        sub = core[(core["female"] == sx) & (core["age_band"] == ab)]
        centiles[sx_lbl][ab_lbl] = {"n": int(len(sub))}
        for col in ["chair30", "tug3m", "flex"]:
            qs = np.percentile(sub[col].values, [5, 10, 25, 50, 75, 90, 95])
            centiles[sx_lbl][ab_lbl][col] = {
                "mean": float(sub[col].mean()), "sd": float(sub[col].std()),
                "p5": float(qs[0]), "p10": float(qs[1]), "p25": float(qs[2]),
                "p50": float(qs[3]), "p75": float(qs[4]), "p90": float(qs[5]), "p95": float(qs[6]),
            }
        c0 = centiles[sx_lbl][ab_lbl]
        print(sx_lbl, ab_lbl, c0["n"], [c0[v]["p50"] for v in ("chair30","tug3m","flex")])

# 3. Clinical Impairment Indicators (AWGS 2019 + Sex-Specific Empirical Thresholds)
# AWGS 2019 Low Handgrip: <28 kg (men), <18 kg (women)
core["low_grip"] = np.where(core["female"] == 0, core["grip"] < 28.0, core["grip"] < 18.0).astype(float)
# High Body Fat % (Obesity): >=25% men, >=35% women (WHO/KSSO geriatric adiposity thresholds)
core["high_bf"] = np.where(core["female"] == 0, core["bf_pct"] >= 25.0, core["bf_pct"] >= 35.0).astype(float)
# Sex-specific poorest quintile for Chair30 (<=P20), TUG3m (>=P80 slowness), Flexibility (<=P20)
for sx in [0.0, 1.0]:
    m_s = core["female"] == sx
    p20_ch = np.percentile(core.loc[m_s, "chair30"], 20)
    p80_tg = np.percentile(core.loc[m_s, "tug3m"], 80)
    p20_fl = np.percentile(core.loc[m_s, "flex"], 20)
    core.loc[m_s, "low_chair"] = (core.loc[m_s, "chair30"] <= p20_ch).astype(float)
    core.loc[m_s, "slow_tug"] = (core.loc[m_s, "tug3m"] >= p80_tg).astype(float)
    core.loc[m_s, "low_flex"] = (core.loc[m_s, "flex"] <= p20_fl).astype(float)
    print(f"  Thresholds ({'Women' if sx==1 else 'Men'}): Chair30 <= {p20_ch:.1f} reps | TUG3m >= {p80_tg:.2f} s | Flex <= {p20_fl:.1f} cm")

# 4. Multi-Start Bernoulli LCA (K=2..5) across the 5 Geriatric Impairment Indicators
lca_cols = ["low_grip", "low_chair", "slow_tug", "low_flex", "high_bf"]
X_lca = core[lca_cols].values.astype(float)
N, J = X_lca.shape

def fit_bernoulli_lca(X, K, n_starts=50, max_iter=20000, tol=1e-7, seed=42):
    # EM on the unique response patterns (at most 2**J) weighted by their frequencies
    U, inv, cnt = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    cnt = cnt.astype(float)
    N, J = X.shape
    rng = np.random.default_rng(seed)
    best, lls = None, []
    for s in range(n_starts):
        pi = rng.dirichlet(np.ones(K) * 2.0)
        theta = rng.uniform(0.10, 0.85, size=(K, J))
        prev_ll = -np.inf
        for it in range(max_iter):
            log_p = U @ np.log(theta.T) + (1.0 - U) @ np.log(1.0 - theta.T) + np.log(pi + 1e-12)[None, :]
            lse = logsumexp(log_p, axis=1, keepdims=True)
            ll = float((cnt * lse[:, 0]).sum())
            resp = np.exp(log_p - lse)
            w = resp * cnt[:, None]
            nk = w.sum(axis=0) + 1e-10
            pi = nk / N
            theta = np.clip((w.T @ U + 1e-6) / (nk[:, None] + 2e-6), 1e-5, 1 - 1e-5)
            if abs(ll - prev_ll) < tol: break
            prev_ll = ll
        lls.append(ll)
        if best is None or ll > best["ll"]:
            n_par = K * J + (K - 1)
            ent = 1.0 - float(-(cnt[:, None] * resp * np.log(np.clip(resp, 1e-15, 1.0))).sum() / (N * np.log(K)))
            best = {"K": K, "ll": ll, "bic": -2 * ll + n_par * np.log(N), "aic": -2 * ll + 2 * n_par, "entropy": ent,
                    "pi": pi.copy(), "theta": theta.copy(), "resp": resp[inv.ravel()], "n_par": n_par, "iters": it + 1}
    best["n_replicated"] = int(sum(best["ll"] - v < 0.5 for v in lls))
    return best

print("\n=== MULTI-START LCA (K=2..5, N={:,}) ===".format(N))
lca_models = {}
for K in [2, 3, 4, 5]:
    rk = fit_bernoulli_lca(X_lca, K, n_starts=50, seed=200 + K)
    lca_models[K] = rk
    print(f"  K={K}: LL={rk['ll']:,.1f} | BIC={rk['bic']:,.1f} | Entropy={rk['entropy']:.3f} | Pi={[round(x*100,1) for x in sorted(rk['pi'], reverse=True)]}")

# Select K=4 (order from lowest mean impairment to highest)
lca4 = lca_models[4]
ord4 = np.argsort(lca4["theta"].mean(axis=1))
pi4 = lca4["pi"][ord4]; th4 = lca4["theta"][ord4]; resp4 = lca4["resp"][:, ord4]
lca4_profs = []
for c in range(4):
    lca4_profs.append({"idx": c, "share_pct": float(pi4[c]*100), "mean_imp": float(th4[c].mean()),
                       "item_probs": [float(v) for v in th4[c]]})
    print(f"  Class {c+1} (share={pi4[c]*100:5.1f}%): LowGrip={th4[c,0]*100:4.1f}% | LowChair={th4[c,1]*100:4.1f}% | SlowTUG={th4[c,2]*100:4.1f}% | LowFlex={th4[c,3]*100:4.1f}% | HighBF={th4[c,4]*100:4.1f}%")

core["age70"] = (core["age_band"] == 11).astype(float)
core["age75"] = (core["age_band"] == 12).astype(float)
core["age80"] = (core["age_band"] == 13).astype(float)
core["era_post"] = core["year"].isin([2022, 2023, 2024]).astype(float)   # reference: 2020-2021

# 7. Oaxaca-Blinder Decomposition of Age 80+ vs 65-69 Mobility (3m TUG) & Chair Stand Gaps
def oaxaca_ols(y, g1_mask, X, names):
    g1 = g1_mask.astype(bool); g0 = ~g1
    mp = sm.OLS(y, sm.add_constant(X)).fit()
    bp = mp.params[1:]
    x1, x0 = X[g1].mean(axis=0), X[g0].mean(axis=0)
    y1, y0 = float(y[g1].mean()), float(y[g0].mean())
    gap = y1 - y0
    cont = (x1 - x0) * bp
    exp_ = float(cont.sum()); unx_ = float(gap - exp_)
    return {"y1": y1, "y0": y0, "raw_gap": float(gap), "explained": exp_, "unexplained": unx_,
            "explained_pct": float(exp_ / gap * 100) if abs(gap) > 1e-6 else 0.0,
            "unexplained_pct": float(unx_ / gap * 100) if abs(gap) > 1e-6 else 0.0,
            "by_var": {nm: float(v) for nm, v in zip(names, cont)}}

print("\n=== OAXACA-BLINDER DECOMPOSITIONS (AGE 80+ VS 65-69 & WOMEN VS MEN) ===")
sub_age = core[core["age_band"].isin([10.0, 13.0])].copy()
ob_x = ["female", "grip", "bf_pct", "height", "flex", "era_post"]
ob_tug_age = oaxaca_ols(sub_age["tug3m"].values, (sub_age["age_band"] == 13.0).values, sub_age[ob_x].values, ob_x)
ob_ch_age  = oaxaca_ols(sub_age["chair30"].values, (sub_age["age_band"] == 13.0).values, sub_age[ob_x].values, ob_x)
ob_x_sex = ["age70", "age75", "age80", "grip", "bf_pct", "height", "flex"]
ob_tug_sex = oaxaca_ols(core["tug3m"].values, (core["female"] == 1.0).values, core[ob_x_sex].values, ob_x_sex)
print(f"  Age 80+ vs 65-69 TUG3m  : Gap={ob_tug_age['raw_gap']:+.3f}s | Explained={ob_tug_age['explained']:+.3f}s ({ob_tug_age['explained_pct']:.1f}%) | Grip={ob_tug_age['by_var']['grip']:+.3f}s")
print(f"  Age 80+ vs 65-69 Chair30: Gap={ob_ch_age['raw_gap']:+.3f} reps | Explained={ob_ch_age['explained']:+.3f} ({ob_ch_age['explained_pct']:.1f}%) | Grip={ob_ch_age['by_var']['grip']:+.3f}")
print(f"  Women vs Men TUG3m      : Gap={ob_tug_sex['raw_gap']:+.3f}s | Explained={ob_tug_sex['explained']:+.3f}s ({ob_tug_sex['explained_pct']:.1f}%)")

master = {
    "sample": {"total_raw": int(len(raw)), "analytic_n": int(len(core)),
        "years": core["year"].value_counts().sort_index().to_dict(),
        "men": int((core["female"]==0).sum()), "women": int((core["female"]==1).sum()),
        "age_n": {age_labels[k]: int((core["age_band"]==k).sum()) for k in age_labels},
        "low_grip_pct": float(core["low_grip"].mean()*100), "high_bf_pct": float(core["high_bf"].mean()*100)},
    "centiles": centiles,
    "lca_fit": [{"K": K, "ll": float(m["ll"]), "bic": float(m["bic"]), "aic": float(m["aic"]), "entropy": float(m["entropy"]), "n_par": int(m["n_par"]), "starts_reaching_best": m["n_replicated"], "iterations": m["iters"],
                 "shares": sorted([float(x*100) for x in m["pi"]], reverse=True)} for K, m in lca_models.items()],
    "lca4_profiles": lca4_profs,
    "lca4_avepp": [float(resp4[resp4.argmax(1)==c, c].mean()) for c in range(4)],
    "lca4_modal_pct": [float((resp4.argmax(1)==c).mean()*100) for c in range(4)],
    "oaxaca": {"age80_tug": ob_tug_age, "age80_chair": ob_ch_age, "sex_tug": ob_tug_sex},
}
with open(os.path.join(OUT_DIR, "results_2020_2024.json"), "w", encoding="utf-8") as fh:
    json.dump(master, fh, ensure_ascii=False, indent=2, default=str)
print("saved")
