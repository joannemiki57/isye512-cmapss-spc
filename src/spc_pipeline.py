"""SPC monitoring of turbofan engine degradation (NASA C-MAPSS FD001).

Question: how early can control charts flag degradation before failure,
and which chart works best?

Usage (from the repo root):
    python src/spc_pipeline.py                # reads data/, writes results/
    python src/spc_pipeline.py DATA_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
FIG, TAB, HAND = OUT / "figures", OUT / "tables", OUT / "team_handoff"
for d in (FIG, TAB, HAND):
    d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- settings
M = 30            # Phase I length: each engine's first M cycles
N_SUB = 5         # Xbar-R subgroup size (consecutive cycles)
A2, D2_N2, D4_N2 = 0.577, 1.128, 3.267
EXAMPLE_UNITS = (1, 30)  # unit 1 (life 192) and unit 30, a typical engine for the chart comparison
SAFETY = 20       # action limit must leave at least this many cycles (train)
LAM = 0.2         # EWMA weight used for the two-level rule

SENSOR_NAMES = {
    "s1": "T2 fan inlet temp", "s2": "T24 LPC outlet temp", "s3": "T30 HPC outlet temp",
    "s4": "T50 LPT outlet temp", "s5": "P2 fan inlet pressure", "s6": "P15 bypass duct pressure",
    "s7": "P30 HPC outlet pressure", "s8": "Nf fan speed", "s9": "Nc core speed",
    "s10": "epr engine pressure ratio", "s11": "Ps30 HPC static pressure",
    "s12": "phi fuel flow / Ps30", "s13": "NRf corrected fan speed",
    "s14": "NRc corrected core speed", "s15": "BPR bypass ratio", "s16": "farB burner fuel-air ratio",
    "s17": "htBleed bleed enthalpy", "s18": "Nf_dmd demanded fan speed",
    "s19": "PCNfR_dmd demanded corrected fan speed", "s20": "W31 HPT coolant bleed",
    "s21": "W32 LPT coolant bleed",
}
CONSTANT = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
WEAK = ["s8", "s9", "s13", "s14"]
SENSORS = [s for s in SENSOR_NAMES if s not in CONSTANT + WEAK]
COLS = ["unit", "cycle", "os1", "os2", "os3"] + list(SENSOR_NAMES)


def load(name):
    df = pd.read_csv(DATA / name, sep=r"\s+", header=None).iloc[:, :26]
    df.columns = COLS
    return df


train, test = load("train_FD001.txt"), load("test_FD001.txt")
rul = pd.read_csv(DATA / "RUL_FD001.txt", header=None).iloc[:, 0].to_numpy()
life = train.groupby("unit")["cycle"].max()
train["rul"] = train["unit"].map(life) - train["cycle"]
test_last = test.groupby("unit")["cycle"].max()
test_rul_end = pd.Series(rul, index=test_last.index)
test_fail = test_last + test_rul_end

# ----------------------------------------------------------- sensor screening
screen = []
for s, name in SENSOR_NAMES.items():
    sd = train[s].std()
    corr = np.corrcoef(train["cycle"], train[s])[0, 1] if sd > 0 else 0.0
    per_engine = train.groupby("unit")[["cycle", s]].apply(
        lambda g: np.sign(np.corrcoef(g["cycle"], g[s])[0, 1]) if g[s].std() > 0 else 0.0)
    same_sign = float((per_engine == np.sign(corr)).mean()) if corr != 0 else 0.0
    if s in CONSTANT:
        reason = "constant or near constant"
    elif s in ("s9", "s14"):
        reason = "trend direction differs across engines"
    elif s in WEAK:
        reason = "weakest trend, coarse resolution, duplicates its pair"
    else:
        reason = "used"
    screen.append(dict(sensor=s, name=name, std=round(sd, 4), corr_with_cycle=round(corr, 3),
                       share_engines_same_trend=round(same_sign, 2), distinct_values=train[s].nunique(),
                       used=s in SENSORS, reason=reason))
screen = pd.DataFrame(screen)
direction = {s: float(np.sign(np.corrcoef(train["cycle"], train[s])[0, 1])) for s in SENSORS}
screen["direction"] = screen["sensor"].map(lambda s: {1.0: "increases", -1.0: "decreases"}.get(direction.get(s), ""))


# ------------------------------------------------------- Phase I and health index
def mr_sigma(df, cols):
    """Pooled sigma from moving ranges inside each engine's Phase I (MR-bar / d2)."""
    p1 = df[df["cycle"] <= M]
    return p1.groupby("unit")[cols].diff().abs().mean() / D2_N2


def signed_z(df, sigma0):
    """z = sign * (x - engine's own Phase I mean) / fleet sigma; positive = worse."""
    mu0 = df[df["cycle"] <= M].groupby("unit")[SENSORS].mean()
    z = df[["unit", "cycle"]].copy()
    for s in SENSORS:
        z[s] = direction[s] * (df[s] - df["unit"].map(mu0[s])) / sigma0[s]
    return z, mu0


sigma0 = mr_sigma(train, SENSORS)
ztr, mu0_train = signed_z(train, sigma0)
ztr["HI_avg"] = ztr[SENSORS].mean(axis=1)
SIG_HI = float(mr_sigma(ztr, ["HI_avg"])["HI_avg"])  # averaging shrinks noise, so re-standardize
ztr["HI"] = ztr["HI_avg"] / SIG_HI
zte, mu0_test = signed_z(test, sigma0)                  # same fleet sigma and signs as train
zte["HI_avg"] = zte[SENSORS].mean(axis=1)
zte["HI"] = zte["HI_avg"] / SIG_HI
STATS = SENSORS + ["HI"]

p1 = ztr[ztr["cycle"] <= M].copy()
for s in STATS:
    p1[s] = p1[s] - p1.groupby("unit")[s].transform("mean")
phase1 = pd.DataFrame({
    "acf_lag1": {s: p1.groupby("unit")[s].apply(lambda x: x.autocorr(1)).mean() for s in STATS},
    "share_beyond_3sigma": {s: (p1[s].abs() > 3).mean() for s in STATS},
    "between_engine_sd_of_mu0_over_sigma0": {s: mu0_train[s].std() / sigma0[s] for s in SENSORS},
}).round(4)


# ----------------------------------------------------------------- charts
def first(idx):
    return int(idx[0]) if len(idx) else None


def cusum(x, k=0.5):
    c, prev = np.zeros(len(x)), 0.0
    for i, v in enumerate(x):
        prev = max(0.0, v - k + prev)
        c[i] = prev
    return c


def ewma(x, lam):
    z, prev = np.zeros(len(x)), 0.0
    for i, v in enumerate(x):
        prev = lam * v + (1 - lam) * prev
        z[i] = prev
    t = np.arange(1, len(x) + 1)
    sd = np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))  # EWMA sd in sigma units
    return z, sd


def pooled_rbar(z, s):
    """Mean subgroup range over Phase I subgroups of N_SUB consecutive cycles."""
    rs = []
    for _, g in z[z["cycle"] <= M].groupby("unit"):
        v = g[s].to_numpy()
        nb = len(v) // N_SUB
        rs.extend(np.ptp(v[: nb * N_SUB].reshape(nb, N_SUB), axis=1))
    return float(np.mean(rs))


def xbar_alarm(x, ucl):
    nb = len(x) // N_SUB
    if nb == 0:
        return None
    xb = x[: nb * N_SUB].reshape(nb, N_SUB).mean(axis=1)
    j = first(np.where(xb > ucl)[0])
    return None if j is None else j * N_SUB + N_SUB - 1


# Every chart is one-sided upper on signed z (degradation direction is known).
def make_methods(ucl_xbar):
    return {
        "Shewhart I (3 sigma)": lambda x: first(np.where(x > 3.0)[0]),
        "Xbar n=5": lambda x: xbar_alarm(x, ucl_xbar),
        "CUSUM k=0.5 h=5": lambda x: first(np.where(cusum(x) > 5.0)[0]),
        "EWMA lambda=0.2 L=3": lambda x: (lambda z, sd: first(np.where(z > 3.0 * sd)[0]))(*ewma(x, 0.2)),
        "EWMA lambda=0.1 L=2.7": lambda x: (lambda z, sd: first(np.where(z > 2.7 * sd)[0]))(*ewma(x, 0.1)),
    }


METHOD_NAMES = list(make_methods(0).keys())
UCL_XBAR = {s: A2 * pooled_rbar(ztr, s) for s in STATS}


def run(z):
    rows = []
    for s in STATS:
        methods = make_methods(UCL_XBAR[s])
        for u, g in z.groupby("unit"):
            g2 = g[g["cycle"] > M]
            x, cyc = g2[s].to_numpy(), g2["cycle"].to_numpy()
            for name, f in methods.items():
                a = f(x) if len(x) else None
                rows.append(dict(unit=u, stat=s, method=name,
                                 alarm_cycle=int(cyc[a]) if a is not None else np.nan))
    return pd.DataFrame(rows)


# ------------------------------------------------------------ train results
res = run(ztr)
res["life"] = res["unit"].map(life)
res["lead"] = res["life"] - res["alarm_cycle"]
res["share_of_life_at_alarm"] = res["alarm_cycle"] / res["life"]
summary = (res.groupby(["stat", "method"], sort=False)
           .agg(detect_rate=("alarm_cycle", lambda v: v.notna().mean()),
                median_lead=("lead", "median"), q25_lead=("lead", lambda v: v.quantile(.25)),
                min_lead=("lead", "min"), median_share_of_life=("share_of_life_at_alarm", "median"))
           .reset_index().round(2))


def arl0(f, reps, horizon=20000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        a = f(rng.standard_normal(horizon))
        out.append(a + 1 if a is not None else horizon)
    return float(np.mean(out))


ARL0 = {name: round(arl0(f, 600 if ("EWMA" in name or "CUSUM" in name) else 2000))
        for name, f in make_methods(A2 * 2.326).items()}  # iid N(0,1): Rbar = d2 * sigma

# early drift check: is the early alarm real degradation or a false alarm?
ztr["share_of_life"] = ztr["cycle"] / ztr["unit"].map(life)
hi_by_decile = ztr.groupby(pd.cut(ztr["share_of_life"], np.linspace(0, 1, 11)), observed=True)["HI"].mean()
slope_first_half = [np.polyfit(g["cycle"][g["share_of_life"] < .5], g["HI"][g["share_of_life"] < .5], 1)[0]
                    for _, g in ztr.groupby("unit")]


# --------------------------------------------------- two-level EWMA rule
def ewma_cross(x, threshold, lam=LAM):
    return first(np.where(ewma(x, lam)[0] > threshold)[0])


sweep = []
for c in np.arange(1.0, 20.01, 0.25):
    leads = []
    for u, g in ztr.groupby("unit"):
        g2 = g[g["cycle"] > M]
        a = ewma_cross(g2["HI"].to_numpy(), c)
        leads.append(life[u] - g2["cycle"].to_numpy()[a] if a is not None else np.nan)
    leads = np.asarray(leads, float)
    sweep.append(dict(threshold_sigma=c, detect_rate=np.isfinite(leads).mean(), min_lead=np.nanmin(leads),
                      p10_lead=np.nanpercentile(leads, 10), median_lead=np.nanmedian(leads)))
sweep = pd.DataFrame(sweep)
ACTION = float(sweep[(sweep.detect_rate == 1) & (sweep.min_lead >= SAFETY)]["threshold_sigma"].max())
ACTION_L_MINITAB = ACTION / np.sqrt(LAM / (2 - LAM))  # Minitab L is a multiple of the EWMA sd


# ------------------------------------------------------------ test validation
rte = run(zte)
rte["true_rul_end"] = rte["unit"].map(test_rul_end)
rte["alarmed"] = rte["alarm_cycle"].notna()
BINS, LABELS = [-1, 30, 60, 100, 125, 1000], ["<=30", "31-60", "61-100", "101-125", ">125"]
rte["rul_bin"] = pd.cut(rte["true_rul_end"], bins=BINS, labels=LABELS)
test_rate = (rte.groupby(["stat", "method", "rul_bin"], observed=True, sort=False)["alarmed"].mean()
             .unstack("rul_bin").reset_index().round(2))

fleet = []
for u, g in zte.groupby("unit"):
    g2 = g[g["cycle"] > M]
    x, cyc = g2["HI"].to_numpy(), g2["cycle"].to_numpy()
    z, sd = ewma(x, LAM)
    w = first(np.where(z > 3.0 * sd)[0])
    a = ewma_cross(x, ACTION)
    fleet.append(dict(unit=u, last_cycle=int(test_last[u]), true_rul_at_end=int(test_rul_end[u]),
                      true_failure_cycle=int(test_fail[u]),
                      warning_cycle=int(cyc[w]) if w is not None else np.nan,
                      action_cycle=int(cyc[a]) if a is not None else np.nan))
fleet = pd.DataFrame(fleet)
fleet["warning_true_lead"] = fleet["true_failure_cycle"] - fleet["warning_cycle"]
fleet["action_true_lead"] = fleet["true_failure_cycle"] - fleet["action_cycle"]
act = fleet["action_cycle"].notna()

classification = {}
for cut in (20, 30, 40, 60):
    pos = fleet["true_rul_at_end"] <= cut
    tp, fn = int((pos & act).sum()), int((pos & ~act).sum())
    fp, tn = int((~pos & act).sum()), int((~pos & ~act).sum())
    classification[f"needs maintenance = true RUL <= {cut}"] = dict(
        TP=tp, FN=fn, FP=fp, TN=tn, accuracy=round((tp + tn) / len(fleet), 2))

# ------------------------------------------------------------- reliability
shape, _, scale = stats.weibull_min.fit(life.to_numpy(), floc=0)
b10 = float(stats.weibull_min.ppf(0.10, shape, 0, scale))

# ------------------------------------------------------------------ figures
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

fig, axs = plt.subplots(2, 2, figsize=(10, 6))
for ax, s in zip(axs.flat, ["s4", "s11", "s12", "s7"]):
    for _, g in train.groupby("unit"):
        ax.plot(-g["rul"], g[s], lw=0.4, alpha=0.35, color="tab:blue")
    ax.set_title(f"{s}: {SENSOR_NAMES[s]}")
    ax.set_xlabel("cycles before failure (0 = failure)")
fig.suptitle("FD001 train: 100 engines aligned at failure")
fig.tight_layout(); fig.savefig(FIG / "fig1_sensor_trends.png"); plt.close(fig)

def example_charts(unit):
    g = ztr[ztr.unit == unit]
    x_all, c_all = g["HI"].to_numpy(), g["cycle"].to_numpy()
    x, cyc = x_all[c_all > M], c_all[c_all > M]
    L = int(life[unit])
    methods = make_methods(UCL_XBAR["HI"])
    fig, axs = plt.subplots(5, 1, figsize=(9, 11), sharex=True)

    def mark(ax, a):
        if a is not None:
            ax.axvline(cyc[a], color="red", ls="--", lw=1)
            ax.text(cyc[a], ax.get_ylim()[1], f" alarm @ {cyc[a]} (lead {L - cyc[a]})", color="red", va="top", fontsize=8)

    axs[0].plot(c_all, x_all, ".-", ms=2, lw=.6); axs[0].axhline(3, color="k", lw=.8); axs[0].axhline(0, color="gray", lw=.6)
    axs[0].axvspan(c_all[0], M, color="green", alpha=.08)
    axs[0].set_title(f"Engine {unit} (life {L}): Individuals chart of health index (UCL = 3 sigma), green = Phase I")
    mark(axs[0], methods["Shewhart I (3 sigma)"](x))
    axs[1].plot(c_all[1:], np.abs(np.diff(x_all)), ".-", ms=2, lw=.6)
    axs[1].axhline(D4_N2 * D2_N2, color="k", lw=.8); axs[1].set_title("Moving range chart (UCL = D4 x MR-bar)")
    nb = len(x) // N_SUB
    axs[2].plot(cyc[N_SUB - 1: nb * N_SUB: N_SUB], x[: nb * N_SUB].reshape(nb, N_SUB).mean(1), "o-", ms=3, lw=.8)
    axs[2].axhline(UCL_XBAR["HI"], color="k", lw=.8); axs[2].set_title(f"Xbar chart, n = {N_SUB} consecutive cycles (UCL = A2 x R-bar)")
    mark(axs[2], methods["Xbar n=5"](x))
    axs[3].plot(cyc, cusum(x), lw=1); axs[3].axhline(5, color="k", lw=.8); axs[3].set_ylim(0, 40)
    axs[3].set_title("Upper CUSUM (k = 0.5, h = 5)"); mark(axs[3], methods["CUSUM k=0.5 h=5"](x))
    z, sd = ewma(x, 0.2)
    axs[4].plot(cyc, z, lw=1, label="EWMA"); axs[4].plot(cyc, 3 * sd, "k", lw=.8, label="warning (L = 3)")
    axs[4].axhline(ACTION, color="purple", lw=.8, ls="-.", label=f"action ({ACTION:.2f} sigma)")
    axs[4].set_title("EWMA (lambda = 0.2) with two-level limits"); axs[4].legend(fontsize=7, loc="upper left")
    mark(axs[4], methods["EWMA lambda=0.2 L=3"](x)); axs[4].set_xlabel("cycle")
    for ax in axs:
        ax.axvline(L, color="black", lw=1.5)
    fig.tight_layout(); fig.savefig(FIG / f"fig2_example_engine_{unit}_charts.png"); plt.close(fig)


for unit in EXAMPLE_UNITS:
    example_charts(unit)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.3]})
hi = res[res.stat == "HI"]
short = [m.replace(" ", "\n", 1) for m in METHOD_NAMES]
axs[0].boxplot([hi[hi.method == m]["lead"].dropna() for m in METHOD_NAMES], tick_labels=short)
axs[0].set_ylabel("lead time = failure - first alarm (cycles)"); axs[0].set_title("Health index: lead time by chart (100 train engines)")
piv = summary.pivot(index="stat", columns="method", values="median_lead").loc[STATS, METHOD_NAMES]
im = axs[1].imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
axs[1].set_xticks(range(len(METHOD_NAMES)), short, fontsize=7)
axs[1].set_yticks(range(len(STATS)), [f"{s} {SENSOR_NAMES.get(s, 'combined')[:18]}" for s in STATS], fontsize=7)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        axs[1].text(j, i, f"{piv.iat[i, j]:.0f}", ha="center", va="center", color="w", fontsize=7)
axs[1].set_title("Median lead time (cycles) by sensor and chart"); fig.colorbar(im, ax=axs[1])
fig.tight_layout(); fig.savefig(FIG / "fig3_leadtime_comparison.png"); plt.close(fig)

t = test_rate[test_rate.stat == "HI"].set_index("method")[LABELS]
counts = fleet["true_rul_at_end"].pipe(pd.cut, bins=BINS, labels=LABELS).value_counts().reindex(LABELS)
fig, ax = plt.subplots(figsize=(8, 4))
for i, m in enumerate(METHOD_NAMES):
    ax.bar(np.arange(len(LABELS)) + (i - 2) * 0.15, t.loc[m].to_numpy(), 0.15, label=m)
ax.set_xticks(range(len(LABELS)), [f"{lab}\n(n={counts[lab]})" for lab in LABELS])
ax.set_xlabel("true remaining life at end of test record (cycles)"); ax.set_ylabel("share of engines already alarmed")
ax.set_title("Test set (100 engines): early-warning alarms vs true RUL"); ax.legend(fontsize=7); ax.set_ylim(0, 1.05)
fig.tight_layout(); fig.savefig(FIG / "fig4_test_validation.png"); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
v = p1["HI"].to_numpy()
axs[0].hist(v, bins=40, density=True, alpha=.7); xx = np.linspace(-4, 4, 200)
axs[0].plot(xx, stats.norm.pdf(xx, 0, v.std())); axs[0].set_title("Phase I health index deviations")
stats.probplot(v, dist="norm", plot=axs[1]); axs[1].set_title("Normal probability plot (Phase I)")
axs[2].hist(life, bins=20, density=True, alpha=.7); tt = np.linspace(100, 400, 300)
axs[2].plot(tt, stats.weibull_min.pdf(tt, shape, 0, scale)); axs[2].axvline(b10, color="r", ls="--")
axs[2].set_title(f"Engine life: Weibull beta={shape:.1f}, eta={scale:.0f}, B10={b10:.0f}"); axs[2].set_xlabel("cycles to failure")
fig.tight_layout(); fig.savefig(FIG / "fig5_phase1_and_life.png"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].plot(sweep.threshold_sigma, sweep.median_lead, label="median lead")
axs[0].plot(sweep.threshold_sigma, sweep.p10_lead, label="10th percentile lead")
axs[0].plot(sweep.threshold_sigma, sweep.min_lead, label="min lead"); axs[0].axhline(SAFETY, color="gray", ls=":")
axs[0].axvline(ACTION, color="r", ls="--", label=f"action limit = {ACTION:.2f} sigma")
axs[0].set_xlabel("EWMA (lambda = 0.2) threshold on health index (sigma units)"); axs[0].set_ylabel("cycles before failure (train)")
axs[0].set_title("Choosing the action limit (train)"); axs[0].legend(fontsize=7)
axs[1].bar(range(10), hi_by_decile.to_numpy())
axs[1].set_xticks(range(10), [f"{i * 10}-{i * 10 + 10}%" for i in range(10)], rotation=45, fontsize=7)
axs[1].set_title("Fleet mean health index by share of life used"); axs[1].set_ylabel("sigma units vs Phase I")
fig.tight_layout(); fig.savefig(FIG / "fig6_action_limit_and_drift.png"); plt.close(fig)

# ------------------------------------------------------------------- tables
screen.to_csv(TAB / "sensor_screening.csv", index=False)
phase1.to_csv(TAB / "phase1_diagnostics.csv")
res.to_csv(TAB / "train_alarms_per_engine.csv", index=False)
summary.to_csv(TAB / "train_leadtime_summary.csv", index=False)
sweep.round(2).to_csv(TAB / "action_threshold_sweep.csv", index=False)
test_rate.to_csv(TAB / "test_alarm_rate_by_true_rul.csv", index=False)
fleet.to_csv(TAB / "test_two_level_alarms.csv", index=False)

key = dict(
    phase1_cycles=M, sensors_used=SENSORS, sensor_direction=direction,
    hi_sigma_from_mr=round(SIG_HI, 4),
    train_engines=int(len(life)), life_min=int(life.min()), life_median=float(life.median()), life_max=int(life.max()),
    simulated_arl0_one_sided=ARL0,
    hi_mean_by_life_decile=[round(v, 2) for v in hi_by_decile],
    share_engines_rising_in_first_half=float(np.mean(np.array(slope_first_half) > 0)),
    action_limit_sigma=ACTION, action_limit_as_minitab_L=round(ACTION_L_MINITAB, 2),
    train_action_median_lead=float(sweep.loc[sweep.threshold_sigma == ACTION, "median_lead"].iloc[0]),
    test_action=dict(
        engines_alarmed=int(act.sum()),
        true_lead_min=float(fleet["action_true_lead"].min()),
        true_lead_median=float(fleet["action_true_lead"].median()),
        rul_le_20_caught=f"{int(((fleet.true_rul_at_end <= 20) & act).sum())}/{int((fleet.true_rul_at_end <= 20).sum())}",
        rul_gt_125_alarmed=f"{int(((fleet.true_rul_at_end > 125) & act).sum())}/{int((fleet.true_rul_at_end > 125).sum())}",
        rul_gt_100_alarmed=f"{int(((fleet.true_rul_at_end > 100) & act).sum())}/{int((fleet.true_rul_at_end > 100).sum())}",
        classification=classification),
    weibull=dict(shape_beta=round(shape, 2), scale_eta=round(scale, 1), B10=round(b10, 1)),
)
(OUT / "key_results.json").write_text(json.dumps(key, indent=1))

# ------------------------------------------------------- team handoff workbook
mu0_cols = {s: f"{s}_phase1_mean" for s in SENSORS}
params = pd.DataFrame({"sensor": SENSORS, "name": [SENSOR_NAMES[s] for s in SENSORS],
                       "direction": [direction[s] for s in SENSORS], "sigma0_fleet": [sigma0[s] for s in SENSORS]})
params.loc[len(params)] = ["HI", "health index = mean of 10 signed z / sigma_HI", 1.0, SIG_HI]
train_hi = ztr[["unit", "cycle"] + SENSORS + ["HI"]].merge(train[["unit", "cycle", "rul"]], on=["unit", "cycle"])
test_hi = zte[["unit", "cycle"] + SENSORS + ["HI"]]
life_tab = pd.DataFrame({"unit": life.index, "failure_cycle": life.to_numpy()})
with pd.ExcelWriter(HAND / "cmapss_fd001_health_index.xlsx") as xw:
    pd.DataFrame({"sheet": ["README", "parameters", "sensor_screening", "train_HI", "test_HI",
                            "train_phase1_means", "test_phase1_means", "engine_life", "test_fleet"],
                  "content": ["this list",
                              "sign, fleet sigma per sensor, and sigma used to scale the health index",
                              "why each of the 21 sensors was kept or dropped",
                              "signed z-scores per sensor and HI for every train cycle (rul = cycles left)",
                              "same for test, using train sigma and signs, each engine's own Phase I mean",
                              "each train engine's mean over cycles 1-30 (raw units)",
                              "each test engine's mean over cycles 1-30 (raw units)",
                              "failure cycle of the 100 train engines (Weibull input)",
                              "test engines: true RUL, warning and action alarm cycles, true lead times"]}
                 ).to_excel(xw, sheet_name="README", index=False)
    params.to_excel(xw, sheet_name="parameters", index=False)
    screen.to_excel(xw, sheet_name="sensor_screening", index=False)
    train_hi.round(4).to_excel(xw, sheet_name="train_HI", index=False)
    test_hi.round(4).to_excel(xw, sheet_name="test_HI", index=False)
    mu0_train.rename(columns=mu0_cols).round(4).to_excel(xw, sheet_name="train_phase1_means")
    mu0_test.rename(columns=mu0_cols).round(4).to_excel(xw, sheet_name="test_phase1_means")
    life_tab.to_excel(xw, sheet_name="engine_life", index=False)
    fleet.to_excel(xw, sheet_name="test_fleet", index=False)

print(json.dumps(key, indent=1))
print(summary[summary.stat.isin(["HI", "s11"])].to_string(index=False))
