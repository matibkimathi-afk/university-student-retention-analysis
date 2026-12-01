"""Analyse student withdrawal: trends, performance gaps and drivers.

Reads data/processed/student_master.csv, writes figures/ and reports/findings.md.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
FIG, REPORTS = ROOT / "figures", ROOT / "reports"
BLUE, GREY, RED = "#2E75B6", "#BFBFBF", "#C0504D"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})


def rate_table(df, by):
    t = df.groupby(by).agg(students=("withdrawn", "size"), withdrawal_rate=("withdrawn", "mean"))
    return t.sort_values("withdrawal_rate", ascending=False)


def hbar(t, title, fname, overall):
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(t) + 1.2))
    t = t.sort_values("withdrawal_rate")
    colors = [RED if r > overall * 1.15 else BLUE for r in t["withdrawal_rate"]]
    ax.barh(t.index.astype(str), t["withdrawal_rate"] * 100, color=colors)
    ax.axvline(overall * 100, color="black", ls="--", lw=1)
    ax.text(overall * 100, len(t) - 0.4, f" University avg {overall:.0%}", fontsize=8, va="bottom")
    for i, v in enumerate(t["withdrawal_rate"]):
        ax.text(v * 100 + 0.4, i, f"{v:.0%}", va="center", fontsize=8)
    ax.set_xlabel("Withdrawal rate (%)")
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "processed" / "student_master.csv")
    df = df[df["status"] != "Graduated"].copy()  # retention among students still in the pipeline
    df = df.dropna(subset=["avg_mark", "fee_clearance_ratio"])
    overall = df["withdrawn"].mean()

    by_campus = rate_table(df, "campus")
    by_mode = rate_table(df, "study_mode")
    by_school = rate_table(df, "school")
    df["fee_band"] = pd.cut(df["fee_clearance_ratio"], [0, .5, .75, .9, 1.0001],
                            labels=["<50%", "50–75%", "75–90%", "90–100%"], include_lowest=True)
    by_fee = df.groupby("fee_band", observed=True)["withdrawn"].agg(["size", "mean"])
    df["mark_band"] = pd.cut(df["avg_mark"], [0, 50, 60, 70, 101], labels=["<50", "50–59", "60–69", "70+"])
    by_mark = df.groupby("mark_band", observed=True)["withdrawn"].agg(["size", "mean"])

    hbar(by_campus, "Withdrawal rate by campus", "withdrawal_by_campus.png", overall)
    hbar(by_mode, "Withdrawal rate by study mode", "withdrawal_by_mode.png", overall)
    hbar(by_school, "Withdrawal rate by school", "withdrawal_by_school.png", overall)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, tbl, xl in [(axes[0], by_fee, "Share of fees paid"), (axes[1], by_mark, "Average mark")]:
        ax.bar(tbl.index.astype(str), tbl["mean"] * 100, color=BLUE)
        for i, v in enumerate(tbl["mean"]):
            ax.text(i, v * 100 + 1, f"{v:.0%}", ha="center", fontsize=8)
        ax.set_xlabel(xl)
    axes[0].set_ylabel("Withdrawal rate (%)")
    fig.suptitle("Fee clearance and academic performance are the strongest warning signs",
                 x=0.02, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "withdrawal_by_fees_and_marks.png", dpi=150)
    plt.close(fig)

    # Logistic regression: drivers of withdrawal, adjusted for each other
    model = smf.logit(
        "withdrawn ~ I((avg_mark - 60)/10) + I(fee_clearance_ratio*10) + C(study_mode, Treatment('Full-time'))"
        " + I(age_at_entry - 21) + C(gender) + C(sponsorship) + C(campus, Treatment('Thika'))",
        data=df).fit(disp=False)
    or_tbl = pd.DataFrame({"odds_ratio": np.exp(model.params), "ci_low": np.exp(model.conf_int()[0]),
                           "ci_high": np.exp(model.conf_int()[1]), "p_value": model.pvalues}).drop("Intercept")
    nice = {
        "I((avg_mark - 60) / 10)": "Average mark (+10 points)",
        "I(fee_clearance_ratio * 10)": "Fees paid (+10 percentage points)",
        "I(age_at_entry - 21)": "Age at entry (+1 year)",
    }
    or_tbl.index = [nice.get(i, i.replace("C(study_mode, Treatment('Full-time'))[T.", "Mode: ")
                             .replace("C(campus, Treatment('Thika'))[T.", "Campus: ")
                             .replace("C(sponsorship)[T.", "Sponsorship: ")
                             .replace("C(gender)[T.", "Gender: ").rstrip("]")) for i in or_tbl.index]
    or_tbl.to_csv(REPORTS / "logistic_regression_odds_ratios.csv", float_format="%.3f")

    sig = or_tbl[or_tbl["p_value"] < 0.05].sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(sig) + 1.3))
    y = np.arange(len(sig))
    ax.errorbar(sig["odds_ratio"], y, xerr=[sig["odds_ratio"] - sig["ci_low"], sig["ci_high"] - sig["odds_ratio"]],
                fmt="o", color=BLUE, ecolor=GREY, capsize=3)
    ax.axvline(1, color="black", lw=1, ls="--")
    ax.set_yticks(y, sig.index)
    ax.set_xscale("log")
    ticks = [0.4, 0.5, 0.75, 1, 1.5, 2, 2.5]
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Odds ratio of withdrawal (log scale, 95% CI)  — right of 1 = higher risk")
    ax.set_title("Significant drivers of withdrawal (logistic regression)", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "withdrawal_drivers_odds_ratios.png", dpi=150)
    plt.close(fig)

    def pct(x):
        return f"{x:.1%}"

    campus_sig = [i for i in or_tbl.index if i.startswith("Campus:") and or_tbl.loc[i, "p_value"] < 0.05]
    campus_sig = pd.Index(campus_sig)
    worst_c, best_c = by_campus.index[0], by_campus.index[-1]
    mark10 = or_tbl.loc["Average mark (+10 points)", "odds_ratio"]
    fee10 = or_tbl.loc["Fees paid (+10 percentage points)", "odds_ratio"]
    odel = or_tbl.loc["Mode: ODEL", "odds_ratio"]
    lines = [
        "# Findings: Student Withdrawal Analysis", "",
        f"Population: {len(df):,} continuing and withdrawn students (2021–2024 cohorts, graduates excluded).",
        f"Overall withdrawal rate: **{pct(overall)}**.", "",
        "## Key findings", "",
        f"1. **Unpaid fees are a major warning sign.** Students who paid under half their fees withdrew at "
        f"{pct(by_fee['mean'].iloc[0])}, against {pct(by_fee['mean'].iloc[-1])} for those who paid 90% or more. "
        f"Each extra 10 percentage points of fees paid cuts the odds of withdrawal by {1 - fee10:.0%}.",
        f"2. **Academic performance matters independently.** Each 10-point rise in average mark cuts the odds of "
        f"withdrawal by {1 - mark10:.0%}, even after controlling for fees.",
        f"3. **ODEL students are most at risk.** ODEL withdrawal is {pct(by_mode.loc['ODEL', 'withdrawal_rate'])} vs "
        f"{pct(by_mode.loc['Full-time', 'withdrawal_rate'])} for full-time; adjusted odds are {odel:.1f}x higher.",
        f"4. **Campus gap:** {worst_c} has the highest rate ({pct(by_campus.iloc[0]['withdrawal_rate'])}) and "
        f"{best_c} the lowest ({pct(by_campus.iloc[-1]['withdrawal_rate'])}). "
        + ("After adjusting for student mix, no campus differs significantly from Thika — the gap is explained by who "
           "enrols, not the campus itself." if campus_sig.empty else
           f"After adjusting for student mix, these campuses still differ significantly from Thika: {', '.join(campus_sig)}."),
        "", "## Recommendations", "",
        "1. Build an early-warning flag: fees paid < 50% **or** average mark < 50 after first semester.",
        "2. Offer structured fee payment plans and link at-risk students to bursary/HELB support.",
        "3. Add ODEL-specific support: tutor check-ins and online learning analytics.",
        "4. Track the withdrawal rate per campus and mode monthly on the MIS dashboard.",
        "", "## Tables", "", "### Withdrawal by campus", "", by_campus.to_markdown(floatfmt=".3f"),
        "", "### Withdrawal by study mode", "", by_mode.to_markdown(floatfmt=".3f"),
        "", "### Logistic regression (odds ratios)", "", or_tbl.to_markdown(floatfmt=".3f"),
        "", f"Model: n = {int(model.nobs):,}, pseudo R² = {model.prsquared:.3f}", "",
    ]
    (REPORTS / "findings.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
