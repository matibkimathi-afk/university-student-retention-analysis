# Findings: Student Withdrawal Analysis

Population: 4,829 continuing and withdrawn students (2021–2024 cohorts, graduates excluded).
Overall withdrawal rate: **29.4%**.

## Key findings

1. **Unpaid fees are a major warning sign.** Students who paid under half their fees withdrew at 53.5%, against 20.6% for those who paid 90% or more. Each extra 10 percentage points of fees paid cuts the odds of withdrawal by 28%.
2. **Academic performance matters independently.** Each 10-point rise in average mark cuts the odds of withdrawal by 52%, even after controlling for fees.
3. **ODEL students are most at risk.** ODEL withdrawal is 41.4% vs 25.1% for full-time; adjusted odds are 1.9x higher.
4. **Campus gap:** Nakuru has the highest rate (31.2%) and Mombasa the lowest (26.8%). After adjusting for student mix, no campus differs significantly from Thika — the gap is explained by who enrols, not the campus itself.

## Recommendations

1. Build an early-warning flag: fees paid < 50% **or** average mark < 50 after first semester.
2. Offer structured fee payment plans and link at-risk students to bursary/HELB support.
3. Add ODEL-specific support: tutor check-ins and online learning analytics.
4. Track the withdrawal rate per campus and mode monthly on the MIS dashboard.

## Tables

### Withdrawal by campus

| campus   |   students |   withdrawal_rate |
|:---------|-----------:|------------------:|
| Nakuru   |    570.000 |             0.312 |
| Thika    |   1444.000 |             0.298 |
| Nairobi  |   1193.000 |             0.295 |
| Meru     |    509.000 |             0.293 |
| Eldoret  |    535.000 |             0.288 |
| Mombasa  |    578.000 |             0.268 |

### Withdrawal by study mode

| study_mode   |   students |   withdrawal_rate |
|:-------------|-----------:|------------------:|
| ODEL         |    765.000 |             0.414 |
| Part-time    |   1189.000 |             0.319 |
| Full-time    |   2875.000 |             0.251 |

### Logistic regression (odds ratios)

|                                   |   odds_ratio |   ci_low |   ci_high |   p_value |
|:----------------------------------|-------------:|---------:|----------:|----------:|
| Mode: ODEL                        |        1.860 |    1.551 |     2.229 |     0.000 |
| Mode: Part-time                   |        1.484 |    1.263 |     1.744 |     0.000 |
| Gender: M                         |        0.941 |    0.821 |     1.079 |     0.387 |
| Gender: Unknown                   |        1.074 |    0.626 |     1.840 |     0.796 |
| Sponsorship: Self-sponsored       |        0.887 |    0.765 |     1.028 |     0.110 |
| Campus: Eldoret                   |        1.066 |    0.839 |     1.355 |     0.599 |
| Campus: Meru                      |        0.997 |    0.782 |     1.272 |     0.983 |
| Campus: Mombasa                   |        0.889 |    0.703 |     1.124 |     0.326 |
| Campus: Nairobi                   |        0.926 |    0.771 |     1.113 |     0.415 |
| Campus: Nakuru                    |        1.150 |    0.916 |     1.446 |     0.229 |
| Average mark (+10 points)         |        0.482 |    0.450 |     0.517 |     0.000 |
| Fees paid (+10 percentage points) |        0.719 |    0.688 |     0.751 |     0.000 |
| Age at entry (+1 year)            |        1.020 |    1.001 |     1.040 |     0.037 |

Model: n = 4,829, pseudo R² = 0.137
