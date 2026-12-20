# Sensitivity of the threshold to the alert review cost (validation slice)

Deployed threshold: **0.16** (chosen at the configured review cost). Cost rule as in Bahnsen et al. (2013): missed fraud = transaction amount; every alert = fixed review cost.

| Review cost (€) | Threshold | Recall | Precision | Alerts | Missed fraud (€) | Reviews (€) | Total (€) | Total if threshold kept (€) | Extra cost of keeping (€) |
|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 0.16 | 0.879 | 0.617 | 141 | 4,773 | 141 | 4,914 | 4,914 | 0 |
| 2.50 | 0.16 | 0.879 | 0.617 | 141 | 4,773 | 352 | 5,125 | 5,125 | 0 |
| 5.00 | 0.16 | 0.879 | 0.617 | 141 | 4,773 | 705 | 5,478 | 5,478 | 0 |
