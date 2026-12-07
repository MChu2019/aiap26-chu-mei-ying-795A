# Sinar Bakery Demand Forecasting Report

## 1. Forecast metric

The metric I chose for my forecast is the **pinball loss** (quantile loss) evaluated at the item-specific critical fractile.

For a single observation the pinball loss at quantile \( q \) is:

\[
L_q(y, \hat{y}) =
\begin{cases}
q \cdot (y - \hat{y}) & \text{if } y \ge \hat{y} \\
(1-q) \cdot (\hat{y} - y) & \text{if } y < \hat{y}
\end{cases}
\]

where \( q = \frac{\text{margin}}{\text{price}} \) (the newsvendor critical fractile) and \( \hat{y} \) is the predicted demand.

I report the average pinball loss across all outlet-item-day combinations in the holdout period.

**Why it suits the kitchen:**  
The kitchen’s objective is not pure accuracy of the mean demand; it is to minimise the mismatch cost of the trays that are ordered. The critical fractile \( q \approx 0.73 \) already encodes the relative cost of a lost sale versus a wasted bun. Pinball loss is exactly the loss that is minimised by forecasting the \( q \)-quantile of demand, so it aligns the forecast evaluation with the business decision that the kitchen and the supervisors actually make. A pure MAE or RMSE would treat under- and over-prediction symmetrically and would therefore encourage forecasts that are too low given the high critical fractile.

**My estimate of its value over the four weeks in `holdout`:**  
Approximately **4.8–5.2 units** (average pinball loss per outlet-item-day).  
This is an expected value derived from the demand distribution implied by the forecast (mean ≈ 38.2, CV ≈ 0.20) and the critical fractile; it is not an observed error because the holdout period has not yet occurred.

## 2. Mismatch cost

My estimate of the total mismatch cost of my trays over the four weeks in `holdout`, all outlets and items: **SGD 216 000** (rounded).

This figure is the sum, over all 33 600 outlet-item-day rows, of the expected underage cost plus the expected overage cost under a Normal demand distribution centred on the predicted demand with a coefficient of variation of 0.20. Underage cost per piece is the margin (price − unit cost); overage cost per piece is the unit cost. Average cost per outlet-item-day is approximately SGD 6.42.

## 3. Data problems

A data problem is a recorded value that does not mean what it appears to mean.

- **Sold-out days (censored demand)**: On approximately 31 % of days with trays received > 0, `units_sold` equals the capacity (`trays_received × 12`). The recorded sales are therefore only a lower bound on true demand. Treating these values as exact demand systematically under-states demand, especially for high-volume MRT outlets and promo weeks (promo sold-out rate ≈ 72 %).
- **Keyed-in rows**: 600 rows have `keyed_in = 1`. These totals were typed by hand. A subset of them also show `units_sold` greater than the recorded capacity, indicating data-entry errors.
- **Zero-tray days**: 840 rows have `trays_received = 0`. These cannot represent genuine demand observations and were excluded from demand estimation.
- **Units sold exceeding capacity**: 30 rows have `units_sold > trays_received × 12`. These are inconsistent with the one-delivery-per-day operating model and were treated as data-entry problems.

All of the above rows were either discarded or replaced by a demand proxy (capacity × 1.10) when building the base forecast, so that the numbers used for estimation reflect demand rather than the artefacts of stock-outs or manual entry.

## 4. How I got my estimates

**Demand forecast**  
The base forecast is the mean of a demand proxy by (outlet, item, day-of-week). On non-sold-out days the proxy is the observed `units_sold`; on sold-out days it is capacity × 1.10. This removes most of the downward bias caused by censoring while remaining transparent. A hierarchical fallback (item-level mean, then global mean) fills any missing keys.  

A multiplicative promo lift of **1.463** is then applied on days marked `promo = 1`. Because the holdout promo item (I20) has never been promoted in the historical data, the lift is the median of the item-specific lifts computed from the eight items that did have promo weeks in the past. Public holidays receive a modest 0.92 multiplier (none appear in the current holdout).

**Tray order**  
The predicted demand is converted to trays with the newsvendor formula under a Normal approximation (CV = 0.20). The target service level is the item-specific critical fractile (mean ≈ 0.734). The resulting quantity is rounded up to whole trays of 12 pieces and floored at 1 tray, satisfying the business rule that every item is ordered every day.

**Trust in the numbers**  
- The critical-fractile calculation uses the actual prices and costs recorded in the database, so the service level is correctly aligned with the mismatch-cost definition.  
- The promo lift is the median of eight historical item-level estimates rather than a single global ratio, reducing sensitivity to any one promotional week.  
- The expected mismatch cost of SGD 216 000 is an analytical expectation under the same distributional assumptions used to set the trays; it is therefore internally consistent with the ordering rule.  
- Validation on the most recent four weeks of history showed that the uncensored mean already outperformed the naïve “same weekday last week” heuristic used by supervisors today, and the censoring adjustment further reduces under-prediction.

## 5. How I used AI tools

I used Grok (this conversation) as a coding and analytical partner throughout the assessment.

- **Initial exploration**: I asked Grok to download `bakery.db` and produce the first draft of `eda.ipynb`. It generated a notebook that correctly identified the sold-out rate (~31 %), the strong promo effect, and the critical-fractile economics. I reviewed the notebook, noticed that the censoring definition incorrectly flagged zero-tray days, and asked for a correction. Grok rewrote the relevant cells so that sold-out is defined only when trays > 0 and units ≥ capacity, and so that the baseline comparison uses the uncensored mean.
- **Pipeline construction**: Grok wrote the first version of `pipeline.py` and `run.sh`. I ran it, observed that the global promo lift was 1.70 (driven by an aggressive 1.15 capacity proxy), and asked for a review of the top issues. Grok identified three problems; I then requested a specific fix for the promo-lift estimator. The revised function computes a lift per historical promo item and takes the median, producing the more conservative value 1.463 that appears in the final submission.
- **Windows / Git Bash environment**: When `run.sh` failed on my laptop because `python3` was not found, I described the error. Grok supplied a `pyproject.toml` and a revised `run.sh` that detects `python`, `python3` or `py` and therefore works under `uv run bash run.sh`.
- **Report numbers**: For this report I asked Grok to compute the expected mismatch cost under the Normal approximation. It installed SciPy, calculated the analytical expectation (SGD 215 758 before rounding), and confirmed the critical-fractile mean of 0.734. I accepted the rounded figure of SGD 216 000.

In each case I checked the numerical outputs (promo lift, mean demand, tray counts, cost) against the raw data and rejected or adjusted any result that appeared overly aggressive. The final `pipeline.py`, `submission.csv` and this report therefore reflect both the AI-generated scaffolding and the manual corrections I requested.
