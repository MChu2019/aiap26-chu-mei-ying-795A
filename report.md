# Sinar Bakery: first-draft forecast report

This report uses plain language. The four-week holdout has no sales results, so it is impossible to know its exact forecast accuracy or exact waste and lost-sales cost yet. The numbers below are estimates from recent past periods, not facts about the future.

## 1. Forecast metric

**Metric: WAPE (weighted absolute percentage error).** For each scored row, compare the forecast with recorded pieces sold. Add up all the absolute differences, then divide by all recorded pieces sold:

`WAPE = sum(abs(predicted_demand - units_sold)) / sum(units_sold)`

I calculate this only on validation rows that did not sell all the dough delivered. On a sold-out day, the till cannot tell us how many more people wanted buns, so sales are too small to be a fair answer key.

**Why it suits the kitchen:** WAPE tells us how far the forecast is off compared with the amount the outlets normally sell. It is easy to explain and gives more weight to busy outlets and items, which matter more to the kitchen's total flour and filling plan. The separate tray recommendation uses the bakery's under-order and leftover costs; WAPE itself does not represent those costs.

**My estimate of its value over the four weeks in `holdout`: 16.1% WAPE.** This is a rough estimate from three recent, time-ordered four-week checks using a simple outlet/item/weekday history benchmark. It is not a score measured on holdout sales, and it is not yet a measured score for the Gradient Boosting model in `src/pipeline.py`.

## 2. Mismatch cost

**Estimated total mismatch cost for four weeks, all outlets and items: SGD 167,200.** This is a rough projection from the average cost in three recent four-week checks, applying the stated loss: each missed piece costs its margin (price minus cost), and each leftover piece costs its unit cost.

The estimate compares recommendations with recorded sales. On sold-out days, recorded sales may be lower than actual demand. That can make the apparent leftover cost too high or missed-customer cost too low, so SGD 167,200 is a planning estimate with meaningful uncertainty, not a bill or a guaranteed ceiling.

## 3. Data problems

- **Some sales records exceed the morning delivery.** There are 30 rows where `units_sold` is greater than `trays_received × 12`. All 30 were typed in by hand (`keyed_in = 1`). With no carryover dough described, those values cannot both be right. The pipeline excludes them from its usable training targets because they are not below delivered capacity.
- **Hand-entered records deserve extra care.** There are 600 hand-entered sales rows in total (about 0.14% of sales). The database does not tell us which are accurate; the 30 impossible rows show that some manual records can be wrong.
- **Some zero-sales rows look like outlet closures.** There are 840 rows with zero trays and zero sales. They form 28 complete outlet-days across all 30 items: O11 for seven days and O29 for 21 days. These look more like closures than 840 separate cases of no customer demand. The brief allows occasional closures, but the database has no closure flag to confirm the reason.
- **Demand is hidden on sold-out days.** There are 137,354 rows exactly at the delivery limit, plus the 30 impossible hand-entered rows above. For the exact-limit rows, true demand may have been higher than recorded sales. The till has no count of customers who were turned away.
- **Duplicate records are not a problem in this file.** I checked both repeated full rows and repeated date/outlet/item keys. There are none in `sales` or `holdout`. The pipeline now drops only fully identical repeats if they appear later, and stops if one date/outlet/item has conflicting values.

## 4. How I got my estimates

I read the supplied SQLite database. It contains 436,800 sales rows from 1 Sep 2025 through 30 Aug 2026 and 33,600 holdout rows from 31 Aug through 27 Sep 2026. The holdout is 28 days for 40 outlets and 30 items.

For a simple check, I took three non-overlapping four-week periods near the end of the sales history. In each check, I used only earlier dates to learn a typical amount for the same outlet, item, and weekday. I ignored rows that sold all the delivered dough when measuring WAPE, because their true demand is unknown. The three WAPE results were 16.5%, 15.9%, and 15.9% (average 16.1%). The close results suggest this simple benchmark was fairly steady across these three periods, though three periods are not enough to prove future performance.

For mismatch cost, I turned the learned demand level into a tray recommendation using the item's price and cost, rounded up to trays of 12, and charged the stated costs for recorded shortages and leftovers. The three four-week proxy costs were about SGD 168,349, SGD 165,381, and SGD 167,871. Their average is about SGD 167,200.

These are benchmark-based estimates, not exact holdout scores, because holdout has no sales labels. The updated pipeline notebook has since been run in the local Anaconda environment and wrote 33,600 forecast rows; its rolling validation also reports recent-period mismatch costs. The WAPE estimate above still comes from the simple weekday benchmark, not the final model, so it should be replaced after adding WAPE to the final model backtest. The cost estimate is especially uncertain because sold-out days hide some demand. No method can measure true holdout accuracy until those sales are available.

## 5. How AI tools are used

I used an AI assistant to help inspect the data, write the exploratory and pipeline notebooks, draft the Python forecasting code and shell runner, and write this report. I provided the bakery scenario, the required output format, and later the SQLite database.

I asked the assistant to review whether the notebooks used information that would only be known after the Sunday-night ordering decision. It revised the notes to explain, in plain language, that dates, holidays, planned promotions, outlet, and item are known ahead of time, while future sales, deliveries, and sell-out results are not valid future clues.

I then asked it to check for duplicate rows and whether the time split should be stratified. It checked the database and found no duplicate date/outlet/item keys. It added a guard to the pipeline: identical repeated rows are removed, while conflicting duplicate keys cause a clear error. It also explained that this is a number forecast, not a classification problem, so classification stratification is not suitable; later weeks should be held out in order instead of shuffling dates.

I asked for the notebook comments and explanations to be rewritten in ELI5 style. The notebooks now explain the data checks, sold-out days, validation periods, and limits using simpler wording. I also asked the assistant to prepare `report.md` with the forecast metric, mismatch-cost estimate, data issues, estimate method, and AI-use description.

After I raised concerns about sold-out days, per-bun costs, and recent sales patterns, the assistant changed the training approach: sold-out rows now remain as lower-bound clues with a cautious tail estimate; each item/outlet row uses its own price and cost to set its order level; and recent sales features are built only from earlier dates. It also clarified that run.sh is the production CSV runner, while the notebooks are separate exploration and explanation files.

The assistant did not invent the database figures: row counts, duplicates, hand-entered records, capacity violations, and validation benchmark values were calculated from the provided database. The model-running limitation is stated above. The AI-generated code and estimates should still be reviewed and run in the intended environment before they are treated as final business results.
