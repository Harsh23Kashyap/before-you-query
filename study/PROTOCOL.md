# Prospective protocol: Spend Before You Query

Question: can an affordability filter enforce a strict per-sample acquisition cap while preserving useful predictions, compared with post-acquisition stopping and a strict reject-and-stop control? Register before training, model evaluation and outcome inspection.

## Source and fidelity

Kachuee et al., Opportunistic Learning: Budgeted Cost-Sensitive Learning from Data Streams, ICLR2019, arXiv1901.00243v2. Full12page paper and868line demo notebook read. Pinned source04edd60cdfc56a6490bfa7634f7bb2282c6d6035, MIT. Vendor exactly the DPQN class and calc_reward function bodies, unmodified, with required imports and license. The paper Algorithm1 pays for a query before checking totalcost>=B. The released notebook collects full acquisition trajectories and does not itself expose that hard budget. We implement that pseudocode stopping rule as a named control; do not claim a demonstrated bug in its notebook or the paper's measured curves.

This is a bounded adaptation: 16 pooled digit features, original P/Q class with [32,16] hidden widths, batch supervised masked P training and one-step Q regression, gamma0. It is not the original online stream/replay experiment, nor MNIST/LTRC/NHANES reproduction. No medical data or claims. No outcome-driven tuning or new seeds after viewing results.

## Data and split

Use all1797 sklearn1.5.2 load_digits samples (UCI Optical Recognition of Handwritten Digits, DOI10.24432/C50P49, CC BY4.0). Treat the bundled original test data as a new small benchmark, not the original official train/test evaluation. Stratified split random_state20261212:20%test, then25%ofremaining validation, leaving60%train. Do not use validation for tuning in this fixed run. Pool nonoverlapping2x2 cells of each8x8 input to16mean features, row-major. Normalize each feature by training-only mean/std, replacing zero std with1. Save all arrays, raw-data hash, indices and split hash before training. All360 held-out test samples evaluated. Writer identities unavailable: no writer-disjoint claim.

## Training and randomness

CPU, single thread, deterministic PyTorch2.2.2, numpy1.26.4, sklearn1.5.2. Seeds11,23,37,51,71.2000minibatchupdates per seed, batch128, Adam1e-3. Each batch samples training rows with replacement; choose a number0..15 of known features uniformly and a uniformly random subset of that size, then one uniformly random unknown action. NaN marks missing features. P cross-entropy updates for all2000 steps; Q updates only steps1000..1999, targeting source Bayesian-L1 certainty change using32dropout samples before and after acquisition, with no cost division in target and no temporal bootstrap. Source Q output is divided by acquisition cost for selection. Class uses its own unchanged dropout and detached P-to-Q sharing. No target-network or RL replay claim. Preserve model tensors as numeric NPZ, never replace first checkpoints.

Evaluate cached state predictions/Q scores with64 MCdropout draws. Random seed derives deterministically from trainingseed,testsampleID,knownfeaturemask using SHA256; shared contexts use identical outputs across budgets and policies. P certainty mean and mean raw Q scores are evaluated in separate draws under the same context stream. No test labels used by selection. Tie break feature index ascending. Retain per-state probabilities and Q scores; label used only for scoring after predictions.

## Policies and costs

Costs are authored acquisition units, not measured money/latency. Heterogeneous feature j costs1+(j mod4),total40; uniform costs1,total16. Fixed budgets4,8,12,16,20.

Four arms share each trained model:
- postcheck: select best Q/c among unknown, acquire, then stop when accumulatedcost>=B or none remain; may overshoot.
- reject-stop: select same best unknown, stop without acquiring if unaffordable; otherwise acquire, stop at B or no features.
- affordable: maximize Q/c only over unknown affordable features; stop if none affordable.
- cheapest: choose lowest-cost affordable feature, index tie; no learned acquisition ranking.

All arms predict from the final known features with the same source P. Negative control: with integer uniformcost1 and the registered integer budgets, postcheck/reject-stop/affordable must have identical trajectories, predictions and cost for each paired sample/seed/budget. This is checked, not assumed in reporting.

## Endpoints and uncertainty

Primary: heterogeneous B8 affordable-vs-reject-stop paired accuracy delta, budget violations and averagecost. Also show postcheck as an invalid-cost comparator whenever it overspends; do not call its accuracy a fair fixed-budget result. Cheapest is a substantive cost-valid control. Report eachseed, pooled counts, fixes/losses, paired test-sample-cluster bootstrap95%CI (2000draws,seed20261213; each sample cluster contains all5trainingseeds). This describes this small test population under this split, not training-seed or writer/general-domain uncertainty. Secondary: allotherbudget/cost settings, cost/slack/features, accuracy-cost curve. No claim of accuracy improvement unless observed; negative outcomes retained.

Analytical selection/cost fixtures and source-body identity checks must pass before training. Freeze runner and data before scoring. First output/checkpoints sealed before analysis. Fresh checkpoint-based replay must reproduce all held-out trajectories/predictions; full retraining need not be claimed byte-identical. An independent checker verifies datasetsplits, train-only normalization, action legality/no repetitions/admission costs/selector decisions, all final predictions, uniform control and summaries from saved states. Model forward arithmetic rechecked separately against first checkpoints. Retain first failures and deviations.

## Application

A digit acquisition desk will show actual masked inputs, query orders, cost meter, P predictions and strict/postcheck contrasts with all budget violations visible, plus aggregate trade-offs and review export. The app replays recorded results; it is not a medical decision tool or a browser inference claim.
