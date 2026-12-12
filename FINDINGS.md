# Before You Query: enforce the cap, then measure the trade-off

This is an actual held-out digit acquisition experiment built around the released P/Q architecture from *Opportunistic Learning: Budgeted Cost-Sensitive Learning from Data Streams* (Kachuee et al., ICLR2019, arXiv1901.00243v2). It adds an explicit affordability filter and compares it with two stopping rules and a cheapest-feature control. The registered primary comparison does **not** show an accuracy improvement.

## Primary result: heterogeneous costs, budget8

Five fixed training seeds ×360 held-out digits =1800 paired evaluations per arm.

| Policy | Correct | Accuracy | Budget violations | Mean acquisition cost |
|---|---:|---:|---:|---:|
|Post-acquisition check|909/1800|50.50%|262/1800|8.1461|
|Reject unaffordable top query and stop|905/1800|50.28%|0/1800|7.8511|
|Best affordable query|897/1800|49.83%|0/1800|8.0000|
|Cheapest affordable feature|813/1800|45.17%|0/1800|8.0000|

The affordability filter versus reject-and-stop has **3 fixes and11 losses**, an accuracy difference of **−0.4444 percentage points**. The registered paired test-sample-cluster bootstrap95%interval is **[−0.8889,−0.1111]pp**. Clusters contain the five fixed-seed results for each test sample; this interval does not represent training-seed, writer or cross-domain uncertainty.

The filter removes the postcheck overspending, but reject-and-stop also has zero violations and slightly better primary accuracy. Its higher cost use does not itself establish better decisions. Against the cheapest-feature control, the filter has276fixes/192losses (+4.6667pp); that secondary contrast does not overturn the stronger primary control. The postcheck accuracy is not a fair strict-budget8 comparison because262evaluations overspend (maximum overshoot2units).

## Registered secondary budgets

Heterogeneous authored costs1,2,3,4 repeating over16features, total40. Accuracy shown as percentages; no tuning after seeing these outcomes.

| Budget | Postcheck accuracy / violations | Reject-stop accuracy | Affordable accuracy | Cheapest accuracy |
|---|---|---:|---:|---:|
|4|41.78% /1423|32.72%|33.72%|31.94%|
|8|50.50% /262|50.28%|49.83%|45.17%|
|12|65.06% /1173|56.50%|58.00%|56.06%|
|16|72.06% /1615|69.83%|69.83%|62.22%|
|20|74.17% /1790|72.33%|72.33%|68.00%|

All three strict policies have zero budget violations at every registered budget. With uniform integercost1 and integer budgets, postcheck/reject-stop/affordable have **exactly identical trajectories, costs and predictions** for every sample and seed. This negative control passed. Cost units are authored and are not measured money, runtime or real sensor charges.

## What was actually run

The prospective protocol was committed atf3c5667, with data/runner freezeabb0813 before training. The1797real UCI digits supplied by sklearn were split into1077train/360validation/360test samples using the fixed stratified split. Validation was not used for tuning. Sixteen nonoverlapping2×2pixel means are normalized using training-only statistics. This is a new small benchmark split, not the original UCI writer-separated evaluation or the paper's MNIST experiment.

The source DPQN class and calc_reward function bodies are unmodified, with their MIT license. Own offline masked-minibatch training uses [32,16] hidden widths,2000updates per seed and one-step certainty-change Q regression. It does not reproduce the original online stream/replay/target-network method. Five trained checkpoints,72,000episodes and90,346unique cached states are retained. Context-hashed MCdropout streams make identical partial observations comparable across policies and budgets; selection never reads test labels.

Independent checks cover data splits, train-only normalization, every saved probability/prediction, all query choices, no repeated acquisition, exact costs, hard-cap compliance and the uniform negative control. A fresh checkpoint-based forward replay exactly matches every saved held-out state and trajectory for all five seeds. Full retraining byte identity is not claimed. Forty metric rows,30paired contrasts and the primary interval were independently recomputed from first records.

## Source distinction and limits

Paper Algorithm1 pays for a query before checking totalcost>=B. Our postcheck arm implements that ordering. The released notebook instead records complete acquisition trajectories and cost/accuracy curves; it does not expose a hard-budget API. This study does not claim to find a demonstrated bug in its reported benchmarks. An affordability mask is a practical engineering extension, not a novel active-learning algorithm.

The source confidence method triggers a PyTorch deprecation warning for in-place masking of an expanded view. Its bodies are unchanged and the working version is pinned. The first summary's cost-validity flag incorrectly marked even uniform-cost postcheck comparisons invalid. The first summary is preserved; the corrected flag reads actual recorded costs. No metric, checkpoint, prediction or policy changed. See `study/ANALYSIS_CORRECTION.md`.

No NHANES, medical deployment, YahooLTRC, MNIST or original paper accuracy reproduction was run. The small pooled-digit setup, fixed seeds, authored costs, random split and unavailable writer IDs limit external validity. No claim of improved accuracy follows from enforcing the cap.

Data attribution: E.Alpaydin and C.Kaynak(1998), Optical Recognition of Handwritten Digits, UCI Machine Learning Repository, DOI10.24432/C50P49, CC BY4.0. Pooling, normalization, new split and cost schedules are authored adaptations. Source implementation: Mohammad Kachuee2019, MIT, pinned04edd60cdfc56a6490bfa7634f7bb2282c6d6035.

## Application status

Research and independent validation are complete. Before You Query replays actual masked-feature acquisition, shows predictions and budget overshoot, exposes every registered policy/budget/seed, and exports an evidence-bound review. Publication and hosted verification are recorded separately. The display must distinguish pooled model observations from the original reference image; it must not imply that a queried mean reveals the four underlying pixels. No emails were sent or Gmail used.
