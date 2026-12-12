# Before You Query

[Open the acquisition replay](https://harsh23kashyap.github.io/before-you-query/).

A held-out digit study of strict feature-acquisition budgets around the released P/Q architecture from Kachuee et al., *Opportunistic Learning*, ICLR2019, https://arxiv.org/abs/1901.00243v2 . Read [FINDINGS.md](FINDINGS.md) and the [registered protocol](study/PROTOCOL.md).

At the registered primary unequal-cost budget8, the affordability filter makes897/1800correct predictions versus905/1800for reject-and-stop:−0.44percentage points. Both keep the cap. The post-acquisition check overspends in262/1800evaluations, so its accuracy is not a fair strict-budget comparison. The primary result is negative for an accuracy improvement.

The application includes all360held-out samples,5seeds,4policies,2cost schedules and5budgets. It replays saved pooled-feature observations, probabilities and actual query orders, compares final outcomes and aggregate curves, and exports a complete review. Each query reveals one2x2block mean, not four original pixels. No browser model inference is claimed.

## Reproduce and verify

Python3.11.14 and pinned packages in requirements.txt were used.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python study/check_seals.py
.venv/bin/python study/check_results.py
.venv/bin/python study/check_summary.py
.venv/bin/python study/check_site.py
node study/check_site.mjs
.venv/bin/python study/replay.py
python -m http.server 4464 --directory website
```

The checkpoint-based replay exactly reproduced all saved states and trajectories on the recorded local environment. Cross-platform floating-point/RNG byte identity and full retraining byte identity are not claimed. CI validates the sealed recorded evidence, decisions, summaries and browser projection without claiming a new cross-platform model reproduction. To run a new full training experiment, supply a new output directory to study/runner.py; it refuses to overwrite a result directory. Never replace the first outputs.

## Scope and attribution

This is an offline masked-minibatch adaptation with16pooled features, not the original online replay method or the paper's MNIST/LTRC/diabetes benchmark. Costs are authored acquisition units. Fixed seeds, small random split and unavailable writer IDs limit external validity. The original source class and reward bodies are unmodified; the source's expanded-tensor masking deprecation warning is retained. The initial summary's cost-validity-label correction is documented and preserved.

Original harness/application: MIT. The vendored source retains Mohammad Kachuee2019MIT notice at vendor/LICENSE, pinned04edd60cdfc56a6490bfa7634f7bb2282c6d6035 from https://github.com/mkachuee/Opportunistic . Dataset:Alpaydin and Kaynak1998,UCI digits,DOI10.24432/C50P49,CC BY4.0; see DATA_LICENSE.md. Public Sans retains its OFL/source notice. Paper PDF, private QA and extracted reading sources are excluded.

## Browser verification limits

Selected native checks cover policy/control/sample/seed/budget/cost changes, post-hoc fix/loss/overspend examples, finite replay, notes/Cancel/Apply/undo/persistence/export, phone150%text and tablet layouts, missing-file recovery. Automated accessibility checks do not establish spoken screen-reader, OS reduced-motion, browser200%zoom, print or full SVG/state contrast compliance. Publication artifact and hosted byte checks are recorded separately.
