import fs from "node:fs";
import assert from "node:assert/strict";
import {
  arms,
  costs,
  episode,
  atStep,
  ranks,
  exportReview,
} from "../website/engine.mjs";
const root = new URL("../", import.meta.url),
  read = (p) => JSON.parse(fs.readFileSync(new URL(p, root))),
  index = read("website/data/index.json");
let steps = 0,
  episodes = 0;
for (const id of index.test_ids) {
  const b = read(`website/data/cases/${id}.json`);
  for (const seed of [11, 23, 37, 51, 71])
    for (const scenario of ["heterogeneous", "uniform"])
      for (const budget of [4, 8, 12, 16, 20])
        for (const arm of arms) {
          const e = episode(b, seed, scenario, budget, arm);
          for (let k = 0; k <= e.actions.length; k++) {
            const s = atStep(b, seed, scenario, budget, arm, k);
            assert.equal(
              s.mask,
              e.actions.slice(0, k).reduce((m, j) => m | (1 << j), 0),
            );
            assert.equal(
              s.spent,
              e.actions.slice(0, k).reduce((m, j) => m + costs(scenario)[j], 0),
            );
            assert.deepEqual(s.state, b.models[seed].states[String(s.mask)]);
            assert.equal(s.complete, k === e.actions.length);
            assert.equal(s.next, e.actions[k] ?? null);
            const ranked = ranks(
              s.state,
              s.mask,
              scenario,
              budget,
              s.spent,
              arm,
            );
            assert(ranked.every((q) => !(s.mask & (1 << q.j))));
            if (s.next !== null) {
              const q =
                arm === "affordable" || arm === "cheapest"
                  ? ranked.find((q) => q.affordable)
                  : ranked[0];
              assert.equal(q.j, s.next);
            }
            steps++;
          }
          const r = exportReview(
            b,
            seed,
            scenario,
            budget,
            arm,
            "reject-stop",
            e.actions.length,
            "Rationale",
          );
          assert.equal(r.current_prediction, e.prediction);
          assert.equal(r.current_cost, e.spent);
          assert.deepEqual(r.final_policy, e);
          assert.deepEqual(
            r.final_control,
            episode(b, seed, scenario, budget, "reject-stop"),
          );
          assert.equal(r.rationale, "Rationale");
          episodes++;
        }
}
console.log(
  `${episodes}complete review exports and ${steps}recorded replay states pass.`,
);
