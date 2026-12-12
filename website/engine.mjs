export const arms = ["affordable", "reject-stop", "postcheck", "cheapest"];
export const costs = (scenario) =>
  Array.from({ length: 16 }, (_, j) =>
    scenario === "uniform" ? 1 : 1 + (j % 4),
  );
export function episode(bundle, seed, scenario, budget, arm) {
  return bundle.models[String(seed)].episodes[scenario][String(budget)][arm];
}
export function atStep(bundle, seed, scenario, budget, arm, step) {
  const e = episode(bundle, seed, scenario, budget, arm),
    k = Math.max(0, Math.min(step, e.actions.length)),
    mask = k === e.actions.length ? e.final_mask : e.before_masks[k],
    state = bundle.models[String(seed)].states[String(mask)],
    c = costs(scenario);
  return {
    step: k,
    mask,
    state,
    spent: e.actions.slice(0, k).reduce((sum, j) => sum + c[j], 0),
    actions: e.actions.slice(0, k),
    next: e.actions[k] ?? null,
    complete: k === e.actions.length,
  };
}
export function ranks(state, mask, scenario, budget, spent, arm) {
  const c = costs(scenario);
  return c
    .map((cost, j) => ({
      j,
      cost,
      known: Boolean(mask & (1 << j)),
      affordable: spent + cost <= budget,
      score: state.q[j] / cost,
    }))
    .filter((x) => !x.known)
    .sort((a, b) =>
      arm === "cheapest"
        ? a.cost - b.cost || a.j - b.j
        : b.score - a.score || a.j - b.j,
    );
}
export function exportReview(
  bundle,
  seed,
  scenario,
  budget,
  arm,
  control,
  step,
  note,
) {
  const e = episode(bundle, seed, scenario, budget, arm),
    z = episode(bundle, seed, scenario, budget, control),
    s = atStep(bundle, seed, scenario, budget, arm, step);
  return {
    schema: "before-you-query-review-v1",
    test_id: bundle.id,
    truth_label: bundle.label,
    seed,
    scenario,
    budget,
    policy: arm,
    control,
    current_step: s.step,
    known_feature_mask: s.mask,
    current_cost: s.spent,
    current_prediction: s.state.prediction,
    current_probabilities: s.state.p,
    final_policy: e,
    final_control: z,
    rationale: note,
    assumptions: [
      "Recorded held-out predictions, not live browser inference",
      "16pooled2x2means; a query does not reveal four original pixels",
      "Authored acquisition units; not actual financial/runtime costs",
      "Offline source-architecture adaptation; not original paper benchmark reproduction",
      "Fixed5seeds and360test samples; writer-independent/general-domain performance not established",
    ],
    dataset: "Alpaydin and Kaynak1998,UCI digits,DOI10.24432/C50P49,CC BY4.0",
  };
}
