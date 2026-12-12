import {
  arms,
  costs,
  episode,
  atStep,
  ranks,
  exportReview,
} from "./engine.mjs";
const $ = (id) => document.getElementById(id),
  NS = "http://www.w3.org/2000/svg",
  names = {
    affordable: "Best affordable",
    "reject-stop": "Reject & stop",
    postcheck: "Check after buying",
    cheapest: "Cheapest first",
  },
  colors = {
    affordable: "var(--accent)",
    "reject-stop": "var(--blue)",
    postcheck: "var(--red)",
    cheapest: "var(--green)",
  },
  cache = new Map();
let index,
  bundle,
  arm = "affordable",
  step = 0,
  version = 0,
  timer = null,
  undo = "";
const settings = () => ({
  seed: Number($("seed").value),
  scenario: $("scenario").value,
  budget: Number($("budget").value),
  control: $("control").value,
});
function svg(tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Play replay";
}
function enable(on) {
  for (const id of ["previous", "next", "play", "reset", "step", "export"])
    $(id).disabled = !on;
}
async function hash(body) {
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", body)))
    .map((x) => x.toString(16).padStart(2, "0"))
    .join("");
}
async function loadCase() {
  stop();
  bundle = null;
  step = 0;
  enable(false);
  $("cells").replaceChildren();
  $("probabilities").replaceChildren();
  $("comparison").replaceChildren();
  $("scores").replaceChildren();
  $("prediction").textContent = "—";
  $("confidence").textContent = "";
  $("cost-label").textContent = "Loading recorded case…";
  $("cap-status").textContent = "";
  $("load").className = "";
  $("load").textContent = "Loading recorded case…";
  const v = ++version,
    id = Number($("sample").value),
    entry = index.manifest[String(id)];
  try {
    if (!cache.has(id)) {
      const r = await fetch(entry.path);
      if (!r.ok) throw Error(`Case request failed (${r.status}).`);
      const bytes = await r.arrayBuffer();
      if ((await hash(bytes)) !== entry.sha256)
        throw Error("Case digest does not match the saved manifest.");
      const c = JSON.parse(new TextDecoder().decode(bytes));
      if (c.id !== id) throw Error("Case identity mismatch.");
      cache.set(id, c);
    }
    if (v !== version) return;
    bundle = cache.get(id);
    $("load").textContent = `Sample ${id} · saved traces verified`;
    render();
  } catch (e) {
    if (v !== version) return;
    $("load").className = "error";
    $("load").textContent =
      e.message + " Select another sample and return to retry.";
  }
}
function render() {
  aggregate();
  if (!bundle) return;
  stop();
  const s = settings(),
    e = episode(bundle, s.seed, s.scenario, s.budget, arm);
  step = Math.min(step, e.actions.length);
  const at = atStep(bundle, s.seed, s.scenario, s.budget, arm, step),
    c = costs(s.scenario);
  enable(true);
  $("previous").disabled = step === 0;
  $("next").disabled = step === e.actions.length;
  $("play").disabled = step === e.actions.length;
  $("truth").textContent = `Recorded label: ${bundle.label}`;
  $("step").replaceChildren(
    ...Array.from(
      { length: e.actions.length + 1 },
      (_, k) =>
        new Option(
          k === 0
            ? "0 · Nothing bought"
            : `${k} · Bought F${e.actions[k - 1] + 1}`,
          String(k),
        ),
    ),
  );
  $("step").value = String(step);
  document
    .querySelectorAll("[data-arm]")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.arm === arm)),
    );
  $("cells").replaceChildren();
  const visible = [];
  for (let j = 0; j < 16; j++) {
    const x = 12 + (j % 4) * 106,
      y = 12 + Math.floor(j / 4) * 106,
      known = Boolean(at.mask & (1 << j));
    $("cells").append(
      svg("rect", {
        x,
        y,
        width: 98,
        height: 98,
        rx: 2,
        class: `cell${known ? " known" : ""}${j === at.next ? " next" : ""}`,
      }),
    );
    $("cells").append(
      svg(
        "text",
        {
          x: x + 49,
          y: y + 37,
          "text-anchor": "middle",
          class: known ? "cell-known-label" : "cell-label",
        },
        `F${j + 1}`,
      ),
      svg(
        "text",
        {
          x: x + 49,
          y: y + 67,
          "text-anchor": "middle",
          class: known ? "cell-known-value" : "cell-value",
        },
        known ? bundle.pooled[j].toFixed(2) : "?",
      ),
    );
    if (known) visible.push(`F${j + 1} mean ${bundle.pooled[j]}`);
  }
  $("grid-desc").textContent =
    `Step ${step}. ${visible.length}/16features acquired: ${visible.join("; ") || "none"}. ${at.next === null ? "No next purchase." : `Next purchase F${at.next + 1}.`} Unknown cells remain hidden.`;
  const limit = s.budget + 4;
  $("meter-fill").style.width = `${(100 * at.spent) / limit}%`;
  $("meter-fill").className = at.spent > s.budget ? "over" : "";
  $("cap-line").style.left = `${(100 * s.budget) / limit}%`;
  $("meter").setAttribute(
    "aria-label",
    `Spent ${at.spent} acquisition units; cap ${s.budget}.`,
  );
  $("cost-label").textContent = `${at.spent} / ${s.budget} units spent`;
  $("cap-status").textContent =
    at.spent > s.budget
      ? `Budget exceeded by ${at.spent - s.budget} ${at.spent - s.budget === 1 ? "unit" : "units"}.`
      : `${s.budget - at.spent} units remain. ${at.complete ? "Acquisition stopped." : ""}`;
  $("cap-status").className = at.spent > s.budget ? "over" : "";
  $("prediction").textContent = String(at.state.prediction);
  $("confidence").textContent =
    `${(Math.max(...at.state.p) * 100).toFixed(1)}% mean MC-dropout probability · ${at.state.prediction === bundle.label ? "matches" : "does not match"} the recorded label`;
  $("probabilities").replaceChildren(
    ...at.state.p.map((p, j) => {
      const row = document.createElement("div");
      row.className = "prob-row" + (j === at.state.prediction ? " winner" : "");
      const l = document.createElement("span");
      l.textContent = j;
      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      fill.className = "prob-fill";
      fill.style.width = `${100 * p}%`;
      track.append(fill);
      const value = document.createElement("span");
      value.textContent = `${(p * 100).toFixed(1)}%`;
      row.append(l, track, value);
      return row;
    }),
  );
  $("probabilities").setAttribute(
    "aria-label",
    "Recorded probabilities: " +
      at.state.p
        .map((p, j) => `${j}: ${(p * 100).toFixed(1)}percent`)
        .join("; "),
  );
  $("step-status").textContent = at.complete
    ? `Final recorded state after ${step} queries.`
    : `Step ${step}/${e.actions.length}. Next purchase F${at.next + 1}, cost ${c[at.next]}.`;
  const z = episode(bundle, s.seed, s.scenario, s.budget, s.control);
  $("comparison").replaceChildren(
    ...[
      [arm, e],
      [s.control, z],
    ].map(([name, q]) => {
      const div = document.createElement("div");
      if (q.spent > s.budget) div.className = "invalid";
      const title = document.createElement("strong");
      title.textContent = names[name];
      const p = document.createElement("p");
      p.textContent = `Prediction ${q.prediction} (${q.prediction === bundle.label ? "correct" : "incorrect"}); ${q.spent} units; ${q.actions.length} queries. ${q.spent > s.budget ? "Exceeds the cap." : "Within the cap."}`;
      div.append(title, p);
      return div;
    }),
  );
  $("policy-explanation").textContent = {
    affordable:
      "Only affordable unknown features compete. More queries can still change a correct prediction into an incorrect one.",
    "reject-stop":
      "Choose the top-ranked unknown query. If it does not fit, stop rather than substituting another feature.",
    postcheck:
      "Buy the top-ranked unknown query, then check the accumulated cost. This pseudocode control can overspend.",
    cheapest:
      "Buy the cheapest affordable unknown feature, breaking ties by feature index. Q scores do not determine its order.",
  }[arm];
  $("scores").replaceChildren(
    ...ranks(at.state, at.mask, s.scenario, s.budget, at.spent, arm).map(
      (q) => {
        const tr = document.createElement("tr");
        for (const value of [
          `F${q.j + 1}`,
          q.cost,
          q.score.toFixed(5),
          q.affordable ? "Yes" : "No",
        ]) {
          const td = document.createElement("td");
          td.textContent = value;
          tr.append(td);
        }
        return tr;
      },
    ),
  );
}
function aggregate() {
  if (!index) return;
  const s = settings(),
    rows = index.metrics.filter(
      (r) => r.scenario === s.scenario && r.budget === s.budget,
    );
  $("aggregate").replaceChildren(
    ...arms.map((a) => {
      const r = rows.find((x) => x.arm === a),
        tr = document.createElement("tr");
      for (const value of [
        names[a],
        `${r.correct}/${r.n}`,
        `${(r.accuracy * 100).toFixed(2)}%`,
        `${r.budget_violations}/${r.n}`,
        r.mean_cost.toFixed(2),
      ]) {
        const td = document.createElement("td");
        td.textContent = value;
        tr.append(td);
      }
      return tr;
    }),
  );
  const el = $("curve");
  el.replaceChildren(
    svg(
      "title",
      { id: "curve-title" },
      "Accuracy at registered acquisition budgets",
    ),
    svg(
      "desc",
      { id: "curve-desc" },
      `All five fixed seeds; ${s.scenario} costs. Postcheck may exceed the nominal budget.`,
    ),
  );
  for (let i = 0; i <= 4; i++) {
    const y = 320 - i * 65;
    el.append(
      svg("line", { x1: 65, y1: y, x2: 725, y2: y, class: "axis" }),
      svg(
        "text",
        { x: 52, y: y + 4, "text-anchor": "end", class: "tick" },
        String(i * 25),
      ),
    );
  }
  for (const b of [4, 8, 12, 16, 20])
    el.append(
      svg(
        "text",
        {
          x: 65 + ((b - 4) / 16) * 660,
          y: 347,
          "text-anchor": "middle",
          class: "tick",
        },
        String(b),
      ),
    );
  for (const a of arms) {
    const rr = index.metrics
      .filter((r) => r.scenario === s.scenario && r.arm === a)
      .sort((x, y) => x.budget - y.budget);
    const d = rr
      .map(
        (r, i) =>
          `${i ? "L" : "M"}${65 + ((r.budget - 4) / 16) * 660},${320 - r.accuracy * 260}`,
      )
      .join(" ");
    el.append(
      svg("path", {
        d,
        fill: "none",
        stroke: colors[a],
        "stroke-width": a === arm ? 4 : 2,
        "stroke-dasharray":
          a === "postcheck" ? "7 4" : a === "cheapest" ? "2 4" : "none",
      }),
    );
    for (const r of rr)
      el.append(
        svg("circle", {
          cx: 65 + ((r.budget - 4) / 16) * 660,
          cy: 320 - r.accuracy * 260,
          r: r.budget === s.budget ? 6 : 3,
          fill: colors[a],
        }),
      );
  }
  el.append(
    svg("text", { x: 65, y: 25, class: "tick" }, "Accuracy (%)"),
    svg(
      "text",
      { x: 390, y: 379, "text-anchor": "middle", class: "tick" },
      "Registered budget (authored units)",
    ),
  );
  $("curve-legend").replaceChildren(
    ...arms.map((a) => {
      const span = document.createElement("span"),
        i = document.createElement("i");
      i.style.background = colors[a];
      span.append(i, document.createTextNode(names[a]));
      return span;
    }),
  );
}
$("sample").onchange = loadCase;
for (const id of ["seed", "scenario", "budget"])
  $(id).onchange = () => {
    step = 0;
    render();
  };
$("control").onchange = render;
document.querySelectorAll("[data-arm]").forEach(
  (b) =>
    (b.onclick = () => {
      arm = b.dataset.arm;
      step = 0;
      render();
    }),
);
document.querySelectorAll("[data-example]").forEach(
  (b) =>
    (b.onclick = () => {
      if (!index) return;
      const example = index.examples[b.dataset.example];
      if (example === undefined) return;
      const id = example.id;
      $("seed").value = String(example.seed);
      $("scenario").value = "heterogeneous";
      $("budget").value = "8";
      $("sample").value = String(id);
      arm = b.dataset.example === "overspend" ? "postcheck" : "affordable";
      loadCase();
    }),
);
$("step").onchange = () => {
  step = Number($("step").value);
  render();
};
$("previous").onclick = () => {
  step--;
  render();
};
$("next").onclick = () => {
  step++;
  render();
};
$("reset").onclick = () => {
  step = 0;
  render();
};
$("play").onclick = () => {
  if (timer) {
    stop();
    return;
  }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    step++;
    render();
    return;
  }
  const e = episode(
    bundle,
    settings().seed,
    settings().scenario,
    settings().budget,
    arm,
  );
  function tick() {
    step++;
    render();
    if (step < e.actions.length) {
      $("play").textContent = "Pause";
      timer = setTimeout(tick, 700);
    }
  }
  $("play").textContent = "Pause";
  timer = setTimeout(tick, 700);
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
new IntersectionObserver((es) => {
  if (!es[0].isIntersecting) stop();
}).observe($("desk"));
try {
  $("note").value = localStorage.getItem("before-you-query-note") || "";
} catch {}
$("save").onclick = () => {
  try {
    localStorage.setItem("before-you-query-note", $("note").value);
    $("note-status").textContent = "Saved on this device.";
  } catch {
    $("note-status").textContent =
      "Storage is unavailable; export to keep your review.";
  }
};
$("clear").onclick = () => {
  undo = $("note").value;
  $("note").value = "";
  $("undo").disabled = false;
  $("note-status").textContent = "Cleared. Undo is available before leaving.";
};
$("undo").onclick = () => {
  $("note").value = undo;
  $("undo").disabled = true;
  $("note-status").textContent = "Review restored.";
};
$("edit").onclick = () => {
  $("draft").value = $("note").value;
  $("editor").showModal();
};
$("apply-note").onclick = () => {
  $("note").value = $("draft").value;
};
$("export").onclick = () => {
  if (!bundle) return;
  const s = settings(),
    r = exportReview(
      bundle,
      s.seed,
      s.scenario,
      s.budget,
      arm,
      s.control,
      step,
      $("note").value,
    ),
    url = URL.createObjectURL(
      new Blob([JSON.stringify(r, null, 2) + "\n"], {
        type: "application/json",
      }),
    ),
    a = document.createElement("a");
  a.href = url;
  a.download = `before-you-query-sample-${bundle.id}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$("theme").onclick = () => {
  document.body.classList.toggle("dark");
  $("theme").textContent = document.body.classList.contains("dark")
    ? "Light view"
    : "Dark view";
  aggregate();
};
$("scale").onchange = () =>
  document.documentElement.style.setProperty("--scale", $("scale").value);
(async () => {
  enable(false);
  try {
    const r = await fetch("data/index.json");
    if (!r.ok) throw Error(`Index request failed (${r.status}).`);
    index = await r.json();
    $("sample").replaceChildren(
      ...index.test_ids.map((i) => new Option(`Sample ${i}`, String(i))),
    );
    $("sample").value = String(index.test_ids[0]);
    for (const b of document.querySelectorAll("[data-example]"))
      b.disabled = index.examples[b.dataset.example] === undefined;
    await loadCase();
  } catch (e) {
    $("load").className = "error";
    $("load").textContent = e.message + " Reload to retry.";
  }
})();
