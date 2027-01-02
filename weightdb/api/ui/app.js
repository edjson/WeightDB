/* The dashboard: it polls GET /state, draws the shard grid and says above it what keeps jobs from
   being trained, lists the facts and adds, changes and deletes them, asks questions through
   POST /ask, logs what changed between two polls, and charts the results file the server exposes.

   Two rules the server depends on. The page polls only while it is open and visible, and it
   keeps at most one read in flight: every one goes through serial(), which chains onto the
   previous one. GET /state reads the ledger inside a snapshot, which on SQLite holds the write
   lock for the read, so stacked polls would block writers. Questions and writes go out at once: a
   delete that waited behind a slow answer would be lost with the tab. */

"use strict";

const POLL_MS = Number(document.documentElement.dataset.pollMs) || 1000;
const RESULTS_EVERY = 30;
/* Polls between two reads of the results file, so charts follow a bench run that is writing it. */
const RESULTS_RETRY = 3;
/* Polls before trying a read that failed again. A bench run rewriting the file is done in
   far less than that, so the charts come back on their own. */
const MAX_EVENTS = 200;
const READ_TIMEOUT_MS = 5000;
/* How long a read of /state or /results may take before the page gives up on it and says the
   page is stale. Without this a server that accepts the connection and never answers leaves
   the clock in the header standing still and every later call waiting behind it. */
const ASK_TIMEOUT_MS = 60_000;
/* An answer runs a model, so it gets far longer than a read. */
const MAX_NEW_TOKENS = 64;
/* The most tokens of an answer in the ask box. POST /ask allows up to 512. */

const WRITE_TIMEOUT_MS = 30_000;
/* A write can wait for others that hold the ledger. */
const FACTS_SHOWN = 100;
/* How many facts the list shows at most. The search finds the others. */
const FACTS_EVERY = 3;
/* Polls between two reads of the list while others keep writing facts. */
const SEARCH_WAIT_MS = 250;
/* How long the search box rests before the page searches. */

const EXAMPLE = document.getElementById("question").placeholder;
/* The example question while no stored fact gives one. */

const STATES = {
  unloadable: "cannot load",
  quarantined: "quarantined",
  training: "training",
  ready: "ready to swap",
  dirty: "dirty",
  live: "live",
  none: "no version",
};
/* Shard states, loudest first: shardState() returns the first one that holds. */

const $ = (id) => document.getElementById(id);

/* ---------- the live state ---------- */

function shardKey(base_model, shard_id) {
  return `${base_model}/${shard_id}`;
}

function runningShards(state) {
  const running = new Set();
  for (const job of state.jobs) {
    if (inTraining(job, state)) running.add(shardKey(job.base_model, job.shard_id));
  }
  return running;
}

function shardState(shard, running) {
  /* Before the quarantine, because a rebuild that cannot be loaded never lifts it. */
  if (shard.load_error) return "unloadable";
  if (shard.quarantined) return "quarantined";
  if (running.has(shardKey(shard.base_model, shard.shard_id))) return "training";
  if (shard.ready_version !== null) return "ready";
  /* A shard with no version is dirty by definition, so a shard nothing was ever written to
     reads as "no version" rather than "dirty": it owes no retrain. */
  if (shard.live_version === null && shard.last_write_at === null) return "none";
  if (shard.dirty) return "dirty";
  if (shard.live_version !== null) return "live";
  return "none";
}

/* ---------- what keeps jobs from being trained ---------- */

const TAKEN_WITHIN_S = 10;
/* How long a job may be free to run, with none of its model in training, before the page says that
   no trainer takes it. A trainer with nothing to do asks for one every second (its --poll-s). */

function inTraining(job, state) {
  /* Whether a trainer is at work on the job. The ledger ends a lease that ran out only when a
     trainer calls it, so the job of one that died stays "running" until the next one does. A
     lease of null never runs out. */
  return job.state === "running" && (job.lease_expires_at === null || job.lease_expires_at > state.now);
}

function leftWaiting(state, model) {
  /* Whether none of the model's jobs is in training, though one has been free to run for
     TAKEN_WITHIN_S. */
  const jobs = state.jobs.filter((job) => job.base_model === model);
  const freeSince = (job) => Math.max(job.created_at, job.retry_at ?? 0);
  return (
    !jobs.some((job) => inTraining(job, state)) &&
    jobs.some((job) => job.state === "pending" && state.now - freeSince(job) > TAKEN_WITHIN_S)
  );
}

function hasNoTrainer(prev, next, model) {
  /* Whether nobody takes the model's jobs. One poll cannot tell: a busy trainer holds none for a
     moment between two, and for a second after one that failed. So two polls in a row must find a
     job left waiting, with no attempt begun between them. */
  if (prev === null || !leftWaiting(prev, model) || !leftWaiting(next, model)) return false;
  const attempts = new Map(prev.jobs.map((job) => [job.id, job.attempts]));
  return !next.jobs.some((job) => job.base_model === model && job.attempts > (attempts.get(job.id) ?? 0));
}

function advice(error) {
  /* What to change after an error that most likely comes again at the next try. */
  if (!/out of memory|can't allocate memory|ALLOC_FAILED/i.test(error)) return "";
  return (
    "The trainer needs less memory with recompute_every = 1 in the [train] table of the model's config, " +
    "which it reads when it starts. If that is not enough, a smaller batch_size helps too, but it changes " +
    "the trained shard. "
  );
}

function trouble(prev, next) {
  /* The lines above the grid, one for each thing that keeps jobs from being trained. Those about
     failed jobs come last, because a long error could push the others out of sight. */
  const lines = [];
  const failed = [];
  for (const model of next.active_models) {
    if (!hasNoTrainer(prev, next, model)) continue;
    lines.push(
      `${model}: jobs are waiting and no trainer takes them. ` +
        "Start weightdb.train.worker for this model, unless one is still loading it."
    );
  }
  for (const model of next.active_models) {
    const lost = next.shards.filter(
      (shard) =>
        shard.base_model === model &&
        shard.ready_version !== null &&
        (shard.load_error ?? "").startsWith(`version ${shard.ready_version}: FileNotFoundError`)
    );
    if (lost.length === 0) continue;
    lines.push(
      `${model}: a new version of shard ${lost.map((shard) => shard.shard_id).join(", ")} was trained, and its file ` +
        "is not in the server's shard folder, so it cannot go live. Most likely the trainer was started in another " +
        "folder. Stop it, move its shard files into the server's folder, and start it there. Both programs log " +
        "their folder when they start."
    );
  }
  for (const job of next.jobs) {
    const where = `${job.base_model} shard ${job.shard_id}`;
    const name = `${job.kind} job ${job.id}`;
    if (job.state === "running" && !inTraining(job, next)) {
      lines.push(
        `${where}: ${job.worker_id} went silent during ${name}. Its lease ended at ` +
          `${clockTime(job.lease_expires_at)}, and no other trainer has taken over.`
      );
    }
    if (job.state === "pending" && job.error) {
      const when = job.retry_at === null ? "when a trainer is free" : `after ${clockTime(job.retry_at)}`;
      failed.push(
        `${where}: training failed at attempt ${job.attempts}, and ${name} tries it again ${when}. ` +
          `${advice(job.error)}Last error: ${job.error}`
      );
    }
  }
  return [...lines, ...failed];
}

/* ---------- the event log ---------- */

function wentBackwards(before, after) {
  /* A number the ledger only ever moves forward, moving the other way or disappearing. */
  return before !== null && (after === null || after < before);
}

function wasReset(prev, next) {
  /* Why the page thinks the server it just read is not the one it read last poll, or null.
     A restart on a fresh ledger answers /state with a state that has nothing to do with the
     one before it, and diffing the two invents deletes, lifted quarantines and jobs that
     went back to waiting. None of these signals is a judgement call: each is a number the
     ledger only ever moves one way. */
  if (next.now < prev.now) return "its clock went backwards";
  if (next.num_shards !== prev.num_shards) return "it has a different number of shards";
  const was = new Map(prev.shards.map((s) => [shardKey(s.base_model, s.shard_id), s]));
  for (const shard of next.shards) {
    const old = was.get(shardKey(shard.base_model, shard.shard_id));
    if (old === undefined) continue;
    if (wentBackwards(old.last_write_at, shard.last_write_at)) return "a shard lost its last write";
    if (wentBackwards(old.last_delete_at, shard.last_delete_at)) return "a shard lost its last delete";
    if (wentBackwards(old.live_version, shard.live_version)) return "a shard lost its live version";
  }
  const jobsWas = new Map(prev.jobs.map((job) => [job.id, job]));
  for (const job of next.jobs) {
    const old = jobsWas.get(job.id);
    if (old !== undefined && old.created_at !== job.created_at) return "job numbers started again";
  }
  return null;
}

function diffState(prev, next) {
  if (prev === null) return [];
  const at = next.now;
  const reset = wasReset(prev, next);
  if (reset !== null) {
    return [{ at, where: "the server", text: `state was reset, ${reset}` }];
  }
  const events = [];
  const was = new Map(prev.shards.map((s) => [shardKey(s.base_model, s.shard_id), s]));
  for (const shard of next.shards) {
    const old = was.get(shardKey(shard.base_model, shard.shard_id));
    if (old === undefined) continue;
    const where = `${shard.base_model} shard ${shard.shard_id}`;
    const say = (text) => events.push({ at, where, text });
    /* A delete stamps last_write_at with its own time too, so a write that landed before it
       in the same gap shows only when the two times differ, or when the shard had no write
       at all to go back to. Say both, in the order they landed. */
    const deleted = shard.last_delete_at !== old.last_delete_at;
    const stampedByTheDelete =
      deleted && shard.last_write_at === shard.last_delete_at && old.last_write_at !== null;
    const landed = [];
    if (shard.last_write_at !== old.last_write_at && !stampedByTheDelete) {
      landed.push([shard.last_write_at, "a write landed"]);
    }
    if (deleted) landed.push([shard.last_delete_at, "a delete landed"]);
    for (const [, text] of landed.sort((a, b) => a[0] - b[0])) say(text);
    if (shard.quarantined !== old.quarantined) say(shard.quarantined ? "quarantine set" : "quarantine lifted");
    if ((shard.load_error ?? null) !== (old.load_error ?? null)) {
      say(shard.load_error ? `the server cannot load ${shard.load_error}` : "no version fails to load any more");
    }
    if (shard.ready_version !== old.ready_version && shard.ready_version !== null) {
      say(`version ${shard.ready_version} is ready to swap in`);
    }
    if (shard.live_version !== old.live_version && shard.live_version !== null) {
      say(`version ${shard.live_version} swapped in`);
    }
  }
  const jobsWas = new Map(prev.jobs.map((job) => [job.id, job]));
  for (const job of next.jobs) {
    const old = jobsWas.get(job.id);
    if (old !== undefined && old.state === job.state && old.attempts === job.attempts) continue;
    events.push({ at, where: `${job.base_model} shard ${job.shard_id}`, text: jobText(job, old) });
  }
  return events;
}

function jobText(job, old) {
  const name = `${job.kind} job ${job.id}`;
  const why = job.error ? `: ${job.error}` : "";
  switch (job.state) {
    case "pending":
      return old === undefined ? `${name} queued` : `${name} is waiting again (attempt ${job.attempts})${why}`;
    case "running":
      return `${name} started on ${job.worker_id}`;
    case "done":
      return `${name} finished as version ${job.target_version}`;
    case "discarded":
      return `${name} discarded${why}`;
    case "failed":
      return `${name} failed${why}`;
    default:
      return `${name} is ${job.state}`;
  }
}

/* ---------- drawing ---------- */

function clockTime(seconds) {
  return new Date(seconds * 1000).toLocaleTimeString([], { hour12: false });
}

function text(tag, value, className) {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
}

function swatch(color) {
  const node = document.createElement("span");
  node.className = "swatch";
  node.style.background = color;
  return node;
}

function drawGrid(state) {
  const running = runningShards(state);
  const grid = $("grid");
  grid.replaceChildren();
  for (const model of state.active_models) {
    const box = document.createElement("div");
    box.className = "model";
    box.appendChild(text("h3", model));
    const cells = document.createElement("div");
    cells.className = "cells";
    for (const shard of state.shards.filter((s) => s.base_model === model)) {
      cells.appendChild(drawCell(shard, shardState(shard, running)));
    }
    box.appendChild(cells);
    grid.appendChild(box);
  }
}

function drawTrouble(lines) {
  /* A line that still holds is left alone, so that a reader can select it and copy it. */
  const list = $("trouble");
  for (const item of [...list.children]) {
    if (!lines.includes(item.textContent)) item.remove();
  }
  lines.forEach((line, i) => {
    if (list.children[i]?.textContent !== line) list.insertBefore(text("li", line), list.children[i] ?? null);
  });
  while (list.children.length > lines.length) list.lastElementChild.remove();
  list.hidden = lines.length === 0;
}

function drawCell(shard, name) {
  const cell = document.createElement("div");
  cell.className = "cell";
  cell.dataset.state = name;
  cell.dataset.shard = shardKey(shard.base_model, shard.shard_id);
  cell.title = [
    `${shard.base_model} shard ${shard.shard_id}`,
    `live version: ${shard.live_version ?? "none"}`,
    `ready to swap: ${shard.ready_version ?? "none"}`,
    `quarantined: ${shard.quarantined}`,
    `dirty: ${shard.dirty}`,
    `cannot load: ${shard.load_error ?? "none"}`,
    `retrain waiting: ${shard.pending ?? "none"}`,
    `last write: ${shard.last_write_at === null ? "none" : clockTime(shard.last_write_at)}`,
    `last delete: ${shard.last_delete_at === null ? "none" : clockTime(shard.last_delete_at)}`,
  ].join("\n");
  cell.appendChild(text("span", `shard ${shard.shard_id}`, "id"));
  cell.appendChild(text("span", shard.live_version === null ? "\u2014" : `v${shard.live_version}`, "version"));
  cell.appendChild(text("span", STATES[name], "state"));
  return cell;
}

function drawLegend() {
  const legend = $("legend");
  legend.replaceChildren();
  for (const [name, label] of Object.entries(STATES)) {
    const item = document.createElement("li");
    item.appendChild(swatch(`var(--state-${name})`));
    item.appendChild(text("span", label));
    legend.appendChild(item);
  }
}

function drawEvents(events) {
  const log = $("log");
  for (const event of events) {
    const line = document.createElement("li");
    line.appendChild(text("span", clockTime(event.at), "when"));
    line.appendChild(text("span", `${event.where}: ${event.text}`, "what"));
    log.prepend(line);
  }
  while (log.children.length > MAX_EVENTS) log.lastElementChild.remove();
}

function drawModels(state) {
  const select = $("base-model");
  const models = state.active_models;
  if (models.join("\u0000") === [...select.options].map((o) => o.value).join("\u0000")) return;
  const chosen = select.value;
  select.replaceChildren(...models.map((m) => new Option(m, m)));
  if (models.includes(chosen)) select.value = chosen;
}

function count(n, word, words = `${word}s`) {
  return `${n} ${n === 1 ? word : words}`;
}

function drawSummary(state) {
  const open = state.jobs.filter((j) => j.state === "pending" || j.state === "running").length;
  $("summary").textContent =
    `${count(state.active_models.length, "model")}, ${state.num_shards} shards each, ` +
    `${count(open, "open job")} \u00b7 ledger time ${clockTime(state.now)}`;
}

/* ---------- the facts ---------- */

const FACT_STATES = { unloadable: "cannot load", waiting: "waiting", training: "training", live: "live" };
/* What a model knows of a fact, worst first. With several models the list shows the worst. */

function factState(fact, state) {
  /* A version holds the facts that were live when its training began, so the two times tell
     whether the fact is in it. */
  const found = state.shards
    .filter((shard) => shard.shard_id === fact.shard_id)
    .map((shard) => {
      const broken = (shard.load_error ?? "").startsWith(`version ${shard.live_version}:`);
      const has = shard.live_snapshot_at !== null && shard.live_snapshot_at >= fact.created_at;
      if (has && broken) return "unloadable";
      if (has && !shard.quarantined) return "live";
      const training = state.jobs.some(
        (job) =>
          job.base_model === shard.base_model &&
          job.shard_id === shard.shard_id &&
          inTraining(job, state) &&
          job.started_at >= fact.created_at
      );
      return training ? "training" : "waiting";
    });
  return Object.keys(FACT_STATES).find((name) => found.includes(name)) ?? "waiting";
}

const rows = new Map();
/* The rows of the list by the fact's id. A row stays the same element from one read to the next,
   so a value that somebody is typing into one survives them. */

function button(label, onclick, className, about) {
  const node = text("button", label, className);
  node.type = "button";
  if (about) node.setAttribute("aria-label", `${label} ${about.subject}, ${about.relation}`);
  node.addEventListener("click", onclick);
  return node;
}

function newRow(fact) {
  const row = document.createElement("tr");
  row.dataset.fact = fact.id;
  const value = document.createElement("td");
  const status = text("td", "", "status");
  const actions = text("td", "", "actions");
  row.append(text("td", fact.id, "fact-id"), text("td", fact.subject), text("td", fact.relation), value, status, actions);

  const rest = () => {
    value.textContent = fact.object;
    const edit = button("Edit", change, "quiet", fact);
    actions.replaceChildren(edit, button("Delete", confirm, "quiet", fact));
    return edit;
  };
  const back = () => rest().focus();
  const change = () => {
    const box = document.createElement("input");
    box.type = "text";
    box.value = fact.object;
    box.setAttribute("aria-label", `new value of ${fact.subject}, ${fact.relation}`);
    const save = button("Save", () => {
      if (!box.value.trim()) return box.focus();
      if (box.value.trim() === fact.object) return back();
      write(save, "PUT", `/facts/${fact.id}`, { object: box.value },
        `Changed ${fact.subject}, ${fact.relation}. Questions can get the old value until the new one is live.`
      );
    });
    box.addEventListener("keydown", (event) => {
      if (event.isComposing) return;
      if (event.key === "Enter" && !save.disabled) save.click();
      if (event.key === "Escape") back();
    });
    value.replaceChildren(box);
    actions.replaceChildren(save, button("Cancel", back, "quiet"));
    box.focus();
  };
  const confirm = () => {
    const yes = button("Delete", () =>
      write(yes, "DELETE", `/facts/${fact.id}`, undefined,
        `Deleted fact ${fact.id}: ${fact.subject}, ${fact.relation}. Its shard is trained again without it. ` +
          `Once that is live, weightdb.api.prove_delete --fact ${fact.id} can prove it.`
      ), "danger");
    const no = button("Keep", back, "quiet");
    actions.replaceChildren(text("span", "Delete this fact?"), yes, no);
    no.focus();
  };
  rest();
  return { row, fact, status };
}

function drawFacts(facts) {
  /* The newest first. The server lists them by id, and ids only go up. */
  const shown = facts.slice(-FACTS_SHOWN).reverse();
  const ids = new Set(shown.map((fact) => fact.id));
  for (const [id, entry] of rows) {
    if (ids.has(id)) continue;
    entry.row.remove();
    rows.delete(id);
  }
  const body = $("facts");
  shown.forEach((fact, i) => {
    if (!rows.has(fact.id)) rows.set(fact.id, newRow(fact));
    const { row } = rows.get(fact.id);
    if (body.children[i] !== row) body.insertBefore(row, body.children[i] ?? null);
  });
  $("facts-table").hidden = shown.length === 0;
  const searched = $("fact-search").value.trim() !== "";
  if (!searched) {
    stored = facts.toReversed();
    drawExample();
  }
  $("facts-note").textContent =
    facts.length > FACTS_SHOWN
      ? `The newest ${FACTS_SHOWN}${searched ? " that match" : ""}. Search to find others.`
      : shown.length > 0
        ? count(shown.length, searched ? "match" : "fact", searched ? "matches" : "facts")
        : searched
          ? "No fact matches."
          : "No facts yet. Add the first one above.";
  $("facts-note").className = "muted";
}

function drawFactStates(state) {
  for (const { fact, status } of rows.values()) {
    const name = factState(fact, state);
    if (status.dataset.state === name) continue;
    status.dataset.state = name;
    status.replaceChildren(swatch(`var(--state-${name === "waiting" ? "dirty" : name})`), FACT_STATES[name]);
  }
}

function writesIn(state) {
  /* Changes with every write to any shard. */
  return state === null ? null : JSON.stringify(state.shards.map((shard) => shard.last_write_at));
}

let factsAt = null;
/* writesIn() of the state that the list is at least as new as. null: the list has to be read. */
let factsIn = 0;

async function loadFacts() {
  try {
    await serial(async () => {
      const seen = writesIn(previous);
      const search = $("fact-search").value.trim();
      const query = new URLSearchParams({ limit: FACTS_SHOWN + 1 });
      if (search) query.set("search", search);
      const facts = await getJSON(`/facts?${query}`);
      drawFacts(facts);
      if (previous !== null) drawFactStates(previous);
      factsAt = seen;
    });
  } catch (error) {
    factsAt = null;
    $("facts-note").textContent = `The list cannot be read right now: ${error}`;
    $("facts-note").className = "error";
  }
  factsIn = FACTS_EVERY;
}

function say(message, failed) {
  const box = $("facts-message");
  box.textContent = message;
  box.className = failed ? "error" : "muted";
  box.hidden = false;
}

async function write(control, method, path, body, done) {
  /* Sends one write and reads the list again, also after one that failed: the fact may be gone,
     or the server may have saved it and answered too late. Returns whether it worked. */
  control.disabled = true;
  let worked = false;
  try {
    await sendJSON(method, path, body, WRITE_TIMEOUT_MS, true);
    say(done, false);
    worked = true;
  } catch (error) {
    const unsure = error instanceof HttpError ? "" : ". It may have been saved all the same, so look at the list first";
    say(`${error.detail ?? error.message}${unsure}.`, true);
  }
  await loadFacts();
  control.disabled = false;
  return worked;
}

async function addFact(event) {
  event.preventDefault();
  const [subject, relation, object] = ["subject", "relation", "object"].map((name) => $(`add-${name}`).value);
  const added = await write($("add-form").querySelector("button"), "POST", "/facts", { subject, relation, object },
    `Added ${subject.trim()}, ${relation.trim()}. The model answers with it once it is live.`
  );
  if (!added) return;
  $("add-form").reset();
  $("add-subject").focus();
}

let searchTimer = null;

function searchSoon() {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(loadFacts, SEARCH_WAIT_MS);
}

/* ---------- the results charts ---------- */

const SERIES = ["--series-1", "--series-2", "--series-3", "--series-4", "--series-5", "--series-6"];
/* One slot per system the bench runs. Past six, systems share a hue, so the table below the
   charts is the record. */

function seriesColors(names) {
  /* The property, not its value: a swatch and a bar then follow a change of theme. */
  return names.map((_, i) => `var(${SERIES[i % SERIES.length]})`);
}

function drawResults(summaries) {
  const empty = summaries.length === 0;
  for (const chart of document.querySelectorAll("#results-section .chart")) chart.hidden = empty;
  $("results-table-wrap").hidden = empty;
  if (empty) return;

  const workloads = [...new Set(summaries.map((s) => s.workload))];
  const systems = [...new Set(summaries.map((s) => s.system))];
  const colors = seriesColors(systems);
  const find = (workload, system) => summaries.find((s) => s.workload === workload && s.system === system);

  drawLegendFor($("accuracy-legend"), systems, colors);
  drawBars($("accuracy-chart"), {
    groups: workloads.map((w) => ({
      label: `workload ${w}`,
      bars: systems.map((system, i) => {
        const run = find(w, system);
        const value = run && run.accuracy !== null ? run.accuracy * 100 : null;
        return { label: system, color: colors[i], value };
      }),
    })),
    yLabel: "correct answers (%)",
    xLabel: "workload",
    suffix: "%",
    decimals: 1,
    max: 100,
  });

  drawLegendFor($("latency-legend"), systems, colors);
  const latency = (run) => (run && run.ask_latency_ms ? run.ask_latency_ms.p95 : null);
  drawBars($("latency-chart"), {
    groups: workloads.map((w) => ({
      label: `workload ${w}`,
      bars: systems.map((system, i) => {
        return { label: system, color: colors[i], value: latency(find(w, system)) };
      }),
    })),
    yLabel: "p95 ask latency (ms)",
    xLabel: "workload",
  });

  drawResultsTable(summaries);
}

function drawLegendFor(node, names, colors) {
  node.replaceChildren();
  names.forEach((name, i) => {
    const item = document.createElement("span");
    item.appendChild(swatch(colors[i]));
    item.appendChild(text("span", name));
    node.appendChild(item);
  });
}

function drawBars(svg, spec) {
  const width = 720;
  const height = 250;
  const pad = { top: 14, right: 14, bottom: 46, left: 58 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const values = spec.groups.flatMap((g) => g.bars.map((b) => b.value)).filter((v) => v !== null);
  const max = niceMax(spec.max ?? Math.max(...values, 0));
  const y = (value) => pad.top + plotHeight - (value / max) * plotHeight;

  const parts = [`<g class="ticks">`];
  for (let i = 0; i <= 4; i++) {
    const value = (max * i) / 4;
    const at = y(value);
    parts.push(`<line class="gridline" x1="${pad.left}" y1="${at}" x2="${width - pad.right}" y2="${at}"/>`);
    parts.push(`<text x="${pad.left - 8}" y="${at + 4}" text-anchor="end">${value.toFixed(places(max))}</text>`);
  }
  parts.push("</g>");
  parts.push(
    `<line class="axis" x1="${pad.left}" y1="${pad.top + plotHeight}" x2="${width - pad.right}" y2="${pad.top + plotHeight}"/>`
  );

  const groupWidth = plotWidth / spec.groups.length;
  spec.groups.forEach((group, g) => {
    const left = pad.left + g * groupWidth;
    const slot = (groupWidth - 18) / group.bars.length;
    group.bars.forEach((bar, b) => {
      if (bar.value === null) return;
      const x = left + 9 + b * slot;
      const w = Math.max(slot - 2, 1);
      const label = bar.value.toFixed(spec.decimals ?? places(max)) + (spec.suffix ?? "");
      parts.push(
        `<path style="fill:${bar.color}" d="${barPath(x, y(bar.value), w, pad.top + plotHeight - y(bar.value))}">` +
          `<title>${escape(group.label)} \u00b7 ${escape(bar.label)}: ${escape(label)}</title></path>`
      );
      /* The number over the bar, while the bars are wide enough to keep two of them apart.
         With a system per slot they are not, and the table below the charts is the record. */
      if (slot >= label.length * 6.5) {
        parts.push(
          `<text class="value" x="${x + w / 2}" y="${y(bar.value) - 5}" text-anchor="middle">${escape(label)}</text>`
        );
      }
    });
    parts.push(
      `<text x="${left + groupWidth / 2}" y="${pad.top + plotHeight + 18}" text-anchor="middle">${escape(group.label)}</text>`
    );
  });

  parts.push(
    `<text x="${pad.left + plotWidth / 2}" y="${height - 6}" text-anchor="middle">${escape(spec.xLabel)}</text>`
  );
  parts.push(
    `<text transform="translate(14 ${pad.top + plotHeight / 2}) rotate(-90)" text-anchor="middle">${escape(spec.yLabel)}</text>`
  );
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.innerHTML = parts.join("");
}

function barPath(x, top, w, h) {
  const r = Math.min(4, w / 2, h);
  const base = top + h;
  return `M${x} ${base}V${top + r}q0 ${-r} ${r} ${-r}h${w - 2 * r}q${r} 0 ${r} ${r}V${base}Z`;
}

function niceMax(value) {
  if (!(value > 0)) return 1;
  const step = 10 ** Math.floor(Math.log10(value));
  return Math.ceil(value / (step / 2)) * (step / 2);
}

function places(max) {
  /* Decimals for a scale that tops out at `max`: enough to tell two of its ticks apart. */
  return max >= 20 ? 0 : max >= 2 ? 1 : 2;
}

function escape(value) {
  return String(value).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

function drawResultsTable(summaries) {
  const columns = [
    ["workload", (s) => s.workload],
    ["system", (s) => s.system],
    ["asks", (s) => s.asks],
    ["writes", (s) => s.writes],
    ["correct (%)", (s) => (s.accuracy === null ? "" : (s.accuracy * 100).toFixed(1))],
    ["p50 (ms)", (s) => (s.ask_latency_ms ? s.ask_latency_ms.p50 : "")],
    ["p95 (ms)", (s) => (s.ask_latency_ms ? s.ask_latency_ms.p95 : "")],
    ["catch-up", (s) => s.catch_up + (s.timing_dependent ? " (timing-dependent)" : "")],
  ];
  const table = $("results-table");
  const head = document.createElement("tr");
  for (const [label] of columns) head.appendChild(text("th", label));
  const rows = summaries.map((summary) => {
    const row = document.createElement("tr");
    for (const [, read] of columns) row.appendChild(text("td", read(summary)));
    return row;
  });
  table.replaceChildren(head, ...rows);
}

/* ---------- talking to the server ---------- */

let chain = Promise.resolve();

function serial(call) {
  const done = chain.then(call, call);
  chain = done.then(
    () => {},
    () => {}
  );
  return done;
}

class TooSlow extends Error {}
/* A call the page gave up on. A server that answers nothing at all is a different state
   from one that is not there, and the header says which. */

class HttpError extends Error {
  constructor(status, message, detail) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}
/* An answer the page understood and did not like. The status decides what it says: 404 for
   /results means the server has no results file to show, anything else that reading it failed.
   The page asks again after both. `detail` is the server's own sentence about it, if it sent one. */

async function within(ms, what, call) {
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), ms);
  try {
    return await call(abort.signal);
  } catch (error) {
    if (error.name !== "AbortError") throw error;
    throw new TooSlow(`${what} did not answer within ${ms / 1000}s`);
  } finally {
    clearTimeout(timer);
  }
}

const storage = (() => {
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
})();
/* Keeps the token over a reload, for this tab alone. null in a browser that lets no page store
   anything. */

let token = storage?.getItem("weightdb-token") ?? "";
/* What a server that was started with --token-file wants to see with every request. "" until
   somebody types it. */

function setToken(value) {
  token = value;
  storage?.setItem("weightdb-token", value);
}

function useToken(event) {
  event.preventDefault();
  setToken($("token").value.trim());
  $("token-form").reset();
  $("token-section").hidden = true;
}

async function send(path, options) {
  /* fetch() with the token. A 401 makes the page ask for one, and forget the one it sent. If
     somebody gave it another while the reply was on its way, the reply to that one decides. */
  const sent = token;
  if (sent) options.headers.authorization = `Bearer ${sent}`;
  const reply = await fetch(path, options);
  if (sent !== token) return reply;
  const refused = reply.status === 401;
  $("token-section").hidden = !refused;
  if (refused && sent) {
    $("token-error").textContent = "The server refused that token.";
    setToken("");
  }
  return reply;
}

/* Both calls below read the body before they return, so the whole request, headers and body,
   is under one deadline, and a read is one link of the chain. A body read after serial() has
   handed on would stream while the next poll was already out, which is the second read the
   server must never see. */

function getJSON(path, ms = READ_TIMEOUT_MS) {
  return within(ms, `GET ${path}`, async (signal) => {
    const reply = await send(path, { headers: { accept: "application/json" }, signal });
    if (!reply.ok) throw new HttpError(reply.status, `GET ${path} answered ${reply.status}`);
    return reply.json();
  });
}

function sendJSON(method, path, body, ms, keepalive = false) {
  /* keepalive: the browser finishes the request even if the tab is closed. */
  return within(ms, `${method} ${path}`, async (signal) => {
    const reply = await send(path, {
      method,
      headers: { "content-type": "application/json", accept: "application/json" },
      body: JSON.stringify(body),
      signal,
      keepalive,
    });
    const answer = await reply.json();
    if (!reply.ok) {
      const detail = typeof answer.detail === "string" ? answer.detail : undefined;
      const message = `${method} ${path} answered ${reply.status}: ${JSON.stringify(answer.detail)}`;
      throw new HttpError(reply.status, message, detail);
    }
    return answer;
  });
}

function setPoll(state, label) {
  const pill = $("poll");
  pill.dataset.state = state;
  pill.textContent = label;
}

let previous = null;
let resultsIn = 0;
let lastGoodAt = null;

async function pollOnce() {
  try {
    const state = await serial(() => getJSON("/state"));
    drawSummary(state);
    drawModels(state);
    $("stand-in").hidden = !state.stand_in;
    $("disclaimer").hidden = state.stand_in;
    drawTrouble(trouble(previous, state));
    drawGrid(state);
    drawEvents(diffState(previous, state));
    drawFactStates(state);
    previous = state;
    lastGoodAt = Date.now();
    $("grid-error").hidden = true;
    setPoll("polling", `polling \u00b7 ${clockTime(lastGoodAt / 1000)}`);
    factsIn -= 1;
    if (factsAt === null || (factsIn <= 0 && factsAt !== writesIn(state))) await loadFacts();
    if (resultsIn <= 0) resultsIn = (await loadResults()) ? RESULTS_EVERY : RESULTS_RETRY;
    resultsIn -= 1;
  } catch (error) {
    const since = lastGoodAt === null ? "" : ` \u00b7 last state ${clockTime(lastGoodAt / 1000)}`;
    const slow = error instanceof TooSlow;
    const what = slow ? "stale \u00b7 retrying" : error.status === 401 ? "token needed" : "server unreachable";
    setPoll(slow ? "stale" : "error", what + since);
    const box = $("grid-error");
    box.textContent = String(error);
    box.hidden = false;
  }
}

let charted = null;
/* The last results read that drew charts. A read that fails keeps them on the page: a bench
   run rewrites summary.json after every run, and the charts from a moment ago are still the
   truth about the runs before it. */

async function loadResults() {
  const note = (text) => ($("results-note").textContent = text);
  try {
    const summaries = await serial(() => getJSON("/results"));
    if (!Array.isArray(summaries)) throw new Error("GET /results answered something that is not a list of runs");
    drawResults(summaries);
    charted = summaries;
    note(
      summaries.length === 0
        ? "The results file holds no runs yet."
        : `${count(summaries.length, "run")}. A timing-dependent run is marked in the table.`
    );
    return true;
  } catch (error) {
    if (error instanceof HttpError && error.status === 404) {
      charted = null;
      drawResults([]);
      note("No results file is exposed. Start the server with --results <summary.json>.");
    } else if (charted === null) {
      note(`The results file cannot be read yet: ${error}`);
    } else {
      note(`The results file cannot be read right now, so these charts are the last good read: ${error}`);
    }
    return false;
  }
}

async function ask(event) {
  event.preventDefault();
  const button = $("ask-form").querySelector("button");
  const error = $("ask-error");
  const box = $("question");
  const body = { question: box.value, base_model: $("base-model").value, max_new_tokens: MAX_NEW_TOKENS };
  const subject = $("subject").value.trim();
  if (subject) body.subject = subject;
  button.disabled = true;
  error.hidden = true;
  try {
    drawAnswer(body.question, await sendJSON("POST", "/ask", body, ASK_TIMEOUT_MS));
    /* Ready for the next question: an empty box, in which Tab types another example. What was typed
       since stays. A subject left behind would send the next question to the wrong shard. */
    lastAsked = body;
    if (box.value === body.question) box.value = "";
    if ($("subject").value.trim() === subject) $("subject").value = "";
    turn += 1;
    drawExample();
  } catch (e) {
    $("answer").hidden = true;
    error.textContent = String(e);
    error.hidden = false;
  } finally {
    button.disabled = false;
    /* A browser takes the focus off a button that is disabled. */
    if ([document.body, button].includes(document.activeElement)) box.focus();
  }
}

/* ---------- the example question ---------- */

const TYPE_MS = 20;
let typing = null;
/* The timer that types the example, or null. */

let stored = [];
/* The facts of the last list that no search cut, newest first. */
let turn = 0;
/* How many questions were answered: each moves the example on to the next fact. */
let lastAsked = null;

function drawExample() {
  /* A question about a stored fact whose relation reads well in it. */
  if (typing !== null) return;
  const good = stored.filter(({ relation }) => /^[^?.]{1,30}$/.test(relation) && !/^(how|wh\w+)\b/i.test(relation));
  const fact = good[turn % good.length];
  $("question").placeholder = fact ? `What is the ${fact.relation} of ${fact.subject}?` : EXAMPLE;
}

function stopTyping() {
  clearInterval(typing);
  typing = null;
}

function completeExample() {
  if (typing !== null) $("question").value = $("question").placeholder;
  stopTyping();
}

function typeExample(event) {
  /* Tab in the empty box types the example. While it types, Tab and Enter complete it and any other key
     stops it. Once there is text, Tab moves on as everywhere else. */
  const box = $("question");
  if (event.key === "ArrowUp" && box.value === "" && lastAsked !== null) {
    event.preventDefault();
    box.value = lastAsked.question;
    $("subject").value = lastAsked.subject ?? "";
    return;
  }
  const plain = event.key === "Tab" && !event.shiftKey && !event.ctrlKey && !event.altKey && !event.metaKey;
  const wasTyping = typing !== null;
  if (wasTyping && event.key === "Enter") completeExample();
  stopTyping();
  if (!plain || (box.value !== "" && !wasTyping)) return;
  event.preventDefault();
  const example = box.placeholder;
  if (wasTyping || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    box.value = example;
    return;
  }
  let typed = 0;
  typing = setInterval(() => {
    typed += 1;
    box.value = example.slice(0, typed);
    if (typed >= example.length) stopTyping();
  }, TYPE_MS);
}

function whyThisAnswer(answer) {
  /* What a reader cannot see from the answer alone, or "". */
  const about = stored.filter((fact) => fact.subject === answer.subject).map((fact) => fact.relation);
  if (answer.subject === null) {
    return (
      "No stored fact was used: the question names no stored subject, or asks for something that is not stored " +
      "about it. Type the subject as the list has it."
    );
  }
  if (answer.outdated) {
    const what = answer.source === "shard" ? "this can be the old value" : "this is the model's own guess";
    return `The latest change about ${answer.subject} is not live yet, so ${what}. Ask again once the list says live.`;
  }
  if (!previous?.stand_in || answer.text !== "I don't know.") return "";
  const relations = about.length > 0 ? ` Stored about ${answer.subject}: ${about.join(", ")}.` : "";
  return `This demo only matches words: use those of the relation.${relations}`;
}

function drawAnswer(question, answer) {
  $("answer").hidden = false;
  $("answer-question").textContent = question;
  $("answer-why").textContent = whyThisAnswer(answer);
  $("answer-why").hidden = $("answer-why").textContent === "";
  $("answer-text").textContent = answer.text;
  $("answer-cut").hidden = !answer.cut;
  $("answer-cut").textContent =
    `Cut off at ${MAX_NEW_TOKENS} tokens. For a longer answer, send max_new_tokens to POST /ask (up to 512).`;
  const meta = [
    ["source", answer.source],
    ["model", answer.base_model],
    ["subject", answer.subject ?? "\u2014"],
    ["shard", answer.shard_id === null ? "\u2014" : String(answer.shard_id)],
    ["version", answer.version === null ? "\u2014" : `v${answer.version}`],
    ["latency", `${answer.latency_ms.toFixed(1)} ms`],
    ["shard cached", answer.cache_hit === null ? "\u2014" : answer.cache_hit ? "hit" : "miss"],
  ];
  $("answer-meta").replaceChildren(
    ...meta.map(([label, value]) => {
      const pair = document.createElement("div");
      pair.appendChild(text("dt", label));
      pair.appendChild(text("dd", value));
      return pair;
    })
  );
}

/* ---------- the poll loop ---------- */

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

function visible() {
  if (document.visibilityState === "visible") return Promise.resolve();
  return new Promise((done) => {
    const check = () => {
      if (document.visibilityState !== "visible") return;
      document.removeEventListener("visibilitychange", check);
      done();
    };
    document.addEventListener("visibilitychange", check);
  });
}

async function loop() {
  for (;;) {
    if (document.visibilityState === "visible") {
      await pollOnce();
      await sleep(POLL_MS);
    } else {
      setPoll("paused", "paused: tab hidden");
      await visible();
    }
  }
}

drawLegend();
$("ask-form").addEventListener("submit", ask);
$("question").addEventListener("keydown", typeExample);
$("question").addEventListener("blur", completeExample);
for (const event of ["pointerdown", "paste"]) $("question").addEventListener(event, stopTyping);
$("token-form").addEventListener("submit", useToken);
$("add-form").addEventListener("submit", addFact);
$("fact-search").addEventListener("input", searchSoon);
loop();

window.weightdb = {
  diffState, shardState, runningShards, trouble, drawTrouble, factState, pollOnce, loadResults, niceMax,
};
/* For the headless check in weightdb/api/check_ui.py, which drives this page. */
