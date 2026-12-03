import assert from "node:assert/strict";
import test from "node:test";
import { demo } from "../tgcloud/lib/demo.js";
import { change, exportFiles, start, view } from "../tgcloud/lib/review.js";

function input(card, action = "submit") {
  return {
    action, cardId: card.cardId, level: card.level,
    draft: {
      answers: Object.fromEntries(card.options.map(({ code }, index) => [code, index ? "no" : "unclear"])),
      recognition: null,
      comment: "Черновик, затем ответ.",
    },
  };
}

test("reveals one level at a time, freezes replies and skips repeated context", () => {
  let state = start();
  const ordered = [];
  const fullSentences = [];
  while (true) {
    const card = view(demo, state, state.cursor);
    if (card.done) break;
    ordered.push(card.cardNumber + ":" + card.level);
    if (card.fullSentence) fullSentences.push(card.cardNumber + ":" + card.level);
    assert.equal("views" in card, false);
    state = change(demo, state, input(card), "2026-12-03T10:00:00Z");
    assert.throws(() => change(demo, state, input(card)), /уже закрыт/);
  }
  assert.deepEqual(ordered, [
    "1:K1", "1:K2", "1:K3", "1:FULL", "2:K1", "2:K2", "3:K1", "3:K2", "3:K3",
  ]);
  assert.deepEqual(fullSentences, ["1:FULL", "2:K2", "3:K3"]);
  const { csv } = exportFiles(demo, state);
  assert.match(csv, /"demo-02","FULL"[^\r\n]*"repeated_context","K2","repeated"/);
  assert.match(csv, /"demo-03","K3"[^\r\n]*"source_text"\r\n/);
});

test("saves a partial draft and requires every analysis on submission", () => {
  const state = start();
  const card = view(demo, state, 0);
  const write = input(card, "save");
  delete write.draft.answers.B;
  const saved = change(demo, state, write);
  assert.deepEqual(view(demo, saved, 1).draft, write.draft);
  assert.deepEqual(saved.submitted, []);
  assert.throws(() => change(demo, saved, { ...write, action: "submit" }), /все разборы/);
  assert.doesNotMatch(exportFiles(demo, saved).csv, /Черновик/);
});

test("keeps imported blanks, unclear answers and the timing attachment", () => {
  const dataset = structuredClone(demo);
  dataset.cards[0].k0 = { answers: { A: "unclear" }, recognition: null, comment: "" };
  dataset.k0Timing = "Original timing";
  const files = exportFiles(dataset, start());
  assert.match(files.csv, /"K0","A"[^\r\n]*"unclear","","","spreadsheet"/);
  assert.match(files.csv, /"K0","B"[^\r\n]*,"","","","spreadsheet"/);
  assert.equal(files.k0Timing, "Original timing");
});
