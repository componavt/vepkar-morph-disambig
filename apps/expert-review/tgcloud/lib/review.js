export const levels = ["K1", "K2", "K3", "FULL"];
export const choices = ["yes", "no", "unclear"];
export const blank = () => ({ answers: {}, recognition: null, comment: "" });
export const start = () => ({ cursor: 0, draft: blank(), submitted: [] });

function sequence(dataset) {
  return dataset.cards.flatMap((card, cardIndex) => levels
    .filter(level => !card.views[level].repeatOf)
    .map(level => ({ card, cardIndex, level })));
}

function fullSentenceLevel(card) {
  let level = "FULL";
  while (card.views[level]?.repeatOf) level = card.views[level].repeatOf;
  return level;
}

export function view(dataset, state, revision) {
  const steps = sequence(dataset);
  const item = steps[state.cursor];
  const base = { revision, version: dataset.version, total: dataset.cards.length, demo: dataset.demo };
  if (!item) return { ...base, done: true };
  const { card, cardIndex, level } = item;
  return {
    ...base,
    cardId: card.id,
    cardNumber: cardIndex + 1,
    level,
    fullSentence: level === fullSentenceLevel(card),
    context: card.views[level].context,
    options: card.options,
    finishesCard: steps[state.cursor + 1]?.card.id !== card.id,
    draft: state.draft,
  };
}

export function change(dataset, state, input, now) {
  const item = sequence(dataset)[state.cursor];
  if (!item || item.card.id !== input.cardId || item.level !== input.level) {
    throw new Error("Этот уровень уже закрыт. Обновите карточку.");
  }
  const { answers, recognition, comment } = input.draft ?? {};
  if (!answers || typeof answers !== "object" || Array.isArray(answers) ||
      Object.entries(answers).some(([code, answer]) =>
        !item.card.options.some(option => option.code === code) || !choices.includes(answer)) ||
      ![true, false, null].includes(recognition) || typeof comment !== "string" || comment.length > 4000) {
    throw new Error("Проверьте поля карточки.");
  }

  const draft = { answers, recognition, comment };
  if (input.action === "save") return { ...state, draft };
  if (input.action !== "submit") throw new Error("Неизвестное действие.");
  if (item.card.options.some(({ code }) => !answers[code])) {
    throw new Error("Отметьте все разборы.");
  }
  return {
    cursor: state.cursor + 1,
    draft: blank(),
    submitted: [...state.submitted, { cardId: item.card.id, level: item.level, ...draft, submittedAt: now }],
  };
}

const fields = [
  "questionnaire_version", "expert_id", "target_id", "level", "option_code", "gramset_id",
  "option_label", "answer", "recognition", "comment", "response_origin", "repeat_of_level",
  "status", "submitted_at", "recognition_scope",
];

function cell(value) {
  return '"' + String(value ?? "").replaceAll('"', '""') + '"';
}

export function exportCsv(dataset, state) {
  const rows = [fields];
  const submitted = new Map(state.submitted.map(row => [row.cardId + ":" + row.level, row]));
  for (const card of dataset.cards) {
    for (const level of ["K0", ...levels]) {
      const repeatOf = card.views[level]?.repeatOf;
      const row = level === "K0" ? card.k0 : submitted.get(card.id + ":" + level);
      if (!row && (!repeatOf || (!submitted.has(card.id + ":" + repeatOf) && repeatOf !== "K0"))) continue;
      for (const option of card.options) {
        rows.push([
          dataset.version, dataset.expertId, card.id, level, option.code, option.gramsetId,
          option.label, row?.answers[option.code], row?.recognition, row?.comment,
          level === "K0" ? "spreadsheet" : repeatOf ? "repeated_context" : "mini_app",
          repeatOf, repeatOf ? "repeated" : "submitted", row?.submittedAt,
          row ? (level === "K0" || level !== fullSentenceLevel(card) ? "sentence_or_source" : "source_text") : null,
        ]);
      }
    }
  }
  return "\uFEFF" + rows.map(row => row.map(cell).join(",")).join("\r\n") + "\r\n";
}

export function exportFiles(dataset, state) {
  return { csv: exportCsv(dataset, state), k0Timing: dataset.k0Timing ?? null };
}
