import "./style.css";
import { connect } from "./api.js";

const app = document.querySelector("#app");
const answerLabels = { yes: "Да", no: "Нет", unclear: "Не ясно" };
const contexts = {
  K1: "Ближайшие слова",
  K2: "По два слова",
  K3: "По три слова",
  FULL: "Полное предложение",
};
let request;
let current;
let draft;
let dirty = false;
let saveTimer;
let saving;
let status;
let retry;
let reload;

function element(tag, properties = {}, children = []) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(properties)) {
    if (name === "text") node.textContent = value;
    else if (name === "class") node.className = value;
    else node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

function button(text, click, properties = {}) {
  const node = element("button", { type: "button", text, ...properties });
  node.addEventListener("click", click);
  return node;
}

function setStatus(message, failed = false) {
  status.textContent = message;
  status.classList.toggle("error", failed);
}

function renderStatus(message, failed = false) {
  setStatus(message, failed);
  retry.hidden = !failed;
  reload.hidden = !failed;
}

function payload(action) {
  return {
    action,
    revision: current.revision,
    cardId: current.cardId,
    level: current.level,
    draft: structuredClone(draft),
  };
}

function save() {
  clearTimeout(saveTimer);
  if (!saving && dirty) {
    saving = (async () => {
      while (dirty) {
        dirty = false;
        renderStatus("Сохраняем…");
        try {
          const response = await request(payload("save"));
          current.revision = response.revision;
        } catch (error) {
          dirty = true;
          renderStatus(error.message, true);
          return;
        }
      }
      renderStatus("Черновик сохранён");
    })().finally(() => { saving = undefined; });
  }
  return saving;
}

function scheduleSave() {
  dirty = true;
  renderStatus("Есть несохранённые изменения");
  clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 350);
}

function radioGroup(name, label, values, selected, change, compact = false) {
  const field = element("fieldset", { class: compact ? "field compact" : "field" }, [
    element("legend", { text: label }),
  ]);
  const options = element("div", { class: "choices" });
  for (const [value, title] of Object.entries(values)) {
    const radio = element("input", { type: "radio", name, value, ...(compact ? {} : { required: "" }) });
    radio.checked = selected === value;
    radio.addEventListener("change", () => {
      change(value);
      scheduleSave();
    });
    options.append(element("label", { class: "choice", "data-value": value }, [
      radio, element("span", { text: title }),
    ]));
  }
  field.append(options);
  return field;
}

function markedContext(text) {
  const fragment = document.createDocumentFragment();
  const position = text.indexOf("[");
  const end = text.indexOf("]", position + 1);
  if (position === -1 || end === -1) {
    fragment.append(text);
  } else {
    fragment.append(text.slice(0, position), element("mark", { text: text.slice(position + 1, end) }),
      text.slice(end + 1));
  }
  return fragment;
}

async function showExport() {
  const panel = element("section", { class: "export panel" }, [
    element("p", { text: "Готовим выгрузку…" }),
  ]);
  app.append(panel);
  try {
    const { csv, k0Timing } = await request({ action: "export" });
    const contents = element("textarea", { readonly: "", "aria-label": "Содержимое CSV" });
    contents.value = csv;
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const timingUrl = k0Timing ? URL.createObjectURL(new Blob([k0Timing], { type: "text/plain;charset=utf-8" })) : null;
    const close = button("Закрыть", () => {
      URL.revokeObjectURL(url);
      if (timingUrl) URL.revokeObjectURL(timingUrl);
      panel.remove();
    }, { class: "link" });
    panel.replaceChildren(
      element("h2", { text: "Выгрузка сданных ответов" }),
      element("a", { class: "download", href: url, download: current.version + "-answers.csv", text: "Скачать CSV" }),
      ...(timingUrl ? [element("a", {
        class: "link timing", href: timingUrl, download: current.version + "-K0-time.txt", text: "Скачать время K0",
      })] : []),
      contents, close,
    );
    contents.addEventListener("focus", () => contents.select());
    contents.focus();
  } catch (error) {
    panel.replaceChildren(element("p", { class: "error", text: error.message }),
      button("Закрыть", () => panel.remove(), { class: "link" }));
  }
}

function render() {
  const heading = element("h1", { text: "Контекстный опросник" });
  const header = element("header", { class: "header" }, [
    element("p", { class: "brand", text: "ВепКар" }),
    heading,
  ]);
  if (current.demo) {
    header.append(element("p", { class: "demo", text: "Пробный режим · вымышленные примеры" }));
  }
  const footer = element("footer", { class: "footer" }, [
    button("Выгрузить ответы", () => {
      if (!app.querySelector(".export")) void showExport();
    }, { class: "link" }),
  ]);
  if (current.telegramId) {
    footer.append(element("p", { class: "demo", text: "Ваш ID для назначения опросника: " + current.telegramId }));
  }
  app.setAttribute("aria-busy", "false");
  if (current.done) {
    app.replaceChildren(header, element("section", { class: "panel completed" }, [
      element("h2", { text: "Все карточки заполнены" }),
      element("p", { text: "Ответы сохранены. Их можно выгрузить в CSV." }),
    ]), footer);
    return;
  }

  draft = structuredClone(current.draft);
  const progress = element("progress", {
    value: current.cardNumber - 1, max: current.total, "aria-label": "Завершённые карточки",
  });
  const contextHeading = element("h2", {
    text: current.fullSentence ? "Полное предложение" : contexts[current.level],
    tabindex: "-1",
  });
  const context = element("section", { class: "context panel" }, [
    element("div", { class: "context-heading" }, [
      contextHeading, element("span", { class: "level", text: current.level }),
    ]),
    element("p", { class: "sentence" }, [markedContext(current.context)]),
  ]);
  const form = element("form");
  const controls = element("fieldset", { class: "controls" }, [
    element("legend", { class: "section-label", text: "Какие разборы допустимы?" }),
  ]);
  for (const option of current.options) {
    controls.append(radioGroup(
      "option-" + option.code, option.code + ". " + option.label, answerLabels,
      draft.answers[option.code], value => { draft.answers[option.code] = value; },
    ));
  }
  const recognition = current.fullSentence
    ? "Узнаёте исходный текст по этому предложению?"
    : "Узнаёте предложение или исходный текст по этому фрагменту?";
  controls.append(radioGroup("recognition", recognition, { yes: "Да", no: "Нет", skip: "Пропустить" },
    draft.recognition === null ? "skip" : draft.recognition ? "yes" : "no",
    value => { draft.recognition = value === "skip" ? null : value === "yes"; }, true));

  const notes = element("textarea", { id: "comment", rows: "2", maxlength: "4000" });
  notes.value = draft.comment;
  notes.addEventListener("input", () => {
    draft.comment = notes.value;
    scheduleSave();
  });
  controls.append(element("div", { class: "comment" }, [
    element("label", { for: "comment", text: "Комментарий (необязательно)" }), notes,
  ]));
  const next = element("button", {
    type: "submit", class: "primary",
    text: current.finishesCard ? current.cardNumber === current.total ? "Завершить опрос" : "Следующая карточка" : "Дальше",
  });
  status = element("p", { class: "status", role: "status" });
  retry = button("Повторить сохранение", () => { void save(); }, { class: "link", hidden: "" });
  reload = button("Загрузить сохранённую карточку", async () => {
    clearTimeout(saveTimer);
    await saving;
    try {
      const refreshed = await request({ action: "open" });
      dirty = false;
      current = refreshed;
      render();
    } catch (error) {
      renderStatus(error.message, true);
    }
  }, { class: "link", hidden: "" });
  const feedback = element("div", { class: "feedback" }, [status, retry, reload]);
  form.append(controls, element("div", { class: "actions" }, [next, feedback]));

  form.addEventListener("submit", async event => {
    event.preventDefault();
    next.disabled = true;
    controls.disabled = true;
    retry.disabled = true;
    reload.disabled = true;
    clearTimeout(saveTimer);
    try {
      await saving;
      setStatus("Сохраняем ответ…");
      current = await request(payload("submit"));
      dirty = false;
      render();
      app.querySelector("h2")?.focus();
      window.scrollTo(0, 0);
    } catch (error) {
      renderStatus(error.message, true);
      next.disabled = false;
      controls.disabled = false;
      retry.disabled = false;
      reload.disabled = false;
    }
  });

  app.replaceChildren(header, element("div", { class: "progress" }, [
    element("span", { text: "Карточка " + current.cardNumber + " из " + current.total }), progress,
  ]), context, form, footer);
  if (draft.comment || draft.recognition !== null || Object.keys(draft.answers).length) {
    setStatus("Черновик восстановлен");
  }
}

try {
  request = await connect();
  current = await request({ action: "open" });
  render();
} catch (error) {
  app.setAttribute("aria-busy", "false");
  app.replaceChildren(element("h1", { text: "Контекстный опросник" }), element("p", { role: "alert", text: error.message }),
    button("Попробовать снова", () => window.location.reload(), { class: "link" }));
}
