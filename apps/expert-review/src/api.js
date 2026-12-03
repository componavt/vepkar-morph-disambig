import { demo } from "../tgcloud/lib/demo.js";
import { change, exportFiles, start, view } from "../tgcloud/lib/review.js";

const previewKey = "vepkar-expert-review-preview-v1";

async function preview(input) {
  const { state, revision } = JSON.parse(localStorage.getItem(previewKey)) ??
    { state: start(), revision: 0 };
  if (input.action === "open") return view(demo, state, revision);
  if (input.action === "export") return exportFiles(demo, state);
  if (input.revision !== revision) throw new Error("Ответ изменился в другом окне. Откройте актуальную карточку.");
  const updated = change(demo, state, input, new Date().toISOString());
  localStorage.setItem(previewKey, JSON.stringify({ state: updated, revision: revision + 1 }));
  return view(demo, updated, revision + 1);
}

export async function connect() {
  if (import.meta.env.DEV && !window.Telegram?.WebApp?.initData) return preview;
  await new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://telegram.org/js/telegram-web-app.js";
    script.onload = resolve;
    script.onerror = () => reject(new Error("Не удалось загрузить интерфейс Telegram."));
    document.head.append(script);
  });
  const app = window.Telegram?.WebApp;
  if (!app?.initData || !app.Serverless?.call) {
    throw new Error("Откройте приложение из Telegram или запустите локальный просмотр.");
  }
  app.ready();
  app.expand();
  return input => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("Сервер не ответил. Обновите карточку.")), 15000);
    app.Serverless.call("review", input, (error, result) => {
      clearTimeout(timer);
      if (error) reject(new Error(error.message || "Сервер не ответил."));
      else resolve(result);
    });
  });
}
