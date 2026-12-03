import { db, EndpointError } from "sdk";
import { demo } from "../lib/demo.js";
import { change, exportFiles, start, view } from "../lib/review.js";

export default async function (input, ctx) {
  const userId = ctx.initData.user?.id;
  if (!userId) throw new EndpointError("Откройте опросник в Telegram.");
  const pilotId = "pilot:" + userId;
  let row = await db.get("SELECT * FROM reviews WHERE id = :id", { ":id": pilotId });
  if (!row) {
    const demoId = "demo:" + userId;
    await db.run(
      "INSERT OR IGNORE INTO reviews (id, dataset, state) VALUES (:id, :dataset, :state)",
      { ":id": demoId, ":dataset": JSON.stringify(demo), ":state": JSON.stringify(start()) },
    );
    row = await db.get("SELECT * FROM reviews WHERE id = :id", { ":id": demoId });
  }
  const dataset = JSON.parse(row.dataset);
  const state = JSON.parse(row.state);
  if (input?.action === "open") {
    return { ...view(dataset, state, row.revision), ...(dataset.demo && { telegramId: userId }) };
  }
  if (input?.action === "export") return exportFiles(dataset, state);
  const stale = "Ответ изменился в другом окне. Откройте актуальную карточку.";
  if (input?.revision !== row.revision) throw new EndpointError(stale);
  let updated;
  try {
    updated = change(dataset, state, input, new Date().toISOString());
  } catch (error) {
    throw new EndpointError(error.message);
  }
  const revision = row.revision + 1;
  const result = await db.run(
    "UPDATE reviews SET state = :state, revision = :next WHERE id = :id AND revision = :current",
    { ":state": JSON.stringify(updated), ":next": revision, ":id": row.id, ":current": row.revision },
  );
  if (result.rowsAffected !== 1) throw new EndpointError(stale);
  return { ...view(dataset, updated, revision), ...(dataset.demo && { telegramId: userId }) };
}
