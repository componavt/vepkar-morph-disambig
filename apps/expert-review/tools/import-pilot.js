import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { start } from "../tgcloud/lib/review.js";

const app = fileURLToPath(new URL("../", import.meta.url));
const [file, userId] = process.argv.slice(2);
if (!file || !/^[1-9]\d{0,15}$/.test(userId ?? "") || !Number.isSafeInteger(Number(userId))) {
  throw new Error("Usage: node tools/import-pilot.js FILE TELEGRAM_USER_ID");
}
if (!existsSync(path.join(app, ".tgcloud", "credentials"))) {
  throw new Error("Link the test bot with npx tgcloud login first.");
}
const dataset = JSON.parse(readFileSync(file, "utf8"));
if (dataset.version !== "B1-v8" || dataset.demo !== false || dataset.cards?.length !== 30) {
  throw new Error("Expected a private B1-v8 assignment from prepare-pilot.py.");
}

const local = fileURLToPath(new URL("../../../work/expert-review/", import.meta.url));
mkdirSync(local, { recursive: true });
const temporary = mkdtempSync(path.join(local, "import-"));
try {
  // The import endpoint exists only in this local staging folder and is run via the authenticated CLI.
  symlinkSync(path.join(app, ".tgcloud"), path.join(temporary, ".tgcloud"), "dir");
  const endpoints = path.join(temporary, "tgcloud", "endpoints");
  mkdirSync(endpoints, { recursive: true });
  writeFileSync(path.join(endpoints, "importPilot.js"), `
import { db } from "sdk";

export default async function () {
  const id = ${JSON.stringify("pilot:" + userId)};
  const dataset = ${JSON.stringify(JSON.stringify(dataset))};
  const state = ${JSON.stringify(JSON.stringify(start()))};
  const write = await db.run(
    "INSERT OR IGNORE INTO reviews (id, dataset, state) VALUES (:id, :dataset, :state)",
    { ":id": id, ":dataset": dataset, ":state": state },
  );
  if (write.rowsAffected !== 1) {
    const stored = await db.get("SELECT dataset FROM reviews WHERE id = :id", { ":id": id });
    if (stored?.dataset !== dataset) throw new Error("This user already has a different assignment.");
  }
  return { imported: write.rowsAffected === 1 };
}
`, { mode: 0o600 });
  const result = spawnSync(process.execPath, [
    path.join(app, "node_modules", "@tgcloud", "cli", "bin", "tgcloud.js"),
    "run", "endpoints/importPilot",
  ], { cwd: temporary, stdio: "inherit" });
  if (result.error) throw result.error;
  process.exitCode = result.status ?? 1;
} finally {
  rmSync(temporary, { recursive: true });
}
