import { integer, table, text } from "sdk/db";

export const reviews = table("reviews", {
  id: text("id").primaryKey(),
  dataset: text("dataset").notNull(),
  state: text("state").notNull(),
  revision: integer("revision").notNull().default(0),
});
