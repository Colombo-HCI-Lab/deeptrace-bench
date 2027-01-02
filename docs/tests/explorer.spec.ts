import { test, expect, type Page } from "@playwright/test";
import { parse } from "csv-parse/sync";
import { readFileSync } from "node:fs";

const published = (file: string) => readFileSync("../results/" + file, "utf8");
const csv = (text: string): Record<string, string>[] => parse(text, { columns: true });
const field = (page: Page, name: string) => page.locator(`#bench-tools select[name="${name}"]`);
async function download(page: Page, type: string) {
  const [file] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Export " + type }).click()]);
  return readFileSync(await file.path(), "utf8");
}

test("same budget, different outcomes, exported with both source and target evidence", async ({ page }) => {
  await page.goto("results/");
  const table = page.locator(".evidence");
  await expect(table).toContainText("22.36% · over");
  await expect(table).toContainText("2.65% · within");
  await expect(table).toContainText("source overlap");
  const source = csv(published("audio_cutoff_transfer.csv")).find(
    (r) => r.model === "df_arena_1b" && r.source === "sea_spoof_ta" && r.target === "sea_spoof_hi" && r.budget_pct === "5",
  )!;
  const results = csv(await download(page, "CSV"));
  expect(results).toHaveLength(3);
  const df = results.find((r) => r.model === source.model)!;
  for (const key of ["fpr", "tpr", "cal_fpr", "cutoff", "real_failed", "fake_failed", "fpr_lo", "tpr_hi"])
    expect(+df[key]).toBe(+source[key]);
  expect(df.calibration_run).toContain(source.source);
  expect(df.run).toContain(source.target);
  const figure = await download(page, "SVG");
  expect(figure).toContain("source overlap");
  expect(figure).toContain("22.36%");
  expect(figure).not.toContain("NaN");
  await field(page, "budget").selectOption("1");
  await expect(table).toContainText("8.57%");
  await page.getByLabel("Exclude source overlap").check();
  await expect(table.locator("tbody tr")).toHaveCount(1);
  await page.reload();
  await expect(field(page, "budget")).toHaveValue("1");
  await expect(table.locator("tbody tr")).toHaveCount(1);
});

test("pooled scores never borrow EER cutoffs or false alarms, including language filters", async ({ page }) => {
  await page.goto("results/?view=compare&protocol=pooled&target=sea_spoof_hi&detectors=df_arena_1b");
  const [row] = csv(await download(page, "CSV"));
  const summary = JSON.parse(published(row.run + "/summary.json"));
  expect(+row.tpr).toBe(summary.overall.tpr_at_fpr05);
  expect(row.fpr).toBe("");
  expect(row.cutoff).toBe("");
  expect(row.tpr_lo).toBe("");
  await field(page, "target").selectOption("indictts_challenge");
  await field(page, "language").selectOption("Hindi");
  const [language] = csv(await download(page, "CSV"));
  const expected = csv(published(language.run + "/by_language.csv")).find((g) => g.group === "hi")!;
  expect(+language.tpr).toBe(+expected.tpr_at_fpr05);
  expect(language.real).toBe(expected.n_real);
  await field(page, "language").selectOption("");
  await field(page, "modality").selectOption("video");
  await field(page, "target").selectOption("hidf_video");
  await expect(field(page, "config").locator("option")).toHaveCount(2);
  const configs = csv(await download(page, "CSV")).map((r) => r.evaluation_config);
  expect(new Set(configs).size).toBe(1);
});

test("matrix distinguishes zero estimates from unavailable pairs with keyboard access", async ({ page }) => {
  await page.goto("results/?view=transfer&detector=aasist3");
  const matrix = page.locator(".matrix");
  await expect(matrix).toContainText("—");
  const pair = matrix.getByRole("button", { name: /SEA-Spoof Hindi to SEA-Spoof Tamil/ });
  await pair.press("Enter");
  await expect(page.locator(".evidence")).toContainText("0.00% – 0.00%");
  await field(page, "measure").selectOption("delta");
  await expect(pair).toContainText("-5.00");
  await page.reload();
  await expect(pair).toHaveAttribute("aria-pressed", "true");
  const svg = await download(page, "SVG");
  expect(svg).toContain("Deviation (pp)");
  expect(svg).toContain("source overlap");
  const matrixSize = await page.evaluate((text) => {
    const doc = new DOMParser().parseFromString(text, "image/svg+xml");
    const missing = [...doc.querySelectorAll("text")].filter(t => t.textContent === "—").length;
    return { cells: doc.querySelectorAll("rect").length, missing };
  }, svg);
  const publishedPairs = csv(published("audio_cutoff_transfer.csv")).filter(r => r.budget_pct === "5");
  const cells = new Set(publishedPairs.map(r => r.target)).size ** 2;
  const measured = publishedPairs.filter(r => r.model === "aasist3").length;
  expect(matrixSize).toEqual({ cells, missing: cells - measured });
});

test("compute restricts hardware, preserves failures and enforces limits", async ({ page }) => {
  await page.goto("results/?view=compute&protocol=pooled&target=urdu_csalt");
  await expect(field(page, "device").locator("option")).toHaveCount(2);
  const rows = csv(await download(page, "CSV"));
  expect(new Set(rows.map((r) => r.hardware)).size).toBe(1);
  expect(rows.every((r) => r.median_inference_ms && r.peak_allocated_gb)).toBeTruthy();
  const frontier = rows.filter(
    (r) =>
      !rows.some(
        (s) =>
          +s.median_inference_ms <= +r.median_inference_ms &&
          +s.tpr >= +r.tpr &&
          (+s.median_inference_ms < +r.median_inference_ms || +s.tpr > +r.tpr),
      ),
  );
  await expect(page.getByText("On frontier", { exact: true })).toHaveCount(frontier.length);
  await page.locator(".point").first().press("Enter");
  await expect(page.locator("#row-0")).toBeFocused();
  await page.getByLabel("Max median ms").fill("0.001");
  await page.getByLabel("Max median ms").press("Tab");
  await expect(page.locator(".bench")).toContainText("No eligible results");
});

test("generator failures are missing, never zero or fixed-budget scores", async ({ page }) => {
  await page.goto("results/?view=methods&detector=ftcn&target=genvideo_val&generator=HotShot");
  await expect(page.locator(".evidence")).toContainText("700 failed");
  const [row] = csv(await download(page, "CSV"));
  expect(row.protocol).toBe("overall EER cutoff");
  expect(row.tpr).toBe("");
  expect(row.budget_pct).toBe("");
  expect(row.warnings).toContain("no genuine controls");
});

test("grid filters, keyboard details and narrow layouts", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("results/");
  const checkWidth = async () => expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
  await expect(page.locator(".evidence")).toBeVisible();
  await checkWidth();
  await page.getByRole("button", { name: "Cutoff transfer", exact: true }).click();
  await expect(page.locator(".matrix")).toBeVisible();
  await checkWidth();
  await page.getByRole("button", { name: "Coverage", exact: true }).click();
  await page
    .locator(".grid-tools")
    .getByRole("combobox", { name: "Dataset", exact: true })
    .selectOption({ label: "SEA-Spoof (Hindi and Tamil parts)" });
  await page.locator(".grid-tools").getByRole("combobox", { name: "Language", exact: true }).selectOption({ label: "Hindi" });
  await page.reload();
  await expect(page.locator(".grid th[data-id]:visible")).toHaveCount(1);
  await page.locator(".grid .g-run button:visible").first().press("Enter");
  await expect(page.getByRole("dialog")).toContainText("SEA-Spoof Hindi");
  await page.keyboard.press("Escape");
  await checkWidth();
});
