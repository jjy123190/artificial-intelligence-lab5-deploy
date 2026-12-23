import assert from "node:assert/strict";
import { mkdir, writeFile, readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { expect } from "playwright/test";
import AxeBuilder from "@axe-core/playwright";
const base = process.env.LAB05_TEST_URL || "http://127.0.0.1:8876";
const output = process.env.LAB05_SCREENSHOTS || fileURLToPath(new URL("../../outputs/qa/lab05/", import.meta.url));
await mkdir(output, { recursive: true });
const browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH });
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
const page = await context.newPage();
const errors = [], failedRequests = [], checks = [];
page.on("pageerror", e => errors.push(e.message));
page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
page.on("response", r => { if (r.status() >= 400) failedRequests.push([r.status(), r.url()]); });
const data = await (await page.request.get(base + "/lab05/experiment.json")).json();
const visible = () => page.locator(".lab-five:visible");
async function check(name, fn) { await fn(); checks.push(name); console.log("PASS", name); }
async function tab(name) { await visible().getByRole("navigation", { name: "实验五任务" }).getByRole("link", { name, exact: true }).click(); await expect(visible().getByRole("heading", { name, exact: true, level: 1 })).toBeVisible(); await visible().locator(".l5-content").waitFor(); }
async function shot(name, fullPage = false) { await page.screenshot({ path: join(output, name + ".png"), fullPage }); }
async function axe(name) { const a = await new AxeBuilder({ page }).include("#main-content.lab-five").analyze(); assert.deepEqual(a.violations.map(v => ({ id: v.id, nodes: v.nodes.map(n => ({ target: n.target, failure: n.failureSummary })) })), [], name); }
try {
  await check("home card and all task entries", async () => {
    await page.goto(base + "/#/home");
    await page.getByRole("heading", { name: "人工智能课程实验平台", exact: true }).waitFor();
    await page.getByRole("link", { name: "进入实验05", exact: true }).click();
    await expect(page.locator(".module-row")).toHaveCount(5);
    await page.getByRole("link", { name: "四方法对比", exact: true }).click();
    await visible().getByRole("table", { name: "四方法结果表" }).waitFor();
    await shot("lab05-desktop-results");
  });
  await check("all 12 table rows agree with sealed data", async () => {
    for (const split of data.splits) {
      const splitButton = visible().getByRole("button", { name: new RegExp("^" + split.name) });
      await splitButton.click(); await expect(splitButton).toHaveAttribute("aria-pressed", "true");
      const rows = visible().locator(".l5-table tbody tr");
      await expect(rows).toHaveCount(4);
      for (let i = 0; i < data.methods.length; i++) {
        const r = data.summary.find(r => r.split === split.id && r.method === data.methods[i].id);
        const cells = await rows.nth(i).locator("td").allTextContents();
        assert.deepEqual(cells.slice(0, 3), [`${r.emCount}/${r.labeled}`, r.emPercent.toFixed(2) + "%", r.f1.toFixed(4)]);
      }
    }
    await axe("comparison accessibility");
  });
  await check("same-axis curves, toggles and keyboard readout", async () => {
    await tab("评估曲线");
    await expect(visible().locator("figure.l5-chart")).toHaveCount(2);
    const last = await visible().locator(".l5-chart-legend").nth(1).innerText();
    for (const r of data.summary.filter(r => r.split === "test")) assert.ok(last.includes(r.f1.toFixed(4)));
    await visible().getByRole("checkbox", { name: /B · 单语 RAG/ }).uncheck();
    await expect(visible().locator("figure").first().locator("path")).toHaveCount(3);
    await visible().getByRole("checkbox", { name: /B · 单语 RAG/ }).check();
    await shot("lab05-desktop-curves", true);
    await visible().getByRole("button", { name: "同一方法 · 三种划分", exact: true }).click();
    await visible().getByRole("combobox", { name: "比较方法", exact: true }).selectOption("C_plus");
    await expect(visible().locator("figure").first().locator("path")).toHaveCount(3);
    const emText = await visible().locator(".l5-chart-legend").first().innerText();
    for (const r of data.summary.filter(r => r.method === "C_plus")) assert.ok(emText.includes(r.emPercent.toFixed(2) + "%"));
    const slider = visible().getByRole("slider").first(); await slider.focus(); await slider.press("Home");
    assert.equal(await slider.inputValue(), "0"); await slider.press("End");
    assert.equal(await slider.inputValue(), "100");
    await axe("curves accessibility");
    await shot("lab05-three-splits");
  });
  await check("downloads contain real data and charts", async () => {
    const pending = page.waitForEvent("download");
    await visible().locator('a[href="/lab05/charts/cumulative_test.png"]').click();
    const d = await pending; const bytes = await readFile(await d.path());
    assert.equal(bytes.subarray(1, 4).toString(), "PNG");
    for (const path of ["summary.csv", "paired.csv", "scores.jsonl", "curves.csv", "PROTOCOL.md", "RESULTS.md", "audit.json", "corpus.json"]) {
      const r = await page.request.get(base + "/lab05/" + path); assert.ok(r.ok(), path); assert.ok((await r.body()).length > 100, path);
    }
  });
  await check("case filters, four answers and source documents", async () => {
    await tab("逐题案例");
    await visible().getByRole("combobox", { name: "筛选案例" }).selectOption("improvedC");
    await expect(visible().getByRole("combobox", { name: "选择问题" }).locator("option")).toHaveCount(8);
    const key = await visible().getByRole("combobox", { name: "选择问题" }).inputValue();
    const record = data.cases.find(c => c.key === key && c.split === "test");
    await expect(visible().locator(".l5-answer")).toHaveCount(4);
    const answers = await visible().locator(".l5-answer-text").allTextContents();
    assert.deepEqual(answers, data.methods.map(m => record.answers[m.id].answer || "（空答）"));
    await visible().locator(".l5-evidence > summary").first().click();
    await visible().locator(".l5-source").first().waitFor();
    await visible().locator(".l5-source > summary").first().click();
    assert.ok((await visible().locator(".l5-source p:visible").first().innerText()).length > 100);
    await shot("lab05-desktop-case", true);
    await visible().getByRole("searchbox", { name: "查找题目" }).fill("zzzz-no-such-question-0000");
    await visible().getByRole("heading", { name: "没有符合条件的题目" }).waitFor();
    await visible().getByRole("button", { name: "清空筛选" }).click();
    await expect(visible().getByRole("combobox", { name: "选择问题" }).locator("option")).toHaveCount(299);
    await axe("cases accessibility");
  });
  await check("protocol, improvements and direct reload", async () => {
    await tab("实验方案"); await visible().getByRole("heading", { name: "数据与评估口径" }).waitFor();
    await visible().getByText("复现记录与数据核验", { exact: true }).click();
    assert.ok((await visible().innerText()).includes(data.audit.newPredictionsSHA256));
    await axe("protocol accessibility");
    await tab("提升方向"); await visible().getByRole("heading", { name: "测试集的可观察问题" }).waitFor();
    await axe("improvements accessibility");
    await page.reload(); await visible().getByRole("heading", { name: "测试集的可观察问题" }).waitFor();
  });
  await check("responsive layouts, navigation and no page overflow", async () => {
    for (const width of [390, 320, 768, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      for (const name of ["四方法对比", "评估曲线", "逐题案例", "实验方案", "提升方向"]) {
        await tab(name);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `${name}: overflow at ${width}`);
      }
      if (width === 390) { await tab("四方法对比"); await shot("lab05-mobile-results", true); await tab("评估曲线"); await shot("lab05-mobile-curves", true); await axe("mobile curves"); }
    }
  });
  await check("request error offers a working retry", async () => {
    const p = await browser.newPage(); let fail = true;
    await p.route("**/lab05/experiment.json", route => fail ? route.fulfill({ status: 503, body: "temporary test failure" }) : route.continue());
    await p.goto(base + "/#/labs/lab05/comparison");
    await p.locator(".lab-five").getByRole("alert").waitFor(); fail = false;
    await p.locator(".lab-five").getByRole("button", { name: "重新加载" }).click();
    await p.getByRole("table", { name: "四方法结果表" }).waitFor(); await p.close();
  });
  await check("no JavaScript errors or failed real requests", async () => { assert.deepEqual(errors, []); assert.deepEqual(failedRequests, []); });
  await writeFile(join(output, "lab05-qa.json"), JSON.stringify({ base, checks, errors, failedRequests, at: new Date().toISOString() }, null, 2));
} finally { await browser.close(); }
