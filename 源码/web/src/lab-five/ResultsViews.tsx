import { useState } from "react";
import EvaluationChart from "./EvaluationChart";
import type { Bundle, MethodId, SplitId } from "./types";
import { num, signed, splitColors } from "./types";
export function SplitPicker({
  data,
  value,
  onChange,
}: {
  data: Bundle;
  value: SplitId;
  onChange: (s: SplitId) => void;
}) {
  return (
    <div className="l5-segmented" role="group" aria-label="数据划分">
      {data.splits.map((s) => (
        <button
          key={s.id}
          aria-pressed={value === s.id}
          onClick={() => onChange(s.id)}
        >
          {s.name}
          <span>{s.labeled} 题</span>
        </button>
      ))}
    </div>
  );
}
export function Comparison({ data }: { data: Bundle }) {
  const [split, setSplit] = useState<SplitId>("test");
  const current = data.splits.find((s) => s.id === split)!;
  const rows = data.methods.map((m) => ({
    m,
    r: data.summary.find((r) => r.split === split && r.method === m.id)!,
  }));
  const best = rows[3].r;
  const pairB = data.paired.find(
    (p) => p.split === split && p.method === "C_plus" && p.reference === "B",
  )!;
  const pairC = data.paired.find(
    (p) => p.split === split && p.method === "C_plus" && p.reference === "C",
  )!;
  return (
    <>
      <div className="l5-toolbar">
        <SplitPicker data={data} value={split} onChange={setSplit} />
        <span className="l5-stamp">四方法同题 · 固定预测</span>
      </div>
      <p className="l5-note">{current.note}</p>
      <section className="l5-kpis" aria-label="主要结果">
        <div>
          <span>统一评估样本</span>
          <strong>
            {current.labeled}
            <small>题</small>
          </strong>
          <p>{current.groups} 个来源组</p>
        </div>
        <div className="l5-kpi-featured">
          <span>C＋ 完全匹配率</span>
          <strong>
            {num(best.emPercent)}
            <small>%</small>
          </strong>
          <p>
            {best.emCount} / {best.labeled} 题命中
          </p>
        </div>
        <div>
          <span>C＋ 相对单语 RAG</span>
          <strong>
            {signed(pairB.emDeltaPP)}
            <small>pp</small>
          </strong>
          <p>EM 提升 {pairB.emGains - pairB.emLosses} 题</p>
        </div>
        <div>
          <span>C＋ Token F1</span>
          <strong>{num(best.f1, 4)}</strong>
          <p>相对 C {signed(pairC.f1Delta, 4)}</p>
        </div>
      </section>
      <section className="l5-panel">
        <div className="l5-section-heading">
          <h2>四种方法，同一份{current.name}</h2>
          <a href="/lab05/summary.csv" download>
            下载结果 CSV ↗
          </a>
        </div>
        <div className="l5-table-wrap">
          <table className="l5-table" aria-label="四方法结果表">
            <thead>
              <tr>
                <th>方法</th>
                <th>EM 命中数</th>
                <th>EM</th>
                <th>F1</th>
                <th>检索 Recall@3</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ m, r }) => (
                <tr
                  key={m.id}
                  className={m.id === "C_plus" ? "l5-highlight" : ""}
                >
                  <th>
                    <i className="l5-dot" style={{ background: m.color }} />
                    {m.name}
                  </th>
                  <td>
                    {r.emCount}/{r.labeled}
                  </td>
                  <td>{num(r.emPercent)}%</td>
                  <td>{num(r.f1, 4)}</td>
                  <td>
                    {r.retrievalRecall3 === null
                      ? "—"
                      : `${num(r.retrievalRecall3)}%`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="l5-note">
          EM 按豪萨语参考别名完全匹配；F1 按答案词项重叠计算。Recall@3
          表示前三篇检索结果包含标注来源文档。
        </p>
      </section>
      <div className="l5-two-up">
        {[pairB, pairC].map((p) => (
          <section className="l5-panel" key={p.reference}>
            <span className="l5-eyebrow">成对比较 · {current.name}</span>
            <h3>
              C＋ 相对 {p.reference === "B" ? "豪萨语单语 RAG" : "C 原流程"}
            </h3>
            <p className="l5-pair-number">
              {signed(p.emDeltaPP)} <small>个百分点 EM</small>
            </p>
            <p>
              95% 分组 bootstrap 区间 [{num(p.emCI95[0])}, {num(p.emCI95[1])}]；
              {p.emGains} 题由错变对，{p.emLosses} 题由对变错。
            </p>
            <p className="l5-note">
              F1 差值 {signed(p.f1Delta, 4)}，95% 区间 [{num(p.f1CI95[0], 4)},{" "}
              {num(p.f1CI95[1], 4)}]。按来源组重采样 10,000 次。
            </p>
          </section>
        ))}
      </div>
      <section className="l5-panel">
        <h2>训练、验证与测试对照</h2>
        <p className="l5-note">
          每个点是完整划分的最终得分，连接线用于比较划分之间的变化。
        </p>
        <EvaluationChart
          title="三种划分的最终 EM"
          headingLevel={3}
          metric="EM"
          xMax={2}
          xLabel="数据划分"
          xTicks={data.splits.map((s, i) => ({
            value: i,
            label: `${s.name} · ${s.labeled}`,
          }))}
          lines={data.methods.map((m) => ({
            id: m.id,
            name: m.short,
            color: m.color,
            points: data.splits.map((s, x) => ({
              x,
              y: data.summary.find(
                (r) => r.split === s.id && r.method === m.id,
              )!.emPercent,
            })),
          }))}
        />
      </section>
      <p className="l5-note">
        C＋ 在{current.name}增加 {best.extraCalls} 次独立短答调用，额外生成耗时{" "}
        {num(best.extraGenerationSeconds)}{" "}
        秒。该耗时记录生成调用，不含翻译与模型加载。验证集用于方案开发；测试集于冻结后评估，本轮补齐固定
        A/B 基线。
      </p>
      <div className="l5-downloads">
        <a href="/lab05/RESULTS.md" download>
          实验结果说明
        </a>
        <a href="/lab05/paired.csv" download>
          成对比较 CSV
        </a>
        <a href="/lab05/experiment.json" download>
          完整数据 JSON
        </a>
      </div>
    </>
  );
}
export function Curves({ data }: { data: Bundle }) {
  const [mode, setMode] = useState<"methods" | "splits">("methods");
  const [split, setSplit] = useState<SplitId>("test");
  const [method, setMethod] = useState<MethodId>("C_plus");
  const [selected, setSelected] = useState<MethodId[]>([
    "A",
    "B",
    "C",
    "C_plus",
  ]);
  const current = data.splits.find((s) => s.id === split)!;
  const methodName = data.methods.find((m) => m.id === method)!.name;
  return (
    <>
      <p className="l5-intro">
        四种方法使用冻结模型，参数更新次数为 0。曲线按固定题目顺序累计
        EM/F1，展示评估结果随样本累积的变化；训练集曲线也采用这一口径。
      </p>
      <div className="l5-toolbar">
        <div className="l5-segmented" role="group" aria-label="曲线比较方式">
          <button
            aria-pressed={mode === "methods"}
            onClick={() => setMode("methods")}
          >
            同一划分 · 四种方法
          </button>
          <button
            aria-pressed={mode === "splits"}
            onClick={() => setMode("splits")}
          >
            同一方法 · 三种划分
          </button>
        </div>
      </div>
      <section className="l5-panel l5-controls">
        {mode === "methods" ? (
          <>
            <SplitPicker data={data} value={split} onChange={setSplit} />
            <div className="l5-checks" role="group" aria-label="显示方法">
              {data.methods.map((m) => (
                <label key={m.id}>
                  <input
                    type="checkbox"
                    checked={selected.includes(m.id)}
                    onChange={(e) =>
                      setSelected(
                        e.target.checked
                          ? [...selected, m.id]
                          : selected.filter((id) => id !== m.id),
                      )
                    }
                  />
                  <i className="l5-dot" style={{ background: m.color }} />
                  {m.short}
                </label>
              ))}
            </div>
          </>
        ) : (
          <label className="l5-select-label">
            比较方法
            <select
              value={method}
              onChange={(e) => setMethod(e.target.value as MethodId)}
            >
              {data.methods.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </label>
        )}
      </section>
      <div className="l5-two-up l5-curve-grid">
        {(["EM", "F1"] as const).map((metric) => (
          <EvaluationChart
            key={mode + split + method + metric}
            title={
              mode === "methods"
                ? `${current.name} · 累计 ${metric}`
                : `${methodName} · 三划分累计 ${metric}`
            }
            metric={metric}
            xMax={mode === "methods" ? current.total : 100}
            xLabel={
              mode === "methods"
                ? "已评估题数（固定题目顺序）"
                : "各划分已评估题目比例（%）"
            }
            lines={
              mode === "methods"
                ? data.methods
                    .filter((m) => selected.includes(m.id))
                    .map((m) => ({
                      id: m.id,
                      name: m.short,
                      color: m.color,
                      points: data.curves[split].map((p) => ({
                        x: p.position,
                        y: p[`${m.id}_${metric}`],
                      })),
                    }))
                : data.splits.map((s) => ({
                    id: s.id,
                    name: `${s.name}（${s.labeled} 标签）`,
                    color: splitColors[s.id],
                    points: data.curves[s.id].map((p) => ({
                      x: p.progressPercent,
                      y: p[`${method}_${metric}`],
                    })),
                  }))
            }
          />
        ))}
      </div>
      <p className="l5-note">
        图中各方法使用完全相同的题目顺序，最后一个点与结果表一致。曲线早期样本少，波动较大。跨划分比较使用已评估题目比例，训练集无标签题保留位置、跳过评分。
      </p>
      <section className="l5-panel">
        <h2>导出图表</h2>
        <div className="l5-chart-downloads">
          {[
            ["split_comparison", "三划分最终结果"],
            ["cumulative_train", "训练集四方法"],
            ["cumulative_dev", "验证集四方法"],
            ["cumulative_test", "测试集四方法"],
            ["three_splits_em", "三划分累计 EM"],
            ["three_splits_f1", "三划分累计 F1"],
          ].map(([id, label]) => (
            <div key={id}>
              <span>{label}</span>
              <a href={`/lab05/charts/${id}.png`} download>
                PNG ↗
              </a>
              <a href={`/lab05/charts/${id}.svg`} download>
                SVG ↗
              </a>
            </div>
          ))}
        </div>
        <a className="l5-inline-link" href="/lab05/curves.csv" download>
          下载全部曲线原始数据 CSV ↗
        </a>
      </section>
    </>
  );
}
