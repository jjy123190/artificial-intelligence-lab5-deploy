import type { Bundle } from "./types";
import { num } from "./types";
export function Protocol({ data }: { data: Bundle }) {
  return (
    <>
      <p className="l5-intro">
        围绕豪萨语短答案问答，比较模型已有知识、豪萨语检索、翻译后英文检索，以及短答整理与名称保护的增量。
      </p>
      <section className="l5-method-flow" aria-label="四方法流程">
        {data.methods.map((m, i) => (
          <article className="l5-panel" key={m.id}>
            <span className="l5-step" style={{ color: m.color }}>
              0{i + 1}
            </span>
            <h2>{m.name}</h2>
            <p>{m.description}</p>
          </article>
        ))}
      </section>
      <section className="l5-panel">
        <h2>数据与评估口径</h2>
        <div className="l5-table-wrap">
          <table className="l5-table">
            <thead>
              <tr>
                <th>数据划分</th>
                <th>输入题数</th>
                <th>EM/F1 分母</th>
                <th>来源组数</th>
              </tr>
            </thead>
            <tbody>
              {data.splits.map((s) => (
                <tr key={s.id}>
                  <th>{s.name}</th>
                  <td>{s.total}</td>
                  <td>{s.labeled}</td>
                  <td>{s.groups}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <dl className="l5-definition-list">
          <div>
            <dt>生成模型</dt>
            <dd>
              {data.model}，冻结参数；本轮 A/B
              完整重放原验证实验的提示词与生成配置。
            </dd>
          </div>
          <div>
            <dt>检索</dt>
            <dd>
              固定 multilingual-e5-small；705 篇对应来源文档。B
              使用豪萨语机译文库，C 与 C＋使用英文文库；取前三篇证据。
            </dd>
          </div>
          <div>
            <dt>A/B 生成预算</dt>
            <dd>
              上下文 4096 tokens，输出最多 128 tokens，证据正文合计最多 1536
              个实际 Gemma tokens。temperature=0，seed={data.seed}。
            </dd>
          </div>
          <div>
            <dt>EM / F1</dt>
            <dd>
              先做 NFKC、大小写及标点规范化，再与豪萨语参考别名比较。EM
              取最佳完全匹配，F1 取最佳词项重叠；空答计零，无标签题跳过评分。
            </dd>
          </div>
          <div>
            <dt>不确定性</dt>
            <dd>
              同题成对比较，按问题来源组重采样 10,000 次，报告百分位 95% 区间。
            </dd>
          </div>
          <div>
            <dt>数据使用历史</dt>
            <dd>
              验证集用于开发与方案选择。C＋ 在阶段十六测试前冻结；本轮补齐 A/B
              的测试与训练划分预测，未按测试结果调整方法。
            </dd>
          </div>
          <div>
            <dt>事实性评价</dt>
            <dd>
              目前提供答案匹配、检索与引用信息。独立事实判定指标 H_auto
              尚未计算。
            </dd>
          </div>
        </dl>
      </section>
      <details className="l5-panel l5-audit">
        <summary>复现记录与数据核验</summary>
        <p>
          全部 12 组评估使用各划分相同题目集合，曲线终点与结果表一致；原有 C/C＋
          结果和验证集 A/B 结果已逐题复核。
        </p>
        <dl className="l5-definition-list">
          <div>
            <dt>新增预测</dt>
            <dd>
              {data.audit.newGenerationRows} 条，对应{" "}
              {data.audit.newUniqueCalls}{" "}
              次独立生成调用；完全相同请求复用已保存输出。
            </dd>
          </div>
          <div>
            <dt>封存时间</dt>
            <dd>{data.audit.newPredictionsSealedAt}</dd>
          </div>
          <div>
            <dt>预测 SHA-256</dt>
            <dd className="l5-hash">{data.audit.newPredictionsSHA256}</dd>
          </div>
          <div>
            <dt>冻结配置 SHA-256</dt>
            <dd className="l5-hash">{data.audit.freezeSHA256}</dd>
          </div>
        </dl>
      </details>
      <div className="l5-downloads">
        <a href="/lab05/PROTOCOL.md" download>
          评估方案
        </a>
        <a href="/lab05/audit.json" download>
          数据核验记录
        </a>
        <a href="/lab05/experiment.json" download>
          完整实验数据
        </a>
        <a href="/lab05/scores.jsonl" download>
          逐题预测
        </a>
      </div>
    </>
  );
}
export function Improvements({ data }: { data: Bundle }) {
  const rows = data.summary.filter(
    (r) => r.split === "test" && r.method !== "A",
  );
  const cp = rows.find((r) => r.method === "C_plus")!;
  const pair = data.paired.find(
    (p) => p.split === "test" && p.method === "C_plus" && p.reference === "C",
  )!;
  return (
    <>
      <p className="l5-intro">
        C＋ 在测试集答对 {cp.emCount}/{cp.labeled} 题。剩余{" "}
        {cp.labeled - cp.emCount} 个 EM
        未命中案例，可先按检索来源和答案表达两条线排查。
      </p>
      <section className="l5-panel">
        <h2>测试集的可观察问题</h2>
        <div className="l5-table-wrap">
          <table className="l5-table">
            <thead>
              <tr>
                <th>方法</th>
                <th>来源未检索且 EM 未命中</th>
                <th>来源已检索但 EM 未命中</th>
                <th>部分词项匹配但未 EM</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.method}>
                  <th>{data.methods.find((m) => m.id === r.method)!.short}</th>
                  <td>{r.retrievalMissEMMiss}</td>
                  <td>{r.retrievedButEMMiss}</td>
                  <td>{r.partialOverlapMiss}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="l5-note">
          前两列按来源文档是否进入 Top 3 划分 EM 失败题，合计等于各方法的 EM
          未命中数。最后一列是另一视角，与前两列存在交集；来源文档已检索也不代表答案段落进入了截断后的提示词。
        </p>
      </section>
      <div className="l5-improvement-list">
        <article className="l5-panel">
          <span className="l5-eyebrow">优先 01 · 证据利用</span>
          <h2>把有限证据预算用在相关段落上</h2>
          <p>
            C＋ 有 {cp.retrievedButEMMiss}{" "}
            题已检索到标注来源文档，仍未完全匹配。先核查实际提示词是否包含答案所在段落，再对比文档前缀与问题相关片段。
          </p>
          <p className="l5-note">
            在训练集内部按来源组划分开发验证，保持总 token 预算和 Top 3
            来源条件一致，记录 EM/F1、答案段落覆盖与耗时。
          </p>
        </article>
        <article className="l5-panel">
          <span className="l5-eyebrow">优先 02 · 翻译与短答</span>
          <h2>按人名、数字和关系词定位错误</h2>
          <p>
            C＋ 的 {cp.partialOverlapMiss}{" "}
            题部分词项匹配可用于检查答案范围。针对否定、时间、单位、专名拼写和豪萨语表达分别标注，再验证局部规则。
          </p>
          <p className="l5-note">
            当前 C＋ 相对 C 的 F1 在 {pair.f1Gains} 题提高、{pair.f1Losses}{" "}
            题下降。名称保护与短答整理的独立贡献，仍需固定流程下的消融对比。
          </p>
        </article>
        <article className="l5-panel">
          <span className="l5-eyebrow">优先 03 · 验证与成本</span>
          <h2>补充事实性判读与独立验证</h2>
          <p>
            用人工抽检区分事实错误、合理别名和翻译偏差，再检查自动事实判定器的一致性。C＋
            增加 {cp.extraCalls} 次调用、{num(cp.extraGenerationSeconds)}{" "}
            秒生成耗时，可进一步比较触发范围与准确率收益。
          </p>
          <p className="l5-note">
            本次测试集已完成评估。后续参数选择在训练集内部进行，新的方法结论需要独立保留集确认。
          </p>
        </article>
      </div>
      <a className="l5-inline-link" href="#/labs/lab05/cases">
        进入逐题案例核查 →
      </a>
    </>
  );
}
