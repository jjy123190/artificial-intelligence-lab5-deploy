import { useEffect, useMemo, useState } from "react";
import type { Bundle, Corpus, SplitId } from "./types";
import { num } from "./types";
import { SplitPicker } from "./ResultsViews";
let corpusCache: Promise<Corpus> | undefined;
function getCorpus() {
  if (!corpusCache)
    corpusCache = fetch("/lab05/corpus.json")
      .then((r) => {
        if (!r.ok) throw new Error("来源文档读取失败");
        return r.json() as Promise<Corpus>;
      })
      .catch((e) => {
        corpusCache = undefined;
        throw e;
      });
  return corpusCache;
}
export default function CaseView({ data }: { data: Bundle }) {
  const [split, setSplit] = useState<SplitId>("test");
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [selected, setSelected] = useState("");
  const [corpus, setCorpus] = useState<Corpus | null>(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    let live = true;
    setError("");
    void getCorpus()
      .then((d) => {
        if (live) setCorpus(d);
      })
      .catch(() => {
        if (live) setError("证据文档暂时未能载入，请重试。");
      });
    return () => {
      live = false;
    };
  }, [retry]);
  const cases = useMemo(
    () =>
      data.cases.filter(
        (c) =>
          c.split === split &&
          (filter === "all" ||
            (filter === "improvedB" && c.improvedVsB) ||
            (filter === "improvedC" && c.improvedVsC) ||
            (filter === "miss" && c.answers.C_plus.em === 0) ||
            (filter === "retrievalMiss" &&
              c.answers.C_plus.goldInTop3 === false)) &&
          `${c.key} ${c.question} ${c.questionMt ?? ""} ${c.goldTitle} ${c.references.join(" ")}`
            .toLocaleLowerCase()
            .includes(search.toLocaleLowerCase().trim()),
      ),
    [data, split, filter, search],
  );
  const current = cases.find((c) => c.key === selected) ?? cases[0];
  return (
    <>
      <div className="l5-toolbar">
        <SplitPicker data={data} value={split} onChange={setSplit} />
        <span className="l5-stamp">保存的真实预测 · {cases.length} 题</span>
      </div>
      <section className="l5-panel l5-case-controls">
        <label>
          查找题目
          <input
            type="search"
            aria-label="查找题目"
            placeholder="问题、编号或来源标题"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </label>
        <label>
          筛选案例
          <select
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            aria-label="筛选案例"
          >
            <option value="all">全部问题</option>
            <option value="improvedB">C＋ 相对 B 由错变对</option>
            <option value="improvedC">C＋ 相对 C 由错变对</option>
            <option value="miss">C＋ 未完全匹配</option>
            <option value="retrievalMiss">C＋ 来源文档未进入 Top 3</option>
          </select>
        </label>
        <label className="l5-case-selector">
          选择问题
          <select
            value={current?.key ?? ""}
            onChange={(e) => setSelected(e.target.value)}
            aria-label="选择问题"
            disabled={!cases.length}
          >
            {cases.map((c) => (
              <option value={c.key} key={c.key}>
                {c.key} · {c.question}
              </option>
            ))}
          </select>
        </label>
      </section>
      {!current ? (
        <div className="l5-empty">
          <h3>没有符合条件的题目</h3>
          <p>调整筛选条件或清空搜索后查看。</p>
          <button
            className="button secondary"
            onClick={() => {
              setSearch("");
              setFilter("all");
            }}
          >
            清空筛选
          </button>
        </div>
      ) : (
        <>
          <section className="l5-panel l5-question">
            <span className="l5-eyebrow">{current.key} · 豪萨语问题</span>
            <h2 lang="ha">{current.question}</h2>
            {current.questionMt && (
              <p lang="en">
                <span>问题机译：</span>
                {current.questionMt}
              </p>
            )}
            <div className="l5-reference">
              <span>参考答案别名</span>
              <strong lang="ha">
                {current.references.length
                  ? current.references.join(" / ")
                  : "无豪萨语标签，本题不计入 EM/F1"}
              </strong>
              <small>标注来源：{current.goldTitle}</small>
            </div>
          </section>
          <section className="l5-answer-grid" aria-label="四种方法的逐题回答">
            {data.methods.map((m) => {
              const answer = current.answers[m.id];
              return (
                <article
                  key={m.id}
                  className={`l5-answer ${answer.em === 1 ? "l5-answer-hit" : ""}`}
                >
                  <div className="l5-answer-heading">
                    <h3>
                      <i className="l5-dot" style={{ background: m.color }} />
                      {m.name}
                    </h3>
                    <span className="l5-score-tag">
                      {answer.em === null
                        ? "未评分"
                        : answer.em === 1
                          ? "EM 命中"
                          : "EM 未命中"}
                    </span>
                  </div>
                  <p className="l5-answer-text" lang="ha">
                    {answer.answer || "（空答）"}
                  </p>
                  {answer.answerEn && (
                    <p className="l5-answer-english" lang="en">
                      英文回答：{answer.answerEn}
                    </p>
                  )}
                  <div className="l5-answer-meta">
                    <span>
                      F1 {answer.f1 === null ? "—" : num(answer.f1, 4)}
                    </span>
                    <span>
                      {answer.goldInTop3 === null
                        ? "直接生成"
                        : answer.goldInTop3
                          ? "来源文档已检索"
                          : "来源文档未检索"}
                    </span>
                    {answer.nameProtection && <span>名称保护</span>}
                  </div>
                  {answer.retrieved.length > 0 && (
                    <details className="l5-evidence">
                      <summary>查看前三篇来源文档</summary>
                      <p className="l5-note">
                        以下展示完整来源文本；实际生成输入采用固定 token
                        预算下的文档前缀。
                        {m.id === "B"
                          ? "此处为固定豪萨语机译版本。"
                          : "此处为英文证据版本。"}
                      </p>
                      {error ? (
                        <p role="alert">
                          {error}
                          <button
                            className="button secondary"
                            onClick={() => setRetry((v) => v + 1)}
                          >
                            重试证据
                          </button>
                        </p>
                      ) : !corpus ? (
                        <p role="status">正在读取证据…</p>
                      ) : (
                        answer.retrieved.map((id, i) => {
                          const doc = corpus[id];
                          return (
                            <details key={id} className="l5-source">
                              <summary>
                                {i + 1}.{" "}
                                {doc
                                  ? m.id === "B"
                                    ? doc.titleHa
                                    : doc.title
                                  : id}
                                {id === current.goldDocId && (
                                  <span> · 标注来源</span>
                                )}
                                {answer.cited.includes(id) && (
                                  <span> · 已引用</span>
                                )}
                              </summary>
                              <p lang={m.id === "B" ? "ha" : "en"}>
                                {doc
                                  ? m.id === "B"
                                    ? doc.textHa
                                    : doc.text
                                  : "未找到对应文档。"}
                              </p>
                            </details>
                          );
                        })
                      )}
                    </details>
                  )}
                </article>
              );
            })}
          </section>
        </>
      )}
      <p className="l5-note">
        EM
        未命中可能来自事实错误、答案范围或翻译表达差异，需要结合问题与证据判读。逐题预测与标准评分可完整下载。
      </p>
      <div className="l5-downloads">
        <a href="/lab05/scores.jsonl" download>
          下载逐题预测与评分 JSONL ↗
        </a>
      </div>
    </>
  );
}
