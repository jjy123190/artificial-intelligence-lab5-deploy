import { useEffect, useState } from "react";
import { ArrowLeft, ArrowRight } from "@phosphor-icons/react";
import type { CourseLab } from "../types";
import { labHref } from "../routes";
import type { Bundle } from "../lab-five/types";
import { Comparison, Curves } from "../lab-five/ResultsViews";
import CaseView from "../lab-five/CaseView";
import { Protocol, Improvements } from "../lab-five/ProtocolViews";
import "../lab-five/lab-five.css";
let cached: Promise<Bundle> | undefined;
function getBundle() {
  if (!cached)
    cached = fetch("/lab05/experiment.json")
      .then(async (r) => {
        if (!r.ok) throw new Error(`实验数据读取失败（${r.status}）`);
        const data = (await r.json()) as Bundle;
        if (!data.audit?.passed || data.summary?.length !== 12)
          throw new Error("实验数据未通过完整性核验");
        return data;
      })
      .catch((e) => {
        cached = undefined;
        throw e;
      });
  return cached;
}
export default function LabFive({
  lab,
  moduleId,
  active,
}: {
  lab: CourseLab;
  moduleId: string;
  active: boolean;
}) {
  const [data, setData] = useState<Bundle | null>(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const module = lab.modules.find((m) => m.id === moduleId)!;
  useEffect(() => {
    if (!active || data) return;
    let live = true;
    setError("");
    void getBundle()
      .then((d) => {
        if (live) setData(d);
      })
      .catch((e) => {
        if (live) setError(String(e instanceof Error ? e.message : e));
      });
    return () => {
      live = false;
    };
  }, [active, data, retry]);
  return (
    <main
      id={active ? "main-content" : undefined}
      tabIndex={-1}
      className="page-shell course-shell lab-five"
    >
      <nav className="course-breadcrumb" aria-label="当前位置">
        <a href="#/home">
          <ArrowLeft size={16} />
          选择实验
        </a>
        <span>/</span>
        <a href={labHref("lab05")}>实验五</a>
        <span>/</span>
        <span>{module.title}</span>
      </nav>
      <header className="course-header l5-header">
        <div>
          <span className="l5-eyebrow">实验 05 · 豪萨语检索增强问答</span>
          <h1>{module.title}</h1>
          <p>{module.description}</p>
        </div>
        <a className="l5-top-download" href="/lab05/RESULTS.md" download>
          下载实验结果
          <ArrowRight size={16} />
        </a>
      </header>
      <nav className="l5-tabs" aria-label="实验五任务">
        {lab.modules.map((m) => (
          <a
            key={m.id}
            href={labHref("lab05", m.id)}
            aria-current={moduleId === m.id ? "page" : undefined}
          >
            {m.title}
          </a>
        ))}
      </nav>
      {error ? (
        <section className="error-banner" role="alert">
          <p>{error}</p>
          <button
            className="button secondary"
            onClick={() => setRetry((v) => v + 1)}
          >
            重新加载
          </button>
        </section>
      ) : !data ? (
        <div
          className="skeleton course-skeleton"
          aria-label="正在载入四方法实验数据"
        />
      ) : active ? (
        <div className="l5-content">
          {moduleId === "comparison" ? (
            <Comparison data={data} />
          ) : moduleId === "curves" ? (
            <Curves data={data} />
          ) : moduleId === "cases" ? (
            <CaseView data={data} />
          ) : moduleId === "protocol" ? (
            <Protocol data={data} />
          ) : (
            <Improvements data={data} />
          )}
        </div>
      ) : null}
    </main>
  );
}
