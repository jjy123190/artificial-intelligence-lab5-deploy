"""Recompute frozen stage18 scores offline; stdlib by default, NumPy for --bootstrap.
This checks cached predictions and references, not model inference or factual truth.
"""
from pathlib import Path
from collections import Counter
import argparse, csv, hashlib, json, math, unicodedata

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "数据/四方法补测_20261222"
EVIDENCE = BASE / "数据/阶段十八封存"
METHODS = ("A", "B", "C", "C_plus")
PAIRS = (("B", "A"), ("C", "B"), ("C_plus", "B"), ("C_plus", "C"))

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def same(actual, expected, where):
    if expected is None or isinstance(expected, (str, bool)):
        require(actual == expected, where + ": value mismatch")
    elif isinstance(expected, (int, float)):
        require(actual is not None and math.isclose(float(actual), expected, rel_tol=1e-11, abs_tol=1e-11), where + ": numeric mismatch")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), where + ": list size mismatch")
        for i, (a, e) in enumerate(zip(actual, expected)):
            same(a, e, where + "/" + str(i))
    elif isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), where + ": fields mismatch")
        for key, value in expected.items():
            same(actual[key], value, where + "/" + key)

def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join("".join(" " if unicodedata.category(c).startswith(("P", "S")) else c for c in text).split())

def metric(answer, references, abstain):
    if not references:
        return None, None
    if abstain:
        return 0, 0.0
    pred = normalize(answer)
    tokens = pred.split()
    best = 0.0
    for reference in references:
        gold = normalize(reference).split()
        overlap = sum((Counter(tokens) & Counter(gold)).values())
        best = max(best, 2 * overlap / (len(tokens) + len(gold)) if tokens and gold else 0.0)
    return int(bool(pred) and any(pred == normalize(ref) for ref in references)), best

def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def check_csv(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        actual = list(csv.DictReader(stream))
    require(len(actual) == len(expected), path.name + ": row count mismatch")
    for i, (stored, calculated) in enumerate(zip(actual, expected)):
        for key, value in calculated.items():
            text = stored[key]
            decoded = None if value is None else json.loads(text) if isinstance(value, list) else float(text) if isinstance(value, (float, int)) else text
            same(decoded, value, path.name + "/" + str(i) + "/" + key)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BASE / "复现/阶段十八复算结果")
    parser.add_argument("--bootstrap", action="store_true", help="Recompute all 12 paired 95%% intervals; requires NumPy, 10000 draws, seed 20261219.")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    require(out not in (BASE.resolve(), DATA.resolve(), EVIDENCE.resolve()), "Choose a dedicated output directory.")
    require(DATA.resolve() not in out.parents and EVIDENCE.resolve() not in out.parents, "Output must be outside the frozen input folders.")
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_json(BASE / "核验/input_manifest_stage18.json")
    for record in manifest["files"]:
        target = (BASE / record["path"]).resolve()
        require(BASE.resolve() in target.parents, "Input path escapes package")
        require(target.is_file() and sha(target) == record["sha256"], "Input digest mismatch: " + record["path"])
    exp = read_json(DATA / "experiment.json")
    scores = read_rows(DATA / "scores.jsonl")
    cases = {r["key"]: r for r in exp["cases"]}
    require(len(cases) == len(exp["cases"]) == 674, "Expected 674 distinct questions")
    require(len(scores) == 2696, "Expected 2696 predictions")
    index = {(r["split"], r["method"], r["key"]): r for r in scores}
    require(len(index) == len(scores), "Duplicate prediction")
    corpus_data = read_json(DATA / "corpus.json")
    corpus = corpus_data if isinstance(corpus_data, dict) else {r["docId"]: r for r in corpus_data}
    # Each saved score is recomputed from text, references, and the frozen answered flag.
    for row in scores:
        case = cases[row["key"]]
        require(row["split"] == case["split"] and row["group"] == case["group"] and row["question"] == case["question"], "Prediction/reference identity mismatch")
        em, f1 = metric(row["answer"], case["references"], abstain=not row["answered"])
        same(row["em"], em, row["key"] + " EM")
        same(row["f1"], f1, row["key"] + " F1")
        require(row["hasLabel"] == bool(case["references"]), "Label mask mismatch")
        retrieval = None if row["method"] == "A" else case["goldDocId"] in row["retrieved"]
        same(row["goldInTop3"], retrieval, row["key"] + " retrieval")
        for key, value in case["answers"][row["method"]].items():
            same(row[key], value, row["key"] + " case/" + key)
        require(len(row["retrieved"]) <= 3, "More than Top3 retrieved documents")
        require(all(doc_id in corpus for doc_id in row["retrieved"]), "Unknown retrieved document")
    summary, curves, all_curves, paired = [], {}, [], []
    population = {(r["split"], r["method"]): r for r in exp["audit"]["samePopulation"]}
    split_groups = {}
    for split in exp["splits"]:
        sid = split["id"]
        keys = sorted((k for k, c in cases.items() if c["split"] == sid), key=lambda k: int(k.rsplit(":", 1)[1]))
        groups = sorted({cases[k]["group"] for k in keys})
        split_groups[sid] = set(groups)
        require(len(keys) == split["total"] and len(groups) == split["groups"], sid + ": population size mismatch")
        require(sum(bool(cases[k]["references"]) for k in keys) == split["labeled"], sid + ": labeled size mismatch")
        digest = hashlib.sha256(json.dumps(keys, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        for method in METHODS:
            rows = [r for r in scores if r["split"] == sid and r["method"] == method]
            require(len(rows) == len(keys) and {r["key"] for r in rows} == set(keys), "Unpaired population: " + sid + method)
            require(population[sid, method]["orderedKeysSha256"] == digest, "Question ordering digest mismatch")
            valid = [r for r in rows if r["hasLabel"]]
            hits = sum(r["em"] for r in valid)
            answered = sum(r["answeredAuto"] for r in rows)
            retrieval = None if method == "A" else sum(r["goldInTop3"] for r in rows)
            calculated = dict(split=sid, method=method, total=len(rows), labeled=len(valid), emCount=hits, emPercent=100*hits/len(valid), f1=sum(r["f1"] for r in valid)/len(valid), answeredAuto=answered, coveragePercent=100*answered/len(rows), retrievalHits3=retrieval, retrievalRecall3=None if retrieval is None else 100*retrieval/len(rows), uniqueCalls=len({request for r in rows for request in r["requestIds"]}), extraCalls=len({r["requestIds"][-1] for r in rows if r["extraRequest"]}), extraGenerationSeconds=sum({r["requestIds"][-1]: r["extraGenerationSeconds"] for r in rows if r["extraRequest"]}.values()), missingLabels=len(rows)-len(valid), retrievalMissEMMiss=None if method == "A" else sum(r["em"] == 0 and r["goldInTop3"] is False for r in valid), retrievedButEMMiss=None if method == "A" else sum(r["em"] == 0 and r["goldInTop3"] is True for r in valid), partialOverlapMiss=sum(r["em"] == 0 and r["f1"] > 0 for r in valid), noOverlapMiss=sum(r["em"] == 0 and r["f1"] == 0 for r in valid))
            stored = next(r for r in exp["summary"] if (r["split"], r["method"]) == (sid, method))
            same(calculated, stored, sid + "/" + method + " summary")
            summary.append(calculated)
        cumulative = {method: [0, 0.0] for method in METHODS}
        count = 0
        curves[sid] = []
        for position, key in enumerate(keys, 1):
            labeled = bool(cases[key]["references"])
            count += int(labeled)
            point = dict(position=position, key=key, labeledSoFar=count, progressPercent=100*position/len(keys))
            for method in METHODS:
                row = index[sid, method, key]
                if labeled:
                    cumulative[method][0] += row["em"]
                    cumulative[method][1] += row["f1"]
                point[method+"_EM"] = 100*cumulative[method][0]/count if count else None
                point[method+"_F1"] = cumulative[method][1]/count if count else None
            curves[sid].append(point)
            all_curves.append(dict(split=sid, **point))
        same(curves[sid], exp["curves"][sid], sid + " curves")
        if args.bootstrap:
            try:
                import numpy as np
            except ImportError as error:
                raise SystemExit("--bootstrap needs NumPy. Default recomputation uses only the Python standard library.") from error
            draws = np.random.default_rng(20261219).integers(0, len(groups), size=(10000, len(groups)))
        for method, reference in PAIRS:
            values, diffs = [], []
            for group in groups:
                members = [k for k in keys if cases[k]["group"] == group and cases[k]["references"]]
                delta = [(index[sid, method, k]["em"]-index[sid, reference, k]["em"], index[sid, method, k]["f1"]-index[sid, reference, k]["f1"]) for k in members]
                diffs.extend(delta)
                values.append([len(delta), sum(v[0] for v in delta), sum(v[1] for v in delta)])
            total = [sum(r[column] for r in values) for column in range(3)]
            calculated = dict(split=sid, method=method, reference=reference, emDeltaPP=100*total[1]/total[0], f1Delta=total[2]/total[0], emGains=sum(v[0]>0 for v in diffs), emLosses=sum(v[0]<0 for v in diffs), f1Gains=sum(v[1]>1e-12 for v in diffs), f1Losses=sum(v[1]<-1e-12 for v in diffs), groups=len(groups), replicates=10000, seed=20261219)
            stored = next(r for r in exp["paired"] if (r["split"], r["method"], r["reference"]) == (sid, method, reference))
            for key, value in calculated.items():
                same(value, stored[key], sid + " paired/" + key)
            if args.bootstrap:
                arr = np.array(values, float)
                sums = arr[draws].sum(axis=1)
                keep = sums[:, 0] > 0
                calculated["emCI95"] = np.quantile(100*sums[keep, 1]/sums[keep, 0], [.025, .975]).tolist()
                calculated["f1CI95"] = np.quantile(sums[keep, 2]/sums[keep, 0], [.025, .975]).tolist()
                for key in ("emCI95", "f1CI95"):
                    same(calculated[key], stored[key], sid + " bootstrap/" + key)
            calculated["intervalRecomputed"] = args.bootstrap
            paired.append(calculated)
    for i, a in enumerate(split_groups):
        for b in list(split_groups)[i+1:]:
            require(not split_groups[a] & split_groups[b], "Article group leakage: " + a + "/" + b)
    same(exp["audit"], read_json(DATA / "audit.json"), "audit export")
    check_csv(DATA / "summary.csv", summary)
    check_csv(DATA / "curves.csv", all_curves)
    check_csv(DATA / "paired.csv", exp["paired"])
    seal = read_json(EVIDENCE / "prediction_seal.json")
    raw = read_rows(EVIDENCE / "predictions.jsonl")
    require(sha(EVIDENCE / "predictions.jsonl") == seal["sha256"] == exp["audit"]["newPredictionsSHA256"], "Sealed prediction digest mismatch")
    require(sha(EVIDENCE / "freeze.json") == seal["freeze_sha256"] == exp["audit"]["freezeSHA256"], "Frozen configuration digest mismatch")
    require(len(raw) == seal["rows"] == 956 and len({r["request_id"] for r in raw}) == seal["unique_calls"] == 954, "Sealed prediction count mismatch")
    for row in raw:
        method = {"A_native": "A", "B_monolingual": "B"}[row["arm"]]
        exported = index[row["split"], method, row["key"]]
        for source, target in (("answer_ha", "answer"), ("answered", "answered"), ("group", "group"), ("question", "question"), ("retrieved_doc_ids", "retrieved")):
            same(row[source], exported[target], row["key"] + " raw/" + source)
        require(exported["requestIds"] == [row["request_id"]], "Request ID changed")
        require(row["labels_used"] is False and row["H_auto"] is None, "Unexpected label or fact-evaluation claim")
    save_csv(out / "summary.csv", summary)
    save_csv(out / "curves.csv", all_curves)
    save_json(out / "paired_recomputed.json", paired)
    result = dict(status="passed", input_hashes_checked=len(manifest["files"]), prediction_scores_recomputed=len(scores), questions=674, split_questions={s["id"]: s["total"] for s in exp["splits"]}, split_labeled={s["id"]: s["labeled"] for s in exp["splits"]}, summary_rows=len(summary), curve_positions=len(all_curves), paired_comparisons=len(paired), bootstrap_intervals_recomputed=12 if args.bootstrap else 0, bootstrap_intervals_integrity_checked=12, bootstrap_replicates=10000 if args.bootstrap else 0, seed=20261219, raw_prediction_rows=956, unique_new_calls=954, source_schema_valid=sum(bool(r["parsed"]["schema_valid"]) for r in raw), source_truncated=sum(r.get("usage", {}).get("done_reason") == "length" for r in raw), all_raw_rows_retained=True, article_groups_disjoint=True, model_calls=0, network_calls=0, independently_validated_factuality=False, limits=["Recomputes frozen cached predictions; does not regenerate outputs or retrain models.", "EM/F1 measure text matching. No new human judgments or H_auto are produced.", "Curves follow fixed question order and are not optimization/epoch learning curves.", "Dev was used for development; Test had already been evaluated before the A/B supplement."])
    save_json(out / "verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
