"""Re-run the saved writing detector without changing the installed skill."""
from pathlib import Path
import argparse, hashlib, importlib.util, json

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--skill-dir',type=Path,default=Path.home()/'.codex/skills/lieflat-less-ai-tone')
    args=ap.parse_args()
    base=Path(__file__).resolve().parents[1]
    report=base/'低资源语言RAG课程实验报告.md'
    review=base/'报告更新审阅_20261222'
    skill=args.skill_dir/'scripts/detect.py'
    spec=importlib.util.spec_from_file_location('writing_detector',skill)
    detector=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detector)
    docs=[(report.name,report.read_text(encoding='utf-8'))]
    def save(name,value):
        (review/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save('after.json',detector.measure_docs(docs))
    save('after_candidates.json',detector.extract_candidates(docs))
    detector.CAND_CAPS={k:10000 for k in detector.CAND_CAPS}
    full=detector.extract_candidates(docs)
    full['meta']['extraction_note']='Original CLI uniformly caps long reports at 60 rename and cohesion candidates. Caps expanded only in this process; skill source is unchanged.'
    full['meta']['report_sha256']=hashlib.sha256(report.read_bytes()).hexdigest()
    save('after_candidates_full.json',full)
    print(json.dumps({'status':'detected','full_candidates':full['meta'],'detector_sha256':hashlib.sha256(skill.read_bytes()).hexdigest()},ensure_ascii=False,indent=2))
if __name__=='__main__':
    main()
