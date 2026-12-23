from pathlib import Path
import json, math, re, hashlib, zipfile
import xml.etree.ElementTree as ET
from datetime import datetime

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '课程作业交付_20261219' / '数据' / '四方法补测_20261222' / 'experiment.json'
PPT = ROOT / '豪萨语RAG实验汇报.pptx'
PDF = ROOT / '豪萨语RAG实验汇报.pdf'
E = json.loads((ROOT/'assets/experiment.json').read_text(encoding='utf-8-sig'))
META = json.loads((ROOT/'slide_metadata.json').read_text(encoding='utf-8-sig'))
COM = json.loads((ROOT/'powerpoint_validation.json').read_text(encoding='utf-8-sig'))
NS = {'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
checks = []
def check(name, passed, **detail):
    checks.append({'check':name,'passed':bool(passed),**detail})
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(text):
    return re.sub(r'\s+', '', text)
def texts(root):
    return [x.text or '' for x in root.findall('.//a:t',NS)]
def sequence(values, tokens):
    n = len(values)
    return any(tokens[i:i+n] == values for i in range(len(tokens)-n+1))

with zipfile.ZipFile(PPT) as z:
    names = z.namelist()
    slide_paths = sorted((n for n in names if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)),key=lambda s:int(re.search(r'(\d+)\.xml',s)[1]))
    note_paths = sorted((n for n in names if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',n)),key=lambda s:int(re.search(r'(\d+)\.xml',s)[1]))
    slide_roots = [ET.fromstring(z.read(n)) for n in slide_paths]
    tokens = [texts(r) for r in slide_roots]
    page_text = ['\n'.join(t) for t in tokens]
    notes = [norm(''.join(texts(ET.fromstring(z.read(n))))) for n in note_paths]
    check('slide_count',len(slide_paths)==20,count=len(slide_paths))
    check('speaker_notes_count',len(note_paths)==20,count=len(note_paths))
    check('speaker_notes_match_metadata',len(notes)==len(META['meta']) and all(norm(m['notes']) in n for m,n in zip(META['meta'],notes)))
    size = ET.fromstring(z.read('ppt/presentation.xml')).find('p:sldSz',NS)
    width,height = int(size.get('cx')),int(size.get('cy'))
    check('widescreen_16_9',width*9==height*16,width_emu=width,height_emu=height)
    native_counts = [sum(any(t.strip() for t in texts(s)) for s in r.findall('.//p:sp',NS)) for r in slide_roots]
    picture_count = sum(len(r.findall('.//p:pic',NS)) for r in slide_roots)
    check('editable_native_text',sum(native_counts)==COM['nativeTextBoxes'] and min(native_counts)>=5,total=sum(native_counts),by_slide=native_counts,pictures=picture_count)
    all_table_rows = []
    for row in E['summary']:
        expected = [f"{row['emCount']} / {row['labeled']}",f"{row['emPercent']:.2f}",f"{row['f1']:.4f}",'—' if row['retrievalRecall3'] is None else f"{row['retrievalRecall3']:.2f}"]
        ok = sequence(expected,tokens[18])
        all_table_rows.append({'split':row['split'],'method':row['method'],'passed':ok,'values':expected})
    check('appendix_12_result_rows',all(r['passed'] for r in all_table_rows),rows=all_table_rows)
    main_rows = []
    for row in E['summary']:
        if row['split'] != 'test':
            continue
        expected = [f"{row['emPercent']:.2f}%",str(row['emCount']),f"{row['f1']:.4f}"]
        main_rows.append({'method':row['method'],'passed':sequence(expected,tokens[8]),'values':expected})
    check('main_test_results',all(r['passed'] for r in main_rows),rows=main_rows)
    paired = next(r for r in E['paired'] if r['split']=='test' and r['method']=='C_plus' and r['reference']=='C')
    cp = next(r for r in E['summary'] if r['split']=='test' and r['method']=='C_plus')
    c = next(r for r in E['summary'] if r['split']=='test' and r['method']=='C')
    summary_values = [f"{cp['emPercent']:.2f}%",f"{cp['f1']:.4f}",str(cp['emCount']-c['emCount']),f"{paired['emDeltaPP']:.2f}"]
    check('cover_summary',all(x in page_text[0] for x in summary_values))
    cost_values = [str(cp['extraCalls']),f"{cp['extraGenerationSeconds']:.2f}",f"EM：{paired['emGains']} 提升 / {paired['emLosses']} 退步",f"F1：{paired['f1Gains']} 提升 / {paired['f1Losses']} 退步"]
    check('paired_gains_and_call_cost',all(x in page_text[9] for x in cost_values))
    ci_values = [f"{paired['emCI95'][0]:.2f}",f"{paired['emCI95'][1]:.2f}",f"{paired['f1CI95'][0]:.4f}",f"{paired['f1CI95'][1]:.4f}"]
    check('paired_interval_in_notes',all(x in notes[9] for x in ci_values),em_95ci=paired['emCI95'],f1_95ci=paired['f1CI95'])

curve_checks = []
for row in E['summary']:
    end = E['curves'][row['split']][-1]
    ok = math.isclose(end[row['method']+'_EM'],row['emPercent'],rel_tol=1e-12,abs_tol=1e-12) and math.isclose(end[row['method']+'_F1'],row['f1'],rel_tol=1e-12,abs_tol=1e-12) and end['position']==row['total'] and end['labeledSoFar']==row['labeled']
    curve_checks.append({'split':row['split'],'method':row['method'],'passed':ok})
check('cumulative_curve_endpoints',all(r['passed'] for r in curve_checks),rows=curve_checks)
source_sha,copy_sha = sha(SOURCE),sha(ROOT/'assets/experiment.json')
check('input_copy_matches_sealed_data',source_sha==copy_sha,source=str(SOURCE),sha256=source_sha)
script = norm((ROOT/'汇报讲稿.md').read_text(encoding='utf-8-sig'))
check('standalone_script_contains_all_notes',all(norm(m['notes']) in script for m in META['meta']))
check('powerpoint_opened_all_slides',COM['slides']==20)
check('powerpoint_text_bounds',not COM['textBoundsWarnings'],warning_count=len(COM['textBoundsWarnings']))

pdf_pages = None
pdf_reader = None
try:
    import pymupdf
    with pymupdf.open(PDF) as pdf:
        pdf_pages = len(pdf)
        pdf_reader = 'PyMuPDF'
        check('pdf_page_dimensions',all(math.isclose(p.rect.width/p.rect.height,16/9,rel_tol=1e-6) for p in pdf))
except ImportError:
    try:
        from pypdf import PdfReader
        pdf_pages = len(PdfReader(str(PDF)).pages)
        pdf_reader = 'pypdf'
    except ImportError:
        pdf_reader = 'unavailable'
check('pdf_page_count',pdf_pages==20,pages=pdf_pages,reader=pdf_reader)
preview_files = list((ROOT/'PowerPoint预览').glob('*.PNG'))
check('powerpoint_exported_previews',len(preview_files)==20,count=len(preview_files))
outputs = []
for name in ['豪萨语RAG实验汇报.pptx','豪萨语RAG实验汇报.pdf','汇报讲稿.md','README.md','预览/overview.png']:
    path = ROOT/name
    exists = path.is_file() and path.stat().st_size>0
    check('output_file_exists:'+name,exists)
    outputs.append({'path':str(path),'bytes':path.stat().st_size if exists else 0,'sha256':sha(path) if exists else None})
report = {'checked_at':datetime.now().astimezone().isoformat(),'passed':all(c['passed'] for c in checks),'checks':checks,'outputs':outputs}
(ROOT/'artifact_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'passed':report['passed'],'checks':len(checks),'failures':[c for c in checks if not c['passed']],'slides':len(slide_paths),'notes':len(note_paths),'nativeTextBoxes':sum(native_counts),'pdfPages':pdf_pages,'validation':str(ROOT/'artifact_validation.json')},ensure_ascii=False,indent=2))
if not report['passed']:
    raise SystemExit(1)
