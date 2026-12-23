from pathlib import Path
import importlib.util, sys, shutil
import pdf2image
ROOT=Path(__file__).resolve().parent.parent
SKILL=Path(r'C:/Users/LEGION/.codex/plugins/cache/openai-primary-runtime/documents/26.1123.11515/skills/documents/render_docx.py')
DEP=Path(r'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies')
POPPLER=next(p for p in [DEP/'native/poppler/bin',DEP/'native/poppler/Library/bin'] if (p/'pdftoppm.exe').is_file())
PDF=ROOT/'核验/report_word_20261222.pdf'
assert PDF.is_file() and PDF.stat().st_size>0
spec=importlib.util.spec_from_file_location('packaged_render_docx',SKILL)
renderer=importlib.util.module_from_spec(spec);spec.loader.exec_module(renderer)
def use_word_pdf(doc_path,user_profile,convert_tmp_dir,stem,verbose):
    destination=Path(convert_tmp_dir)/(stem+'.pdf')
    shutil.copyfile(PDF,destination)
    return str(destination),'Rendered with installed Microsoft Word COM; rasterization uses bundled render_docx.py and Poppler.'
renderer.convert_to_pdf=use_word_pdf
original_convert=pdf2image.convert_from_path
original_info=pdf2image.pdfinfo_from_path
def convert(*args,**kwargs):
    kwargs['poppler_path']=str(POPPLER)
    return original_convert(*args,**kwargs)
def info(*args,**kwargs):
    kwargs['poppler_path']=str(POPPLER)
    return original_info(*args,**kwargs)
renderer.convert_from_path=convert
renderer.pdfinfo_from_path=info
sys.argv=[str(SKILL),str(ROOT/'低资源语言RAG课程实验报告.docx'),'--output_dir',str(ROOT/'核验/render_20261222'),'--dpi','150']
renderer.main()
print(info(str(PDF)))
