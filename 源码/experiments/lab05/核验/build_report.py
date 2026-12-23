from pathlib import Path
import json, re
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent.parent
DATA=json.loads((ROOT/'核验/report_content.json').read_text(encoding='utf-8'))
STEM='低资源语言RAG课程实验报告'

# A restrained, high-resolution diagram that remains readable at report width.
img=Image.new('RGB',(2040,440),'white')
draw=ImageDraw.Draw(img)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',36)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',30)
boxes=[(20,28,470,220),(535,28,985,220),(1050,28,1500,220),(1565,28,2015,220)]
labels=[('共享语义编码','豪萨问题与英语文档'),('对比式文档重排','20 个候选选前 3 篇'),('答案生成','固定的 Gemma 模型'),('事实一致性校验','接受答案或拒答')]
for box,lines in zip(boxes,labels):
    draw.rounded_rectangle(box,radius=14,fill='#F5F5F5',outline='#606060',width=3)
    cx=(box[0]+box[2])/2
    for y,txt,ft in [(77,lines[0],font),(142,lines[1],small)]:
        draw.text((cx,y),txt,fill='black',font=ft,anchor='mm')
for left,right in zip(boxes,boxes[1:]):
    y=124;x1=left[2]+9;x2=right[0]-12
    draw.line((x1,y,x2,y),fill='#333333',width=4)
    draw.polygon([(x2,y),(x2-15,y-10),(x2-15,y+10)],fill='#333333')
draw.line([(1790,222),(1790,320),(1275,320),(1275,233)],fill='#555555',width=4)
draw.polygon([(1275,227),(1265,245),(1285,245)],fill='#555555')
draw.text((1450,376),'失败时反馈原因  最多修正一次',font=small,anchor='mm',fill='#333333')
imagepath=ROOT/'图表/系统流程.png'
imagepath.parent.mkdir(parents=True,exist_ok=True)
img.save(imagepath)

def cjk(run,fontname='宋体',size=None,bold=None):
    run.font.name='Calibri'
    if size:run.font.size=Pt(size)
    if bold is not None:run.bold=bold
    run.font.color.rgb=RGBColor(0,0,0)
    rp=run._element.get_or_add_rPr()
    fonts=rp.rFonts
    if fonts is None:
        fonts=OxmlElement('w:rFonts');rp.insert(0,fonts)
    fonts.set(qn('w:eastAsia'),fontname)
    lang=rp.find(qn('w:lang'))
    if lang is None:lang=OxmlElement('w:lang');rp.append(lang)
    lang.set(qn('w:eastAsia'),'zh-CN')
    return run

def setstyle(style,size,cjkfont='宋体',bold=False):
    style.font.name='Calibri';style.font.size=Pt(size);style.font.bold=bold
    style.font.color.rgb=RGBColor(0,0,0)
    style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),cjkfont)
    style.paragraph_format.widow_control=True
    # Prevent inherited decorative title borders.
    pp=style.element.get_or_add_pPr()
    for tag in ('w:pBdr','w:shd'):
        for item in pp.findall(qn(tag)):pp.remove(item)

doc=Document()
sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=Inches(.72);sec.bottom_margin=Inches(.70)
sec.left_margin=sec.right_margin=Inches(.85)
sec.header_distance=Inches(.30);sec.footer_distance=Inches(.32)
setstyle(doc.styles['Normal'],11.5)
pf=doc.styles['Normal'].paragraph_format
pf.line_spacing=1.20;pf.space_after=Pt(7)
setstyle(doc.styles['Title'],23,'黑体',True)
doc.styles['Title'].paragraph_format.space_after=Pt(18)
doc.styles['Title'].paragraph_format.line_spacing=1.18
setstyle(doc.styles['Heading 1'],17,'黑体',True)
doc.styles['Heading 1'].paragraph_format.space_before=Pt(0)
doc.styles['Heading 1'].paragraph_format.space_after=Pt(14)
setstyle(doc.styles['Heading 2'],12.5,'黑体',True)
doc.styles['Heading 2'].paragraph_format.space_before=Pt(9)
doc.styles['Heading 2'].paragraph_format.space_after=Pt(6)
setstyle(doc.styles['Caption'],10.5,'宋体')
doc.styles['Caption'].font.italic=False
doc.styles['Caption'].paragraph_format.space_before=Pt(4)
doc.styles['Caption'].paragraph_format.space_after=Pt(6)
doc.core_properties.title=DATA['title']
doc.core_properties.subject='人工智能课程实验报告'
doc.core_properties.author=''
doc.core_properties.keywords='豪萨语, RAG, 对比学习, 事实一致性'
head=sec.header.paragraphs[0];head.alignment=WD_ALIGN_PARAGRAPH.RIGHT
cjk(head.add_run('低资源语言问答实验报告'),size=9)
foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
cjk(foot.add_run('第 '),size=9)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE')
foot._p.append(field);cjk(foot.add_run(' 页'),size=9)
md=['# '+DATA['title'],'']

def table(block):
    cp=doc.add_paragraph(block['caption'],'Caption')
    cp.paragraph_format.keep_with_next=True
    t=doc.add_table(rows=1,cols=len(block['headers']))
    t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    props=t._tbl.tblPr
    width=props.find(qn('w:tblW'));width.set(qn('w:w'),'9792');width.set(qn('w:type'),'dxa')
    borders=OxmlElement('w:tblBorders')
    for side in ('top','left','bottom','right','insideH','insideV'):
        e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'C9C9C9');borders.append(e)
    props.append(borders)
    for col,w in zip(t.columns,block['widths']):col.width=Inches(w)
    trPr=t.rows[0]._tr.get_or_add_trPr();rep=OxmlElement('w:tblHeader');trPr.append(rep)
    rows=[block['headers']]+block['rows']
    numeric=block.get('key') in {'main','paired','cost','retrieval_current','old_3','old_4','old_5','old_6','errors'}
    assert abs(sum(block['widths'])-6.8)<.001, (block['caption'],block['widths'])
    for ridx,values in enumerate(rows):
        cells=t.rows[0].cells if ridx==0 else t.add_row().cells
        row=cells[0]._tc.getparent();rpr=row.find(qn('w:trPr'))
        if rpr is None:rpr=OxmlElement('w:trPr');row.insert(0,rpr)
        noSplit=OxmlElement('w:cantSplit');rpr.append(noSplit)
        for cidx,(cell,txt,w) in enumerate(zip(cells,values,block['widths'])):
            cell.width=Inches(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr=cell._tc.get_or_add_tcPr();margins=OxmlElement('w:tcMar')
            for side,val in [('top',65),('bottom',65),('left',85),('right',85)]:
                e=OxmlElement('w:'+side);e.set(qn('w:w'),str(val));e.set(qn('w:type'),'dxa');margins.append(e)
            tcpr.append(margins)
            if ridx==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'EEEEEE');tcpr.append(sh)
            p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0)
            p.paragraph_format.line_spacing=1.10
            p.paragraph_format.keep_with_next=(ridx==0)
            if numeric and cidx>0:p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            cjk(p.add_run(str(txt)),size=10.5,bold=(ridx==0))
    gap=doc.add_paragraph();gap.paragraph_format.space_after=Pt(1);gap.paragraph_format.space_before=Pt(0)
    gap.paragraph_format.line_spacing=1;gap.paragraph_format.keep_with_next=True
    gap.add_run().font.size=Pt(1)
    md.append('**'+block['caption']+'**');md.append('')
    md.append('| '+' | '.join(h.replace('\n','<br>') for h in block['headers'])+' |')
    md.append('| '+' | '.join(['---']*len(block['headers']))+' |')
    for row in block['rows']:md.append('| '+' | '.join(str(x).replace('\n','<br>') for x in row)+' |')
    md.append('')

def inline(p,text):
    pattern=re.compile(r'\[([^\]]+)\]\(([^)]+)\)')
    pos=0
    for match in pattern.finditer(text):
        if match.start()>pos:cjk(p.add_run(text[pos:match.start()]))
        h=OxmlElement('w:hyperlink')
        h.set(qn('r:id'),p.part.relate_to(match.group(2),RT.HYPERLINK,is_external=True))
        run=OxmlElement('w:r');pr=OxmlElement('w:rPr')
        color=OxmlElement('w:color');color.set(qn('w:val'),'205A88');pr.append(color)
        fonts=OxmlElement('w:rFonts');fonts.set(qn('w:ascii'),'Calibri');fonts.set(qn('w:hAnsi'),'Calibri');fonts.set(qn('w:eastAsia'),'宋体');pr.append(fonts)
        run.append(pr);t=OxmlElement('w:t');t.text=match.group(1);run.append(t);h.append(run);p._p.append(h)
        pos=match.end()
    if pos<len(text):cjk(p.add_run(text[pos:]))

for index,page in enumerate(DATA['pages']):
    h=doc.add_paragraph(page['title'],'Title' if page.get('cover') else ('Heading 2' if page.get('level')==2 else 'Heading 1'))
    if index:h.paragraph_format.page_break_before=True
    for run in h.runs:cjk(run,'黑体',bold=True)
    if not page.get('cover'):
        md.extend([('### ' if page.get('level')==2 else '## ')+page['title'],''])
        if page.get('level')==2:
            for rr in h.runs: rr.font.size=Pt(16)
    for b in page['blocks']:
        kind=b['kind']
        if kind=='table':table(b)
        elif kind=='image':
            p=doc.add_paragraph();p.paragraph_format.keep_with_next=True;p.paragraph_format.space_after=Pt(0)
            pic=p.add_run().add_picture(str(ROOT/b['path']),width=Inches(6.8))
            pic._inline.docPr.set('descr',b.get('alt',b['caption']))
            cap=doc.add_paragraph(b['caption'],'Caption');cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
            md.extend(['!['+b['caption']+']('+b['path']+')',''])
        elif kind=='h2':
            p=doc.add_paragraph(b['text'],'Heading 2')
            for run in p.runs:cjk(run,'黑体',bold=True)
            md.extend(['### '+b['text'],''])
        elif kind=='equation':
            p=doc.add_paragraph();p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(6)
            r=p.add_run(b['text']);cjk(r,size=11.5);r.font.name='Cambria Math'
            md.extend([b['text'],''])
        elif kind=='code':
            p=doc.add_paragraph();p.paragraph_format.space_before=Pt(4);p.paragraph_format.space_after=Pt(9)
            r=p.add_run(b['text']);cjk(r,size=10.5);r.font.name='Consolas'
            md.extend([chr(96)*3+'text',b['text'],chr(96)*3,''])
        else:
            p=doc.add_paragraph();inline(p,b['text'])
            md.extend([b['text'],''])
doc.save(ROOT/(STEM+'.docx'))
(ROOT/(STEM+'.md')).write_text('\n'.join(md),encoding='utf-8')
print(json.dumps({'docx':str(ROOT/(STEM+'.docx')),'planned_pages':len(DATA['pages']),'tables':len(doc.tables),'paragraphs':len(doc.paragraphs)},ensure_ascii=False))
