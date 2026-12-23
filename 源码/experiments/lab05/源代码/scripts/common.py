"""Shared deterministic IO and diagnostic scoring; no heavyweight imports."""
from __future__ import annotations
import ast, collections, hashlib, json, math, re, unicodedata
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent

def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def digest(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def read_records(path, allow_source_nan=False):
    text = Path(path).read_text(encoding='utf-8-sig')
    def constant(value):
        if allow_source_nan and value == 'NaN': return None
        raise ValueError(f'Invalid JSON constant: {value}')
    if text.lstrip().startswith('['):
        return json.loads(text, parse_constant=constant)
    return [json.loads(line, parse_constant=constant) for line in text.splitlines() if line.strip()]

def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = ''.join(canonical(row)+'\n' for row in rows)
    path.write_text(text, encoding='utf-8')

def passage_key(text):
    return ' '.join(unicodedata.normalize('NFKC', text or '').split())

def passage_id(text):
    return 'p_' + hashlib.sha256(passage_key(text).encode('utf-8')).hexdigest()[:20]

def parse_aliases(value):
    if value is None or (isinstance(value,float) and math.isnan(value)): return []
    if isinstance(value,str):
        s = value.strip()
        if not s: return []
        if s.startswith('['):
            value = ast.literal_eval(s)
        else: value = [s]
    if not isinstance(value, (list,tuple)) or any(not isinstance(x,str) for x in value):
        raise ValueError('Answers must be a string or a list of strings')
    return list(dict.fromkeys(x.strip() for x in value if x.strip()))

def normalize_answer(text):
    s=unicodedata.normalize('NFKC',str(text)).casefold()
    s=''.join(' ' if unicodedata.category(c).startswith(('P','S')) else c for c in s)
    return ' '.join(s.split())

def answer_metrics(answer, aliases, abstain=False):
    if not aliases: return {'em':None, 'token_f1':None}
    if abstain: return {'em':0.0,'token_f1':0.0}
    p=normalize_answer(answer); tokens=p.split(); best=0.0
    for a in aliases:
        gold=normalize_answer(a).split()
        overlap=sum((collections.Counter(tokens)&collections.Counter(gold)).values())
        f1=2*overlap/(len(tokens)+len(gold)) if tokens and gold else 0.0
        best=max(best,f1)
    return {'em':float(bool(p) and any(p==normalize_answer(a) for a in aliases)), 'token_f1':best}

def question_type(row):
    """Development-only sampling heuristic, not a gold taxonomy or language detector."""
    q=row['question_en'].casefold(); piv=[normalize_answer(x) for x in row['answer_pivot']]
    if any(x in {'yes','no','true','false'} for x in piv) or re.match(r'^(is|are|was|were|did|does|do|can|has|have)\b',q): return 'yes_no'
    if re.search(r'\b(year|date|century|month)\b',q) or re.match(r'^when\b',q): return 'date_year'
    if re.search(r'\b(how many|how much|number|age|how old|percent|population|distance|height)\b',q): return 'numeric'
    return 'entity_other'

def validate_output(text, provided_ids, evidence_condition):
    flags=[]
    try: x=json.loads(text)
    except (ValueError,TypeError): return {'schema_valid':False,'format_errors':['invalid_json'],'answer':'','citations':[],'abstain':False,'citation_ids_valid':None,'citation_present':False}
    if not isinstance(x,dict): return {'schema_valid':False,'format_errors':['not_object'],'answer':'','citations':[],'abstain':False,'citation_ids_valid':None,'citation_present':False}
    if set(x) != {'answer','citations','abstain'}: flags.append('schema_keys')
    if not isinstance(x.get('answer'),str): flags.append('answer_type')
    if type(x.get('abstain')) is not bool: flags.append('abstain_type')
    cites=x.get('citations')
    if not isinstance(cites,list) or any(not isinstance(c,str) for c in cites): flags.append('citations_type'); cites=[]
    abstain=x.get('abstain') is True; answer=x.get('answer') if isinstance(x.get('answer'),str) else ''
    if len(cites)!=len(set(cites)): flags.append('duplicate_citations')
    if abstain and (answer.strip() or cites): flags.append('abstention_must_be_empty')
    if not abstain and not answer.strip(): flags.append('empty_nonabstain_answer')
    if evidence_condition and not abstain and not cites: flags.append('missing_evidence_citation')
    if not evidence_condition and cites: flags.append('closed_book_citation')
    return {'schema_valid':not flags,'format_errors':flags,'answer':answer,'citations':cites,'abstain':abstain,'citation_ids_valid':all(c in provided_ids for c in cites),'citation_present':bool(cites)}
