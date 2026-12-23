"""Exact pure functions from the historical scoring/localization code. No dataset loading."""
import collections, re, unicodedata

NUMERIC_PATTERN = r'[+\-−]?\d[\d,.\s:/–\-]*%?'

REFUSAL_PREFIXES = ("i don't know",'i do not know','cannot determine','unable to determine','not enough information','insufficient information','ban sani ba','ba a sani ba','babu isasshen bayani')

def is_numeric_literal(text):
    return bool(re.fullmatch(NUMERIC_PATTERN,text.strip()))

ENGLISH_PATTERNS=[
    r"^(?:(?:there is|there's) )?(?:no|not enough|insufficient) (?:relevant |available |specific |provided )?(?:information|evidence|data)\b",
    r"^(?:information|evidence|data)(?: is| was)? (?:not available|not provided|unavailable|insufficient|missing|unknown)\b",
    r"^(?:the )?(?:provided |available )?(?:information|evidence|passages?) (?:does|do) not (?:mention|state|provide|specify|indicate|contain)\b",
    r"^(?:cannot|can't|unable to) (?:answer|determine|identify|find)\b",
    r"^(?:unknown|unavailable|not specified|not provided|not mentioned|not stated)\.?$",
]

HAUSA_PATTERNS=[
    r"^ba a (?:samu|san|bayyana|samar da) (?:isasshen )?(?:bayani|bayanai)\b",
    r"^babu (?:wani |wasu |isassun |isasshen )?(?:bayani|bayanai)\b",
]

def refusal_reason(text):
    value=' '.join(str(text).casefold().split()).strip()
    if any(value.startswith(p) for p in REFUSAL_PREFIXES):return 'original_frozen_prefix'
    for i,pattern in enumerate(ENGLISH_PATTERNS+HAUSA_PATTERNS):
        if re.search(pattern,value):return 'supplemental_pattern_'+str(i)
    return None

def annotate(prediction):
    source=refusal_reason(prediction.get('generator_answer',''))
    output=refusal_reason(prediction.get('answer_ha',''))
    refusal=bool(prediction.get('text_refusal_auto',False) or source or output)
    return {'text_refusal_auto':refusal,'answered_auto':bool(prediction['answer_ha'].strip()) and not refusal,'generator_refusal_rule':source,'output_refusal_rule':output,'original_frozen_answered':prediction['answered'],'definition':'Conservative pattern-based auto; no gold labels or inferred correctness. Bare yes/no answers are retained. Unrecognized paraphrases may remain.'}

def norm(text,en=False):
 s=unicodedata.normalize('NFKC',str(text)).casefold();s=''.join(' ' if unicodedata.category(c)[0] in 'PS' else c for c in s)
 if en:s=re.sub(r'\b(a|an|the)\b',' ',s)
 return ' '.join(s.split())

def metric(answer,refs,en=False,abstain=False):
 if not refs:return None,None
 p=norm(answer,en);em=int(bool(p) and any(p==norm(r,en) for r in refs));f1=0.
 for ref in refs:
  tokens=norm(ref,en).split();pt=p.split();overlap=sum((collections.Counter(tokens)&collections.Counter(pt)).values())
  if tokens and pt:f1=max(f1,2*overlap/(len(tokens)+len(pt)))
 return (0,0.) if abstain else (em,f1)

def fixed_localization(en,lookup):
 text=en.strip()
 if not text:return '', 'empty'
 if text.casefold() in {'yes','no'}:return {'yes':'Eh','no':"A'a"}[text.casefold()], 'shared_exact_boolean_dictionary'
 if is_numeric_literal(text):return text,'numeric_literal_copied'
 return lookup[text]['translation'],'fixed_NLLB'

