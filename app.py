"""A tiny educational MeMo-inspired system; Python standard library only."""
import json, math, re, hashlib, threading, webbrowser
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
STATE = ROOT / 'state'
CUSTOM_PATH = STATE / 'custom_facts.json'

# A fixed answer component stands in for the frozen Executive LLM in the paper.
def executive(question, memory_answer=None):
    if memory_answer: return memory_answer
    if question.strip().lower().rstrip('?.!') in ('what is mlops','define mlops'):
        return 'MLOps manages the machine learning lifecycle: training, deployment and monitoring.'
    return 'I do not know this yet. Feed a paragraph into Memory V1 to teach me.'
BASE_HASH = hashlib.sha256(executive.__code__.co_code + repr(executive.__code__.co_consts).encode()).hexdigest()[:12]

STOP = {'the','is','a','an','of','to','in','for','does','do','what','when','where','which','how','my','on','at',
        'about','tell','me','please','can','you','are','was','were','will','with','from','that','this','they',
        'their','have','has','had','and','or','but','by','be','as','if','it','its'}
SYNONYMS = {'dept':'department','depts':'department','org':'organizing','info':'information'}
def tokens(s):
    out = []
    for w in re.findall(r'[a-z0-9]+', s.lower()):
        if w in STOP: continue
        w = SYNONYMS.get(w, w)
        if len(w) > 4:
            if w.endswith('ies'): w = w[:-3] + 'y'
            elif w.endswith(('sses','ches','shes','xes')): w = w[:-2]
            elif w.endswith('s') and not w.endswith(('ss','us','is','ops')): w = w[:-1]
        w = SYNONYMS.get(w, w)
        if w not in STOP: out.append(w)
    return out

def save_json(path, obj):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)
def load_json(path): return json.loads(path.read_text(encoding='utf-8'))
def load_custom(): return load_json(CUSTOM_PATH) if CUSTOM_PATH.exists() else {}
def save_custom(custom): save_json(CUSTOM_PATH, custom)

def train(version=1):
    custom = load_custom()
    weights = {k: dict(Counter(w for q in custom[k][1] for w in tokens(q))) for k in custom}
    answers = {k: custom[k][0] for k in custom}
    return {'version': 1, 'weights': weights, 'answers': answers, 'base_hash': BASE_HASH}

def predict(model, q):
    weights = model['weights']
    if not weights: return None
    words = tokens(q)
    vocab = set().union(*(set(x) for x in weights.values()))
    words = [w for w in words if w in vocab]
    if not words: return None
    scores = {k: sum(math.log((counts.get(w, 0) / max(sum(counts.values()), 1)) + 0.002) for w in words) for k, counts in weights.items()}
    ranking = sorted(scores, key=scores.get, reverse=True)
    if len(ranking) > 1 and scores[ranking[0]] - scores[ranking[1]] < .55: return None
    return ranking[0]

def _clean_text(s):
    return re.sub(r'\*([^*]+)\*', r'\1', s).strip()

def _parse_units(text):
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bullet_re = re.compile(r'^(?:[\u25aa\u25ab\ufe0f\U0001f4cc\u2022]+|[-*]\s+|\d+[.)]\s+)(.+)$')
    merged = []
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        m = bullet_re.match(ln)
        if m:
            merged.append(('bullet', _clean_text(m.group(1))))
            i += 1
        else:
            buf = _clean_text(ln)
            while i + 1 < len(raw_lines) and not bullet_re.match(raw_lines[i + 1]):
                nxt = _clean_text(raw_lines[i + 1])
                is_kv = bool(re.match(r'^[A-Za-z0-9 &/]{2,35}:', buf))
                nxt_kv = bool(re.match(r'^[A-Za-z0-9 &/]{2,35}:', nxt))
                ends_open = buf.endswith(',') or (not is_kv and not nxt_kv and buf[-1:].islower())
                if not ends_open: break
                i += 1
                buf += ' ' + nxt
            merged.append(('text', buf))
            i += 1
    units = []
    cur_heading = None
    for idx, (kind, content) in enumerate(merged):
        if kind == 'bullet':
            u = {'text': '• ' + content, 'raw': content, 'is_bullet': True, 'is_heading': False, 'heading': cur_heading, 'children': []}
            if cur_heading is not None: cur_heading['children'].append(u)
            units.append(u)
        else:
            has_next_bullet = idx + 1 < len(merged) and merged[idx + 1][0] == 'bullet'
            if has_next_bullet and (content.endswith(':') or content.endswith('?')):
                cur_heading = {'text': content, 'raw': content, 'is_bullet': False, 'is_heading': True, 'heading': None, 'children': []}
                units.append(cur_heading)
            else:
                cur_heading = None
                for sent in re.split(r'(?<=[.!?])\s+', content):
                    sent = sent.strip()
                    if sent:
                        units.append({'text': sent, 'raw': sent, 'is_bullet': False, 'is_heading': False, 'heading': None, 'children': []})
    return units

def best_sentence(text, q):
    units = _parse_units(text)
    if len(units) <= 1: return units[0]['text'] if units else text.strip()
    q_words = set(tokens(q))
    raw_q = set(re.findall(r'[a-z]+', q.lower()))
    if not q_words and not (raw_q & {'when', 'where', 'who'}):
        return '\n'.join(u['text'] for u in units)
    unit_tokens = [set(tokens(u['raw'])) for u in units]
    n = len(units)
    df = Counter(w for ut in unit_tokens for w in ut)
    idf = {w: math.log(1 + n / max(df[w], 1)) for w in df}
    intent_sets = [
        ('when', {'date','time','day','deadline','reporting','schedule','december','january','february','march','april','may','june','july','august','september','october','november','monday','tuesday','wednesday','thursday','friday','saturday','sunday'}, 3.5),
        ('where', {'venue','location','hall','room','place','address','campus'}, 3.5),
        ('who', {'company','expert','experts','department','student','students','organizer','organizing'}, 2.0),
    ]
    scores = []
    for u, ut in zip(units, unit_tokens):
        sc = sum(idf[w] for w in q_words & ut)
        m_lbl = re.match(r'^([^:]{2,40}):', u['raw'])
        lbl_tokens = set(tokens(m_lbl.group(1))) if m_lbl else set()
        if lbl_tokens & q_words:
            sc += 2.5
        if u['heading'] is not None:
            sc += 0.25 * len(q_words & set(tokens(u['heading']['raw'])))
        for qk, hints, bonus in intent_sets:
            if qk in raw_q and (ut & hints):
                sc += bonus + (1.5 if lbl_tokens & hints else 0.0)
        scores.append(sc)
    top = max(scores)
    if top <= 0:
        return '\n'.join(u['text'] for u in units)
    picked = [u for u, sc in zip(units, scores) if sc >= top * 0.92]
    lines = []
    seen = set()
    for u in picked:
        if u['is_heading'] and u['children']:
            if u['text'] not in seen:
                lines.append(u['text']); seen.add(u['text'])
            for ch in u['children']:
                if ch['text'] not in seen:
                    lines.append(ch['text']); seen.add(ch['text'])
        else:
            if u['text'] not in seen:
                lines.append(u['text']); seen.add(u['text'])
    if len(lines) > 1 and not any(ln.startswith('• ') for ln in lines) and not picked[0]['is_heading']:
        lines = ['• ' + ln for ln in lines]
    return '\n'.join(lines)

def answer(model, q):
    # The base component handles its own known question before consulting memory.
    fixed = executive(q)
    if not fixed.startswith('I do not know'): return fixed, 'Frozen base'
    k = predict(model, q)
    if not k: return executive(q), 'Unknown'
    reply_text = best_sentence(model['answers'].get(k, ''), q)
    return executive(q, reply_text), 'Memory v1'

def evaluate(model):
    custom = load_custom()
    keys = [k for k in custom if k in model['weights']]
    topics = [{'topic': k, 'passed': predict(model, custom[k][2][0]) == k} for k in keys]
    correct = sum(t['passed'] for t in topics)
    return {'correct': correct, 'total': len(keys), 'topics': topics}

def log(event, detail):
    STATE.mkdir(exist_ok=True)
    with (STATE / 'audit.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'time': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'event': event, 'detail': detail}) + '\n')

def deploy(version=1):
    model = train(1)
    metrics = evaluate(model)
    passed = (metrics['correct'] == metrics['total']) and (model['base_hash'] == BASE_HASH)
    if passed:
        save_json(STATE / 'memory_v1.json', model)
        save_json(STATE / 'active.json', {'version': 1})
        log('Deploy', f'v1: {metrics["correct"]}/{metrics["total"]} custom checks; validation passed')
    else:
        log('Reject', 'v1 failed validation')
    return passed

def feed_paragraph(paragraph_text):
    para = re.sub(r'[ \t]+', ' ', paragraph_text.strip())
    if len(para) < 10 or len(para) > 5000:
        raise ValueError('Enter a paragraph between 10 and 5000 characters.')
    para_tokens = list(dict.fromkeys(tokens(para)))
    if len(para_tokens) < 2:
        raise ValueError('Include at least a couple of meaningful keywords in the paragraph.')
    prev = load_custom()
    existing_vocab = set().union(*(tokens(' '.join(v[1])) for v in prev.values())) if prev else set()
    distinct = [w for w in para_tokens if w not in existing_vocab] or para_tokens
    base = distinct[0] if distinct else 'memo'
    key = base
    idx = 2
    while key in prev:
        key = f'{base}_{idx}'
        idx += 1
    probe = ' '.join(distinct[:3])
    updated = {**prev, key: [para, [para], [probe]]}
    save_custom(updated)
    if deploy(1):
        log('Feed', f'Learned paragraph "{key}" into V1')
        return True
    if prev: save_custom(prev)
    elif CUSTOM_PATH.exists(): CUSTOM_PATH.unlink()
    return False

def unfeed_fact(topic):
    key = topic.strip().lower()
    custom = load_custom()
    if key not in custom: raise ValueError('Topic not found.')
    del custom[key]
    if custom: save_custom(custom)
    elif CUSTOM_PATH.exists(): CUSTOM_PATH.unlink()
    ok = deploy(1)
    if ok: log('Feed', f'Removed topic "{key}" from V1')
    return ok

def clear_memory():
    if CUSTOM_PATH.exists(): CUSTOM_PATH.unlink()
    ok = deploy(1)
    if ok: log('Reset', 'Cleared all fed memory in V1')
    return ok

def active():
    custom = load_custom()
    if not (STATE / 'active.json').exists() or not (STATE / 'memory_v1.json').exists():
        deploy(1)
    else:
        act = load_json(STATE / 'active.json')
        m = load_json(STATE / 'memory_v1.json')
        if act.get('version') != 1 or set(m.get('weights', {})) != set(custom):
            deploy(1)
    return load_json(STATE / 'memory_v1.json')

def status():
    model = active()
    audit = STATE / 'audit.jsonl'
    custom = load_custom()
    return {
        'version': 1,
        'base_hash': BASE_HASH,
        'metrics': evaluate(model),
        'custom_facts': [{'topic': k, 'paragraph': v[0]} for k, v in custom.items()],
        'logs': [json.loads(x) for x in audit.read_text(encoding='utf-8').splitlines()][-10:][::-1] if audit.exists() else []
    }

LOCK = threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def reply(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path == '/':
            data = (ROOT / 'dashboard.html').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == '/status':
            with LOCK: self.reply(status())
        else:
            self.reply({'error': 'Not found'}, 404)
    def do_POST(self):
        try:
            n = int(self.headers.get('Content-Length', '0'))
            if n > 10000: return self.reply({'error': 'Input too long'}, 400)
            body = json.loads(self.rfile.read(n) or b'{}')
            with LOCK:
                if self.path == '/ask':
                    q = body.get('question', '').strip()
                    if not q or len(q) > 300: return self.reply({'error': 'Enter a question (1–300 characters).'}, 400)
                    a, source = answer(active(), q)
                    log('Prediction', source)
                    self.reply({'answer': a, 'source': source})
                elif self.path == '/update':
                    ok = deploy(1)
                    self.reply({'passed': ok, **status()})
                elif self.path == '/reset':
                    ok = clear_memory()
                    self.reply({'passed': ok, **status()})
                elif self.path == '/feed':
                    ok = feed_paragraph(body.get('paragraph', ''))
                    self.reply({'passed': ok, **status()})
                elif self.path == '/unfeed':
                    ok = unfeed_fact(body.get('topic', ''))
                    self.reply({'passed': ok, **status()})
                else:
                    self.reply({'error': 'Not found'}, 404)
        except ValueError as e:
            self.reply({'error': str(e)}, 400)
        except (TypeError, AttributeError):
            self.reply({'error': 'Invalid input'}, 400)

if __name__ == '__main__':
    active()
    server = ThreadingHTTPServer(('127.0.0.1', 8502), Handler)
    print('Open http://127.0.0.1:8502 (Ctrl+C to stop)', flush=True)
    threading.Timer(.7, lambda: webbrowser.open('http://127.0.0.1:8502')).start()
    server.serve_forever()
