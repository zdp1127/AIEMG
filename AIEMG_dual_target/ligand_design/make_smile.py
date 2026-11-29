"""Shared legacy-compatible tokenizer. EOS=0, BOS=1; padding is masked by length."""
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCAB_FILE = str(ROOT / 'model3' / 'vocab.json')
TOKENIZER_VERSION = 'aiemg-legacy-v1'


def sha256(path):
    h = hashlib.sha256()
    with open(str(path), 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def zinc_data_with_bracket_original(path=None):
    path = path or os.environ.get('AIEMG_CORPUS_PATH') or ROOT / 'data' / '250k_rndm_zinc_drugs_clean.smi'
    with open(str(path), encoding='utf-8-sig', newline='') as f:
        return [row[0].strip() for row in csv.reader(f) if row and row[0].strip()]


def tokenize(smiles):
    text = smiles.strip()
    tokens, i = ['&'], 0
    while i < len(text):
        if text[i] == '[':
            end = text.find(']', i + 1)
            if end < 0:
                raise ValueError('Unclosed bracket in SMILES: ' + text)
            tokens.append(text[i:end + 1])
            i = end + 1
        elif text[i:i + 2] in ('Cl', 'Br'):
            tokens.append(text[i:i + 2])
            i += 2
        else:
            tokens.append(text[i])
            i += 1
    return tokens + ['\n']


def validate_tokens(tokens):
    if not isinstance(tokens, list) or tokens[:2] != ['\n', '&']:
        raise ValueError('Vocabulary must have EOS newline at ID 0 and BOS & at ID 1')
    if any(not isinstance(t, str) or not t for t in tokens) or len(set(tokens)) != len(tokens):
        raise ValueError('Vocabulary contains empty, non-string or duplicate tokens')


def zinc_processed_with_bracket(sen_space, token_list=None):
    sequences = [tokenize(s) for s in sen_space]
    tokens = ['\n', '&'] if token_list is None else list(token_list)
    for seq in sequences:
        for token in seq:
            if token not in tokens:
                if token_list is not None:
                    raise ValueError('Token absent from fixed model vocabulary: ' + repr(token))
                tokens.append(token)
    validate_tokens(tokens)
    return tokens, sequences


def load_vocab(filepath=VOCAB_FILE):
    with open(str(filepath), encoding='utf-8') as f:
        obj = json.load(f)
    tokens = obj['tokens'] if isinstance(obj, dict) else obj
    validate_tokens(tokens)
    return tokens


def save_vocab(tokens, filepath=VOCAB_FILE, maxlen=82, corpus_path=None,
               model_name='model_AIEMG.h5', provenance=None):
    validate_tokens(tokens)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    for name in ('model.json', model_name):
        if not (path.parent / name).is_file():
            raise FileNotFoundError('Export model before its vocabulary: ' + name)
    path.write_text(json.dumps({'tokens': tokens}, ensure_ascii=False, indent=2), encoding='utf-8')
    meta = dict(version=TOKENIZER_VERSION, maxlen=int(maxlen), vocab_size=len(tokens),
                bos_id=1, eos_id=0, pad_id=0, vocab_sha256=sha256(path),
                provenance=provenance or {'kind': 'training_export'})
    meta['model_file'] = model_name
    meta['model_sha256'] = sha256(path.parent / model_name)
    meta['architecture_sha256'] = sha256(path.parent / 'model.json')
    if corpus_path:
        meta['corpus_sha256'] = sha256(corpus_path)
    (path.parent / 'vocab_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return meta

