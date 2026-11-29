"""Validate a checkpoint-specific vocabulary BEFORE importing/loading Keras."""
import json
from pathlib import Path
try:
    from .make_smile import load_vocab, sha256, TOKENIZER_VERSION, validate_tokens
except ImportError:
    from make_smile import load_vocab, sha256, TOKENIZER_VERSION, validate_tokens


def architecture_dimensions(document):
    config = document['config']
    layers = config if isinstance(config, list) else config['layers']
    vocab, maxlen, outputs = None, None, None
    for layer in layers:
        c = layer['config']
        if layer['class_name'] == 'Embedding':
            vocab = c['input_dim']
            maxlen = c.get('input_length') or c.get('batch_input_shape', [None, None])[1] or maxlen
        if layer['class_name'] == 'InputLayer' and maxlen is None:
            maxlen = c.get('batch_input_shape', [None, None])[1]
        if layer['class_name'] == 'TimeDistributed':
            inner = c['layer']
            if inner['class_name'] == 'Dense':
                outputs = inner['config']['units']
        elif layer['class_name'] == 'Dense':
            outputs = c['units']
    if not vocab or not maxlen or not outputs:
        raise ValueError('Cannot determine vocabulary/input length/output dimension from model.json')
    return int(vocab), int(maxlen), int(outputs)


def _check_vocab_consistency(vocab_tokens, meta, model_vocab_size, model_maxlen,
                            source_label='model', model_output_size=None):
    validate_tokens(vocab_tokens)
    expected = {'version': TOKENIZER_VERSION, 'vocab_size': len(vocab_tokens),
                'maxlen': model_maxlen, 'eos_id': 0, 'bos_id': 1, 'pad_id': 0}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError('{}: mismatched {}: {} != {}'.format(source_label, key, meta.get(key), value))
    if len(vocab_tokens) != model_vocab_size or (model_output_size is not None and len(vocab_tokens) != model_output_size):
        raise ValueError('Vocabulary size must match both Embedding input and Dense output dimensions')


def validate_package(rnnModelDir, model_name='model_AIEMG.h5'):
    path = Path(rnnModelDir)
    tokens = load_vocab(path / 'vocab.json')
    meta = json.loads((path / 'vocab_meta.json').read_text(encoding='utf-8'))
    document = json.loads((path / 'model.json').read_text(encoding='utf-8'))
    vocab, maxlen, output = architecture_dimensions(document)
    _check_vocab_consistency(tokens, meta, vocab, maxlen, model_output_size=output)
    if meta.get('model_file') != model_name:
        raise ValueError('Vocabulary manifest belongs to another checkpoint filename')
    for name, key in [('vocab.json', 'vocab_sha256'), ('model.json', 'architecture_sha256'), (model_name, 'model_sha256')]:
        if sha256(path / name) != meta.get(key):
            raise ValueError('Checkpoint/vocabulary integrity mismatch: ' + str(path / name))
    return tokens, meta, document


def loaded_model(rnnModelDir, model_name='model_AIEMG.h5'):
    return load_complete(rnnModelDir, model_name)[0]


def load_complete(rnnModelDir, model_name='model_AIEMG.h5'):
    tokens, meta, document = validate_package(rnnModelDir, model_name)
    from keras.models import model_from_json
    # Adapt only the legacy Sequential JSON container; preserve layer parameters.
    if document['class_name'] == 'Sequential' and isinstance(document['config'], list):
        document['config'] = {'name': 'legacy_generator', 'layers': document['config']}
    model = model_from_json(json.dumps(document))
    model.load_weights(str(Path(rnnModelDir) / model_name))
    if model.output_shape[-1] != len(tokens) or model.input_shape[-1] != meta['maxlen']:
        raise ValueError('Loaded model dimensions differ from manifest')
    return model, tokens, meta


def prepare_data(tokens, sequences):
    lookup = {t: i for i, t in enumerate(tokens)}
    encoded = [[lookup[t] for t in seq] for seq in sequences]
    return [seq[:-1] for seq in encoded], [seq[1:] for seq in encoded]

