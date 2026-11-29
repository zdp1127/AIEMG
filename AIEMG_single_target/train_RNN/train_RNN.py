"""Reproducible FUTURE training; never overwrites the shipped generator."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ligand_design.make_smile import (zinc_data_with_bracket_original,
    zinc_processed_with_bracket, save_vocab, sha256)


def prepare_arrays(tokens, sequences, maxlen):
    import numpy as np
    lookup = {t: i for i, t in enumerate(tokens)}
    if any(len(seq) - 1 > maxlen for seq in sequences):
        raise ValueError('Overlength sequence must be filtered explicitly, never silently truncated')
    n = len(sequences)
    x = np.zeros((n, maxlen), dtype=np.int32)
    y = np.zeros((n, maxlen), dtype=np.int32)
    weights = np.zeros((n, maxlen), dtype=np.float32)
    for i, sequence in enumerate(sequences):
        indices = [lookup[t] for t in sequence]
        length = len(indices) - 1
        x[i, :length], y[i, :length] = indices[:-1], indices[1:]
        # EOS target at the last real position is learned once; zero-ID padding
        # positions get zero loss. Normalize to mean token loss per molecule.
        weights[i, :length] = float(maxlen) / length
    return x, y, weights


def split_indices(n, seed, validation_fraction=.1, test_fraction=.1):
    import numpy as np
    if not 0 < validation_fraction < 1 or not 0 <= test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError('Invalid train/validation/test fractions')
    indices = np.random.RandomState(seed).permutation(n)
    nv, nt = int(n * validation_fraction), int(n * test_fraction)
    if nv == 0 or n - nv - nt == 0:
        raise ValueError('Dataset too small for the requested split')
    return dict(validation=indices[:nv], test=indices[nv:nv + nt], train=indices[nv + nt:])


def _createModel(vocab_size, embed_size, N):
    from keras.layers import Embedding, Dense, TimeDistributed, GRU, Dropout, Input
    from keras.models import Model
    inputs = Input(shape=(N,), dtype='int32')
    x = Embedding(vocab_size, embed_size, input_length=N, mask_zero=False)(inputs)
    # Preserve this training script's existing tanh architecture. The shipped
    # checkpoint has sigmoid GRUs and is separately loaded from its own JSON.
    x = GRU(256, activation='tanh', return_sequences=True)(x)
    x = Dropout(.2)(x)
    x = GRU(256, activation='tanh', return_sequences=True)(x)
    x = Dropout(.2)(x)
    return Model(inputs, TimeDistributed(Dense(vocab_size, activation='softmax'))(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'train_RNN/config.json'))
    parser.add_argument('--corpus', default=str(ROOT / 'data/250k_rndm_zinc_drugs_clean.smi'))
    parser.add_argument('--output-dir', required=True, help='New model package directory')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError('Refusing to replace an existing model package')
    import numpy as np
    import tensorflow as tf
    from keras.callbacks import Callback, EarlyStopping, TensorBoard
    from ligand_design.chemistry import canonicalize
    from ligand_design.load_model import load_complete
    seed = config.get('randomSeed', 42)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    import random
    random.seed(seed)
    maxlen = config.get('maxlen', 82)
    corpus = zinc_data_with_bracket_original(args.corpus)
    # Group by canonical isomeric identity, preserving the first original SMILES;
    # equivalent spellings cannot leak across splits.
    seen, smiles, source_rows = set(), [], []
    for row, text in enumerate(corpus):
        canonical = canonicalize(text)
        if canonical is not None and canonical not in seen:
            seen.add(canonical)
            smiles.append(text)
            source_rows.append(row)
    vocab, sequences = zinc_processed_with_bracket(smiles)
    retained = [i for i, seq in enumerate(sequences) if len(seq) - 1 <= maxlen]
    filtered_length = len(sequences) - len(retained)
    sequences = [sequences[i] for i in retained]
    source_rows = [source_rows[i] for i in retained]
    split = split_indices(len(sequences), seed, config.get('validationSplit', .1), config.get('testSplit', .1))
    output.mkdir(parents=True)
    manifest = dict(corpus_sha256=sha256(args.corpus), config=config, seed=seed,
                    filtered_invalid_or_duplicate=len(corpus) - len(smiles), filtered_length=filtered_length,
                    splits={k: [source_rows[int(i)] for i in ids] for k, ids in split.items()},
                    split_unit='canonical-isomeric-molecule', input_maxlen=maxlen)
    (output / 'training_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    strategy = tf.distribute.MirroredStrategy()
    global_batch = config.get('batchSize', 64) * strategy.num_replicas_in_sync
    with strategy.scope():
        if config.get('isLoadWeight', False):
            weight_dir = Path(config['whereisWeightFile'])
            if not weight_dir.is_absolute():
                weight_dir = ROOT / weight_dir
            model, frozen_vocab, meta = load_complete(weight_dir, config.get('rnnModelFile', 'model_AIEMG.h5'))
            if maxlen != meta['maxlen']:
                raise ValueError('Warm-start model has a different sequence length')
            vocab, sequences = zinc_processed_with_bracket(
                [corpus[i] for i in source_rows], token_list=frozen_vocab)
        else:
            model = _createModel(len(vocab), len(vocab), maxlen)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config.get('learningRate', .01)),
                      loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                      weighted_metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='token_accuracy')])
    x, y, weights = prepare_arrays(vocab, sequences, maxlen)
    datasets = {}
    for name, ids in split.items():
        ds = tf.data.Dataset.from_tensor_slices((x[ids], y[ids], weights[ids]))
        if name == 'train':
            ds = ds.shuffle(buffer_size=len(ids), seed=seed, reshuffle_each_iteration=True)
        datasets[name] = ds.batch(global_batch)
    limit = 3600 * config.get('limitTimerHours', 24) + 60 * config.get('limitTimerMinutes', 0) + config.get('limitTimerSeconds', 0)
    class Timer(Callback):
        def on_train_begin(self, logs=None):
            self.start = time.monotonic()
        def on_train_batch_end(self, batch, logs=None):
            if time.monotonic() - self.start >= limit:
                self.model.stop_training = True
    callbacks = [Timer(), EarlyStopping(monitor='val_loss', patience=config.get('patience', 10), restore_best_weights=True)]
    if config.get('needTensorboard', False):
        callbacks.append(TensorBoard(log_dir=str(output / 'tensorboard')))
    history = model.fit(datasets['train'], validation_data=datasets['validation'],
                        epochs=config.get('totalEpoch', 1000), callbacks=callbacks, verbose=2)
    (output / 'model.json').write_text(model.to_json(), encoding='utf-8')
    model.save_weights(str(output / 'model_AIEMG.h5'))
    save_vocab(vocab, output / 'vocab.json', maxlen=maxlen, corpus_path=args.corpus,
               provenance=dict(kind='training_export', split_manifest_sha256=sha256(output / 'training_manifest.json')))
    report = dict(epochs_completed=len(history.epoch), epochs=history.epoch,
                  history={k: [float(v) for v in values] for k, values in history.history.items()},
                  global_batch_size=global_batch, replicas=strategy.num_replicas_in_sync,
                  test_metrics=model.evaluate(datasets['test'], return_dict=True) if len(split['test']) else None,
                  warm_start=bool(config.get('isLoadWeight', False)), optimizer_resume=False)
    (output / 'training_results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

