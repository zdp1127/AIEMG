"""Compatibility import for the single shared tokenizer."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ligand_design.make_smile import (zinc_data_with_bracket_original,
    zinc_processed_with_bracket, tokenize, save_vocab, load_vocab, VOCAB_FILE)

