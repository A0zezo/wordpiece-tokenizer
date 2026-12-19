"""WordPiece tokenization: greedy longest-match, with ## marking a continuation piece.

Inference follows the published rule: take the longest prefix that is in the vocabulary, then keep
going with ##-prefixed pieces; if any position cannot be matched, the whole word becomes the unknown
token. Vocabulary building here is frequency based, not the likelihood-based training of the original
paper, and the docstring says so rather than pretending otherwise.
"""
from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(r"[a-z0-9']+")


class WordPieceTokenizer:
    def __init__(self, vocab, unk_token: str = "[UNK]", max_word_chars: int = 100):
        self.vocab = set(vocab)
        self.unk_token = unk_token
        self.max_word_chars = max_word_chars
        if unk_token not in self.vocab:
            self.vocab.add(unk_token)

    def tokenize_word(self, word: str) -> list[str]:
        if len(word) > self.max_word_chars:
            return [self.unk_token]
        pieces = []
        start = 0
        while start < len(word):
            end = len(word)
            match = None
            while start < end:
                candidate = word[start:end]
                if start > 0:
                    candidate = "##" + candidate
                if candidate in self.vocab:
                    match = candidate
                    break
                end -= 1
            if match is None:
                return [self.unk_token]
            pieces.append(match)
            start = end
        return pieces

    def tokenize(self, text: str) -> list[str]:
        tokens = []
        for word in _WORD.findall(text.lower()):
            tokens.extend(self.tokenize_word(word))
        return tokens

    def unknown_rate(self, text: str) -> float:
        tokens = self.tokenize(text)
        if not tokens:
            return 0.0
        return tokens.count(self.unk_token) / len(tokens)


def build_vocab(texts, max_piece: int = 4, min_freq: int = 1, extra=()) -> list[str]:
    """Collect whole words and every substring up to max_piece characters.

    A substring at the start of a word is stored bare; anywhere else it is stored with ##. This is a
    frequency inventory, not the likelihood-scored merge procedure of real WordPiece training.
    """
    counts: Counter[str] = Counter()
    for text in texts:
        for word in _WORD.findall(text.lower()):
            for length in range(1, min(max_piece, len(word)) + 1):
                for start in range(0, len(word) - length + 1):
                    piece = word[start:start + length]
                    counts[("##" + piece) if start else piece] += 1
            counts[word] += 1
    vocab = {piece for piece, count in counts.items() if count >= min_freq}
    vocab.update(extra)
    vocab.update({"[UNK]", "[PAD]"})
    return sorted(vocab)
