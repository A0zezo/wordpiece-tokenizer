# wordpiece-tokenizer

WordPiece tokenization: greedy longest-match with `##` marking a continuation piece, and an unknown token for words no piece sequence can cover. A small frequency-based vocabulary builder comes with it, and the demo measures what subword splitting costs and buys on held-out words.

## Layout

```
wordpiece/tokenizer.py   WordPieceTokenizer, build_vocab
tests/test_tokenizer.py   8 tests
demo.py                   the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
vocabulary size: 235 pieces from 8 lines
sample pieces: ['##a', '##al', '##an', '##ar', '##arc', '##arch', '##at', '##ati']

word             wordpiece tokens                         pieces
retrieval        ['retrieval']                                 1
searching        ['sear', '##ch', '##ing']                     3
tokenizers       ['toke', '##niz', '##er', '##s']              4
embeddings       ['embeddings']                                1
repackaging      ['re', '##p', '##a', '##ck', '##a', '##g', '##ing']      7
neighbourhood    ['ne', '##i', '##g', '##h', '##b', '##o', '##ur', '##h', '##o', '##od']     10
unknownword      ['[UNK]']                                     1

held-out words: 7
unseen as whole tokens (whitespace approach): 4 of 7
unseen by the tokenizer ([UNK]): 1 of 7
average pieces per corpus word: 2.20 (whitespace would be 1.00)
in-vocabulary rate on the corpus: 0.987
```

`python -m pytest -q`:

```
........                                                                 [100%]
8 passed in 0.01s
```

## What the numbers say

- 8 lines of corpus with pieces up to 4 characters and min_freq 2 produced a 235-piece vocabulary.
- Of 7 held-out words, 4 are unseen as whole tokens (so a whitespace vocabulary would have no representation for them) and only 1 becomes `[UNK]`, the invented word `unknownword`.
- The cost is fragmentation: 2.20 pieces per corpus word on average. `neighbourhood` becomes 10 pieces, almost all single characters, because this vocabulary never saw its parts.
- 98.7% of the corpus tokens are in the vocabulary.

## Limits

- The vocabulary builder counts frequent substrings. Real WordPiece training scores candidate merges by likelihood gain, so the pieces here are not what a trained tokenizer would choose.
- A small vocabulary fragments hard: `neighbourhood` turning into 10 single characters is the honest picture of a 235-piece vocabulary, not a bug.
- Tokenization is inference only. There is no `##` continuation on the first piece, no accent normalisation, and punctuation is dropped rather than emitted as its own token.
- No word-boundary pretokenizer beyond a regex, so scripts without spaces are not segmented.
- Words longer than `max_word_chars` become a single `[UNK]` rather than being split.
