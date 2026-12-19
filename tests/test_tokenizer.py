import pytest

from wordpiece import WordPieceTokenizer, build_vocab

VOCAB = ["[UNK]", "play", "##ing", "##ed", "##er", "un", "##able", "cat", "##s", "run", "##ning"]


def test_longest_match_wins():
    tokenizer = WordPieceTokenizer(VOCAB)
    assert tokenizer.tokenize_word("playing") == ["play", "##ing"]
    assert tokenizer.tokenize_word("played") == ["play", "##ed"]
    assert tokenizer.tokenize_word("cats") == ["cat", "##s"]


def test_prefix_pieces_have_no_hash():
    tokenizer = WordPieceTokenizer(VOCAB)
    assert tokenizer.tokenize_word("unable") == ["un", "##able"]
    assert tokenizer.tokenize_word("running") == ["run", "##ning"]


def test_unknown_word_is_a_single_token():
    tokenizer = WordPieceTokenizer(VOCAB)
    assert tokenizer.tokenize_word("zebra") == ["[UNK]"]
    assert tokenizer.tokenize("zebra playing") == ["[UNK]", "play", "##ing"]


def test_case_and_punctuation_are_normalised():
    tokenizer = WordPieceTokenizer(VOCAB)
    assert tokenizer.tokenize("Playing, PLAYED!") == ["play", "##ing", "play", "##ed"]


def test_empty_and_oversized_input():
    tokenizer = WordPieceTokenizer(VOCAB, max_word_chars=5)
    assert tokenizer.tokenize("") == []
    assert tokenizer.tokenize_word("abcdefgh") == ["[UNK]"]


def test_build_vocab_covers_substrings():
    vocab = build_vocab(["the cat sat on the mat", "cats and dogs"], max_piece=3)
    assert "cat" in vocab and "##at" in vocab and "##s" in vocab
    tokenizer = WordPieceTokenizer(vocab)
    assert tokenizer.tokenize("cats") == ["cats"]        # the whole word is in the vocabulary
    assert tokenizer.unknown_rate("cats") == 0.0
    assert tokenizer.unknown_rate("qqqq") == 1.0


def test_min_freq_filters_rare_pieces():
    tight = build_vocab(["alpha alpha beta"], max_piece=2, min_freq=2)
    loose = build_vocab(["alpha alpha beta"], max_piece=2, min_freq=1)
    assert "##et" in loose and "##et" not in tight


def test_unk_token_is_added():
    tokenizer = WordPieceTokenizer(["cat"])
    assert "[UNK]" in tokenizer.vocab
    with pytest.raises(AttributeError):
        tokenizer.tokenize(None)
