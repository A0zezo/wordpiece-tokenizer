"""Build a vocabulary from a small corpus and measure fragmentation against whitespace tokens."""
from wordpiece import WordPieceTokenizer, build_vocab

corpus = [
    "the retrieval system returns documents that match the query",
    "retrieving documents quickly is the goal of the retrieval system",
    "tokenization splits text into tokens before embedding",
    "the tokenizer handles unknown words by splitting them into pieces",
    "evaluation measures how well the retrieval returns relevant documents",
    "packaging python code makes installation reproducible",
    "the index stores embeddings for approximate nearest neighbour search",
    "searching the index returns the closest embeddings to the query",
]
held_out = ["retrieval", "searching", "tokenizers", "embeddings", "repackaging", "neighbourhood", "unknownword"]

vocab = build_vocab(corpus, max_piece=4, min_freq=2)
tokenizer = WordPieceTokenizer(vocab)

print(f"vocabulary size: {len(vocab)} pieces from {len(corpus)} lines")
print(f"sample pieces: {[p for p in vocab if p.startswith('##')][:8]}")
print()
print(f"{'word':16} {'wordpiece tokens':40} {'pieces':>6}")
for word in held_out:
    pieces = tokenizer.tokenize_word(word)
    print(f"{word:16} {str(pieces):40} {len(pieces):6d}")

whitespace_known = {word for line in corpus for word in line.split()}
whitespace_unknown = [w for w in held_out if w not in whitespace_known]
wordpiece_unknown = [w for w in held_out if tokenizer.tokenize_word(w) == ["[UNK]"]]
print()
print(f"held-out words: {len(held_out)}")
print(f"unseen as whole tokens (whitespace approach): {len(whitespace_unknown)} of {len(held_out)}")
print(f"unseen by the tokenizer ([UNK]): {len(wordpiece_unknown)} of {len(held_out)}")

corpus_words = [w for line in corpus for w in line.split()]
average_pieces = sum(len(tokenizer.tokenize_word(w)) for w in corpus_words) / len(corpus_words)
print(f"average pieces per corpus word: {average_pieces:.2f} (whitespace would be 1.00)")
print(f"in-vocabulary rate on the corpus: {1 - tokenizer.unknown_rate(' '.join(corpus)):.3f}")
