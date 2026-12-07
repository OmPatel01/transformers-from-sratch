SENTENCES = [
    "the cat sat on the mat",
    "the dog chased the cat",
    "a bird sat on the tree",
    "the dog sat on the mat",
    "a cat chased a bird",
]
PAD, UNK = "<pad>", "<unk>"

def build_vocab(sentences):
    """Return dict word -> id. PAD must be 0, UNK 1, then words in sorted order."""
    # TODO
    vocab = {PAD: 0, UNK:1}
    unique_words = set(word for sentence in sentences for word in sentence.split())
    idx = 2

    for word in sorted(unique_words):
        vocab[word] = idx
        idx += 1

def encode(sentence, vocab):
    """Return list of ids; unknown words map to UNK."""
    # TODO
    return [vocab.get(word, vocab[UNK]) for word in sentence.split()]


def pad_batch(batch_ids, pad_id=0):
    """Pad every list to the longest length. Return list of equal-length lists."""
    # TODO
    max_len = max(len(seq) for seq in batch_ids)
    return [seq + [pad_id] * (max_len - len(seq)) for seq in batch_ids]