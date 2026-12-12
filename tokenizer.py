SENTENCES = [
    "the cat sat on the mat",
    "the dog chased the cat",
    "a bird sat on the tree",
    "the dog sat on the mat",
    "a cat chased a bird",
]
# PAD -> Padding token to pad the shorter sentences 
# Example: [2, 5] -> [2, 5, 0, 0]
# UNK -> Unknown token to handle words not in the vocabulary
PAD, UNK = "<pad>", "<unk>"

def build_vocab(sentences):
    """Returns dict word -> id. PAD must be 0, UNK 1, then words in sorted order."""
    vocab = {PAD: 0, UNK:1}

    # Get all unique words
    unique_words = set(word for sentence in sentences for word in sentence.split())
    idx = 2

    # Assign an id to each word
    for word in sorted(unique_words):
        vocab[word] = idx
        idx += 1
    return vocab

def encode(sentence, vocab):
    """Returns list of ids; unknown words map to UNK."""
    return [vocab.get(word, vocab[UNK]) for word in sentence.split()]


def pad_batch(batch_ids, pad_id=0):
    """Pad every list to the longest length. Return list of equal-length lists.
    Pad all sequences to the same length.
    Example:
    [1, 2, 3]
    [4, 5]

    becomes

    [1, 2, 3]
    [4, 5, 0]
    """
    max_len = max(len(seq) for seq in batch_ids)
    return [seq + [pad_id] * (max_len - len(seq)) for seq in batch_ids]