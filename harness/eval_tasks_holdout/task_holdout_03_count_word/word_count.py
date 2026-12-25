def count_word(words, target):
    return sum(1 for w in words if w == target)
