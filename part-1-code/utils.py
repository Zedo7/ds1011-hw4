import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation

    text = example["text"]

    tokens = word_tokenize(text)
    detok = TreebankWordDetokenizer()

    def get_synonym(word: str):
        # collect single-word, alphabetic lemmas different from the source
        syns = set()
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                name = lemma.name()
                if "_" in name:        # avoid multiword replacements
                    continue
                if not name.isalpha():
                    continue
                syns.add(name.lower())
        syns.discard(word.lower())
        if not syns:
            return None
        cand = random.choice(list(syns))
        # preserve capitalization
        if word[0].isupper():
            cand = cand.capitalize()
        return cand
    def add_typo(word: str):
        if len(word) <= 2:
            return word
        pos = random.randint(0, len(word) - 2)
        word_list = list(word)
        word_list[pos], word_list[pos + 1] = word_list[pos + 1], word_list[pos]
        return ''.join(word_list)

    p_synonym = 0.30 
    p_typo = 0.15
    out_tokens = []
    for tok in tokens:
        new_tok = tok
        
        # Try synonym first
        if tok.isalpha() and len(tok) >= 3 and random.random() < p_synonym:
            syn = get_synonym(tok)
            if syn is not None:
                new_tok = syn
        # If no synonym, try typo
        elif tok.isalpha() and len(tok) >= 4 and random.random() < p_typo:
            new_tok = add_typo(tok)
            
        out_tokens.append(new_tok)

    example["text"] = detok.detokenize(out_tokens)

    ##### YOUR CODE ENDS HERE ######

    return example
