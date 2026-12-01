import pandas as pd

ETIKETLER = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


def oku(bolum):
    df = pd.read_parquet("data/wikiann_tr/%s.parquet" % bolum)
    cumleler = [list(t) for t in df["tokens"]]
    etiketler = [[ETIKETLER[i] for i in e] for e in df["ner_tags"]]
    return cumleler, etiketler


def kucuk(s):
    # python lower() I harfini i yapiyor, turkcede dogrusu noktasiz i
    return s.replace("I", "ı").replace("İ", "i").lower()
