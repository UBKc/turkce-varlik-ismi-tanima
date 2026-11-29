import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/unimelb-nlp/wikiann/resolve/main/tr/"

if __name__ == "__main__":
    hedef = Path("data/wikiann_tr")
    hedef.mkdir(parents=True, exist_ok=True)
    for ad in ["train", "validation", "test"]:
        dosya = hedef / (ad + ".parquet")
        if not dosya.exists():
            print("indiriliyor", ad, flush=True)
            urllib.request.urlretrieve(URL + ad + "-00000-of-00001.parquet", dosya)
