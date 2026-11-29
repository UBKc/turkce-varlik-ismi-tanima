import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from seqeval.metrics import classification_report, f1_score
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from veri import ETIKETLER, oku

ID = {e: i for i, e in enumerate(ETIKETLER)}


def kodla(tok, cumleler, etiketler, uzunluk):
    g = tok(cumleler, is_split_into_words=True, truncation=True, max_length=uzunluk, padding=True, return_tensors="pt")
    y = torch.full(g["input_ids"].shape, -100)
    for s in range(len(cumleler)):
        onceki = None
        for j, w in enumerate(g.word_ids(s)):
            # kelimenin sadece ilk parcasina etiket veriyorum, digerleri kayba girmiyor
            if w is not None and w != onceki:
                y[s, j] = ID[etiketler[s][w]]
            onceki = w
    return g, y


def parcalar(cumleler, etiketler, tok, uzunluk, batch, seed):
    sira = np.random.default_rng(seed).permutation(len(cumleler))
    for i in range(0, len(cumleler), batch):
        idx = sira[i:i + batch]
        yield kodla(tok, [cumleler[k] for k in idx], [etiketler[k] for k in idx], uzunluk)


@torch.no_grad()
def tahmin(model, cumleler, tok, uzunluk, cihaz):
    model.eval()
    sonuc = []
    for i in range(0, len(cumleler), 64):
        alt = cumleler[i:i + 64]
        g, y = kodla(tok, alt, [["O"] * len(c) for c in alt], uzunluk)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz == "cuda"):
            p = model(**{k: v.to(cihaz) for k, v in g.items()}).logits.argmax(-1).cpu()
        for s in range(len(alt)):
            et = [ETIKETLER[p[s, j]] for j in range(p.shape[1]) if y[s, j] != -100]
            # kesilen uzun cumlelerin kalan kelimelerine O diyorum
            sonuc.append(et + ["O"] * (len(alt[s]) - len(et)))
    return sonuc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="dbmdz/bert-base-turkish-cased")
    p.add_argument("--uzunluk", type=int, default=128)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epoch", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kayit", default="model/berturk_ner")
    p.add_argument("--ek", default="")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    xe, ye = oku("train")
    xd, yd = oku("validation")
    xt, yt = oku("test")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(ETIKETLER), id2label=dict(enumerate(ETIKETLER)), label2id=ID).to(cihaz)
    adim = a.epoch * ((len(xe) + a.batch - 1) // a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(opt, int(0.06 * adim), adim)
    olcek = torch.amp.GradScaler("cuda", enabled=cihaz == "cuda")

    t0 = time.time()
    kayip_log, dog_log = [], []
    en_iyi, en_iyi_epoch = -1, 0
    for e in range(a.epoch):
        model.train()
        for g, y in parcalar(xe, ye, tok, a.uzunluk, a.batch, a.seed * 100 + e):
            with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz == "cuda"):
                kayip = model(**{k: v.to(cihaz) for k, v in g.items()}, labels=y.to(cihaz)).loss
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            olcek.step(opt)
            olcek.update()
            plan.step()
            kayip_log.append(kayip.item())
            if len(kayip_log) % 200 == 0:
                print("adim %d/%d kayip %.4f sure %.0f sn" % (len(kayip_log), adim, np.mean(kayip_log[-200:]), time.time() - t0), flush=True)
        f = f1_score(yd, tahmin(model, xd, tok, a.uzunluk, cihaz))
        dog_log.append(round(f, 4))
        print("epoch", e + 1, "dogrulama f1", round(f, 4), flush=True)
        if f > en_iyi:
            en_iyi, en_iyi_epoch = f, e + 1
            Path(a.kayit).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(a.kayit)
            tok.save_pretrained(a.kayit)
    egitim_sn = time.time() - t0

    model = AutoModelForTokenClassification.from_pretrained(a.kayit).to(cihaz)
    t = time.time()
    pt = tahmin(model, xt, tok, a.uzunluk, cihaz)
    ms = (time.time() - t) / len(xt) * 1000
    rapor = classification_report(yt, pt, output_dict=True, digits=4)
    sonuc = {
        "test_f1": round(f1_score(yt, pt), 4),
        "tur": {k: round(rapor[k]["f1-score"], 4) for k in ("PER", "ORG", "LOC")},
        "dogrulama_f1_epoch": dog_log, "en_iyi_epoch": en_iyi_epoch,
        "egitim_dk": round(egitim_sn / 60, 1), "cumle_basina_ms": round(ms, 3),
        "batch": a.batch, "lr": a.lr, "epoch": a.epoch, "uzunluk": a.uzunluk, "seed": a.seed,
        "cihaz": torch.cuda.get_device_name(0) if cihaz == "cuda" else "cpu",
    }
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/berturk%s.json" % a.ek).write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    Path("sonuclar/tahmin_berturk%s.json" % a.ek).write_text(json.dumps(pt, ensure_ascii=False), encoding="utf-8")
    np.save("sonuclar/kayip%s.npy" % a.ek, np.array(kayip_log, np.float32))
    print(json.dumps(sonuc), flush=True)
