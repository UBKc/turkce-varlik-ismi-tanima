import json
import time
from pathlib import Path

import sklearn_crfsuite
from seqeval.metrics import classification_report, f1_score

from veri import kucuk, oku


def kelime_ozellik(c, i):
    k = c[i]
    o = {
        "k": kucuk(k),
        "son2": kucuk(k[-2:]), "son3": kucuk(k[-3:]), "son4": kucuk(k[-4:]),
        "bas3": kucuk(k[:3]),
        "buyuk_bas": k[:1].isupper(), "hepsi_buyuk": k.isupper(), "rakam": k.isdigit(),
        "kesme": "'" in k,
        # kesmeden onceki kisim ozel adin kendisi oluyor (ankara'da -> ankara)
        "kok": kucuk(k.split("'")[0]),
        "bas": i == 0,
    }
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(c):
            o["%d:k" % d] = kucuk(c[j])
            o["%d:buyuk_bas" % d] = c[j][:1].isupper()
            o["%d:son3" % d] = kucuk(c[j][-3:])
        else:
            o["%d:yok" % d] = True
    return o


def ozellik(cumleler):
    return [[kelime_ozellik(c, i) for i in range(len(c))] for c in cumleler]


if __name__ == "__main__":
    xe, ye = oku("train")
    xd, yd = oku("validation")
    xt, yt = oku("test")
    fe, fd, ft = ozellik(xe), ozellik(xd), ozellik(xt)

    # c1 c2 yi dogrulama setinde seciyorum, test sete en sonda bakiyorum
    secim = []
    en_iyi = None
    for c1 in (0.0, 0.05, 0.1, 0.3):
        for c2 in (0.01, 0.05, 0.1):
            m = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=150)
            m.fit(fe, ye)
            f = f1_score(yd, m.predict(fd))
            secim.append({"c1": c1, "c2": c2, "dogrulama_f1": round(f, 4)})
            print(c1, c2, round(f, 4), flush=True)
            if en_iyi is None or f > en_iyi[0]:
                en_iyi = (f, c1, c2)

    t0 = time.time()
    m = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=en_iyi[1], c2=en_iyi[2], max_iterations=150)
    m.fit(fe, ye)
    egitim_sn = time.time() - t0
    t = time.time()
    tahmin = m.predict(ft)
    ms = (time.time() - t) / len(xt) * 1000
    rapor = classification_report(yt, tahmin, output_dict=True, digits=4)
    sonuc = {
        "test_f1": round(f1_score(yt, tahmin), 4),
        "tur": {k: round(rapor[k]["f1-score"], 4) for k in ("PER", "ORG", "LOC")},
        "c1": en_iyi[1], "c2": en_iyi[2], "dogrulama_f1": round(en_iyi[0], 4),
        "egitim_sn": round(egitim_sn, 1), "cumle_basina_ms": round(ms, 3), "secim": secim,
    }
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/crf.json").write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    Path("sonuclar/tahmin_crf.json").write_text(json.dumps([list(map(str, s)) for s in tahmin], ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in sonuc.items() if k != "secim"}), flush=True)
