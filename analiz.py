import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from seqeval.metrics import f1_score
from seqeval.metrics.sequence_labeling import get_entities

from veri import oku


def varliklar(etiketler):
    return {(s, tur, b, e) for s, et in enumerate(etiketler) for tur, b, e in get_entities(et)}


def alt_f1(gercek, tahmin, secici):
    g = {v for v in gercek if secici(v)}
    t = {v for v in tahmin if secici(v)}
    dp = len(g & t)
    p = dp / max(len(t), 1)
    r = dp / max(len(g), 1)
    return round(2 * p * r / max(p + r, 1e-9), 4), len(g)


def hata_turu(gercek, tahmin):
    say = Counter()
    gk = {(s, b, e): tur for s, tur, b, e in gercek}
    tk = {(s, b, e): tur for s, tur, b, e in tahmin}
    for (s, b, e), tur in gk.items():
        if (s, b, e) in tk:
            say["dogru" if tk[(s, b, e)] == tur else "tur_yanlis"] += 1
        elif any(s2 == s and b2 <= e and e2 >= b for (s2, b2, e2) in tk):
            say["sinir_yanlis"] += 1
        else:
            say["kacan"] += 1
    for (s, b, e) in tk:
        if (s, b, e) not in gk and not any(s2 == s and b2 <= e and e2 >= b for (s2, b2, e2) in gk):
            say["fazladan"] += 1
    return dict(say)


if __name__ == "__main__":
    xe, ye = oku("train")
    xt, yt = oku("test")
    tahminler = {
        "CRF": json.loads(Path("sonuclar/tahmin_crf.json").read_text(encoding="utf-8")),
        "BERTurk": json.loads(Path("sonuclar/tahmin_berturk.json").read_text(encoding="utf-8")),
    }
    gorulen = {(tur, " ".join(xe[s][b:e + 1])) for s, tur, b, e in varliklar(ye)}
    gv = varliklar(yt)
    metin = lambda v: " ".join(xt[v[0]][v[2]:v[3] + 1])
    gruplar = {
        "egitimde_gorulen": lambda v: (v[1], metin(v)) in gorulen,
        "egitimde_gorulmeyen": lambda v: (v[1], metin(v)) not in gorulen,
        "kesmeli": lambda v: "'" in metin(v),
        "tek_kelime": lambda v: v[2] == v[3],
        "uc_kelime_ve_uzun": lambda v: v[3] - v[2] >= 2,
    }
    sonuc = {}
    for ad, p in tahminler.items():
        tv = varliklar(p)
        sonuc[ad] = {"test_f1": round(f1_score(yt, p), 4),
                     "gruplar": {g: alt_f1(gv, tv, f) for g, f in gruplar.items()},
                     "hata": hata_turu(gv, tv)}
    cv, bv = varliklar(tahminler["CRF"]), varliklar(tahminler["BERTurk"])
    sonuc["sadece_berturk_dogru"] = len((gv & bv) - cv)
    sonuc["sadece_crf_dogru"] = len((gv & cv) - bv)
    sonuc["ikisi_de_kacirdi"] = len(gv - bv - cv)
    sonuc["test_varlik"] = len(gv)
    # bazi test cumleleri egitimde de birebir geciyor, onlari cikarinca f1 ne oluyor diye bakiyorum
    egitim_cumle = {" ".join(c) for c in xe}
    yeni = [i for i, c in enumerate(xt) if " ".join(c) not in egitim_cumle]
    s1 = json.loads(Path("sonuclar/tahmin_berturk_s1.json").read_text(encoding="utf-8"))
    sonuc["ortak_cumlesiz"] = {"ortak_cumle": len(xt) - len(yeni)}
    for ad, p in [*tahminler.items(), ("BERTurk_s1", s1)]:
        sonuc["ortak_cumlesiz"][ad] = round(f1_score([yt[i] for i in yeni], [p[i] for i in yeni]), 4)
    Path("sonuclar/analiz.json").write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=1))

    satir = []
    ornek = sorted({v[0] for v in (gv & bv) - cv})[:15] + sorted({v[0] for v in gv - bv - cv})[:15]
    for s in ornek:
        satir.append(" ".join(xt[s]))
        for ad, p in [("gercek", yt)] + list(tahminler.items()):
            satir.append("  %-8s %s" % (ad, ", ".join("%s[%s]" % (" ".join(xt[s][b:e + 1]), tur) for tur, b, e in get_entities(p[s]))))
        satir.append("")
    Path("sonuclar/ornekler.txt").write_text("\n".join(satir), encoding="utf-8")

    bjs = json.loads(Path("sonuclar/berturk.json").read_text())
    cjs = json.loads(Path("sonuclar/crf.json").read_text(encoding="utf-8"))
    turler = ["PER", "LOC", "ORG", "egitimde_gorulmeyen", "kesmeli"]
    adlar = ["kişi", "yer", "kurum", "eğitimde\ngörülmeyen", "kesmeli\n(Ankara'da)"]
    deger = {"CRF": [cjs["tur"][k] for k in turler[:3]] + [sonuc["CRF"]["gruplar"][k][0] for k in turler[3:]],
             "BERTurk": [bjs["tur"][k] for k in turler[:3]] + [sonuc["BERTurk"]["gruplar"][k][0] for k in turler[3:]]}
    x = np.arange(len(turler))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (ad, v) in enumerate(deger.items()):
        b = ax.bar(x + (i - 0.5) * 0.38, v, 0.38, label=ad)
        ax.bar_label(b, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x, adlar, fontsize=9)
    ax.set_ylim(0.5, 1)
    ax.set_ylabel("F1 (test)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("sonuclar/tur_f1.png", dpi=150)
    plt.close()
