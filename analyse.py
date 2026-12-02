"""python analyse.py : tableaux et figures à partir de results/runs.csv (unité statistique = le pli)."""
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import data

R, F = data.ROOT / "results", data.ROOT / "figures"
C = list(data.CIBLES)
B, O, G = "#257de0", "#f47230", "#9c9c9c"


def holm(df):
    df = df.sort_values("p").reset_index(drop=True); k = len(df)
    df["p_holm"] = np.minimum(1, np.maximum.accumulate(df.p.values * (k - np.arange(k))))
    return df


def compare(t, paires):
    return holm(pd.DataFrame([dict(a=a, b=b, diff_pts=100 * (t[a] - t[b]).mean(), gagne=f"{(t[a] > t[b]).sum()}/{len(t)}",
                                   p=stats.wilcoxon(t[a], t[b]).pvalue) for a, b in paires]))


def main():
    d = pd.read_csv(R / "runs.csv", keep_default_na=False)
    d["moyenne"] = d[C].mean(axis=1)
    for c in C:
        d[f"{c}_stable"] = pd.to_numeric(d[f"{c}_stable"], errors="coerce")
    s = d.groupby(["decoupage", "modele", "condition", "vue", "pli"])[[*C, "moyenne"]].mean().reset_index()   # moyenne des graines
    n = s[s.condition == "normal"]
    g = n[n.decoupage == "groupe"]
    tab = g.groupby("modele")[[*C, "moyenne"]].mean()
    tab["et_plis"] = g.groupby("modele").moyenne.std()
    tab["et_graines"] = d[(d.decoupage == "groupe") & (d.condition == "normal")].groupby(["modele", "graine"]).moyenne.mean().unstack().std(axis=1)
    tab = tab.sort_values("moyenne", ascending=False); tab.round(4).to_csv(R / "modeles.csv")

    fuite = n[n.modele.isin(["RF segments", "partage+masquage"])].groupby(["modele", "decoupage"])[[*C, "moyenne"]].mean()
    fuite.round(4).to_csv(R / "fuite.csv")

    full = g.pivot(index="pli", columns="modele", values="moyenne")
    r = s[(s.decoupage == "groupe") & (s.condition == "absente")].groupby(["modele", "pli"]).moyenne.mean().unstack(0)
    prim = pd.concat([compare(full, [("partage+masquage", "RF segments"), ("partage+masquage", "plat")]).assign(condition="tous présents"),
                      compare(r, [("partage+masquage", "partage"), ("partage+masquage", "RF segments")]).assign(condition="vue absente")])
    prim = holm(prim.drop(columns="p_holm"))           # Holm sur les 4 comparaisons du protocole
    prim.round(4).to_csv(R / "comparaisons_principales.csv", index=False)

    rob = s[(s.decoupage == "groupe") & (s.modele.isin(["RF segments", "partage", "partage+masquage"]))]
    rob = rob.groupby(["modele", "condition", "vue"]).moyenne.mean().unstack([1, 2]).round(4)
    rob.to_csv(R / "robustesse.csv")
    rob_c = s[(s.decoupage == "groupe") & (s.condition != "normal") & s.modele.isin(["RF segments", "partage", "partage+masquage"])]
    rob_c = rob_c.groupby(["modele", "condition", "vue"])[C].mean().round(3); rob_c.to_csv(R / "robustesse_par_composant.csv")

    vues = g[g.modele.str.startswith("seule:")].groupby("modele")[C].mean()
    vues.index = [i[6:] for i in vues.index]; vues = vues.loc[list(data.VUES)]; vues.round(4).to_csv(R / "vue_par_composant.csv")

    st = d[(d.decoupage == "groupe") & (d.condition == "normal")].groupby("modele")[[f"{c}_stable" for c in C]].mean().round(4)
    st.to_csv(R / "cycles_stables.csv")
    print(tab.round(3).to_string(), "\n\n", fuite.round(3).to_string(), "\n\n", prim.round(4).to_string(index=False), "\n\n",
          rob.to_string(), "\n\n", rob_c.to_string(), "\n\n", vues.round(3).to_string(), "\n\n", st.to_string(), "\n\n", full.round(3).to_string())

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, m in zip(axs, ["RF segments", "partage+masquage"]):
        x = np.arange(5)
        for j, (dec, c, lab) in enumerate((("aleatoire", G, "plis aléatoires"), ("groupe", B, "plis groupés"))):
            ax.bar(x + (j - .5) * .38, fuite.loc[(m, dec)], .36, color=c, label=lab)
        ax.set_xticks(x, [*C, "moyenne"], rotation=20); ax.set_title(m, loc="left"); ax.set_ylim(0, 1.05)
    axs[0].set_ylabel("F1 macro"); fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center"); fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(F / "fuite.png", dpi=140); plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(9, 6.8), sharey=True); x = np.arange(len(data.VUES) + 1)
    for ax, (cond, mot) in zip(axs, (("absente", "sans"), ("decalee", "décalage"))):
        cols = [("normal", "")] + [(cond, v) for v in data.VUES]
        for i, (m, c) in enumerate((("RF segments", G), ("partage", O), ("partage+masquage", B))):
            ax.bar(x + (i - 1) * .27, [rob.loc[m, k] for k in cols], .25, color=c, label=m)
        ax.set_xticks(x, ["toutes\nnormales", *[f"{mot}\n{v}" for v in data.VUES]]); ax.set_ylim(0, 1.05); ax.set_ylabel("F1 macro moyen")
        ax.set_title("Une vue absente" if cond == "absente" else "Une vue décalée de +1 écart-type (étalonnage faux)", loc="left")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(F / "robustesse.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    im = ax.imshow(vues.values, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(4), C, rotation=20); ax.set_yticks(range(5), vues.index)
    for i in range(5):
        for j in range(4):
            ax.text(j, i, f"{vues.values[i, j]:.2f}", ha="center", va="center", color="white" if vues.values[i, j] > .6 else "#191919")
    ax.set_title("Réseau à une seule vue : F1 macro", loc="left"); fig.colorbar(im, shrink=.8); fig.tight_layout(); fig.savefig(F / "vue_par_composant.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
