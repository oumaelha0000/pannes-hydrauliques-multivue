"""python run.py : protocole de PROTOCOLE.md (plis groupés par combinaison + contrôle aléatoire)."""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, KFold
from src import data, nets

R, SEEDS, K = data.ROOT / "results", (0, 1, 2), 10
N_CLS = [len(v) for v in data.CIBLES.values()]
CFG = {"plat": dict(fusion="concat", width=96), "concat": dict(fusion="concat"), "partage": dict(fusion="partage"),
       "attention": dict(fusion="attention"), "partage+masquage": dict(fusion="partage", drop=.3)}
ROBUSTES = ("partage", "partage+masquage", "RF segments")  # modèles soumis aux pannes


def plis(Y, mode):
    if mode == "groupe":
        return list(GroupKFold(K, shuffle=True, random_state=0).split(Y, Y, data.groupes(Y)))
    return list(KFold(K, shuffle=True, random_state=0).split(Y))


def f1s(Y, preds):
    return {c: f1_score(Y[:, j], p, average="macro") for j, (c, p) in enumerate(zip(data.CIBLES, preds))}


def scenarios(B, sd):
    """Conditions de test : normale, une vue absente, une vue décalée de +1 écart-type (du train)."""
    yield "normal", "", B, ()
    for i, v in enumerate(data.VUES):
        yield "absente", v, B, (i,)
        yield "decalee", v, [b + sd[i] if j == i else b for j, b in enumerate(B)], ()


def aplatir(views):
    """Modèle plat : toutes les variables dans une seule vue (vues à 1 Hz répétées jusqu'à 10 Hz)."""
    return [np.concatenate([np.repeat(x, data.LONG // x.shape[2], 2) for x in views], 1)]


class RF:
    """Un Random Forest par composant ; une vue absente est remplacée par sa moyenne sur le train."""

    def fit(self, A, Y, seed):
        self.moy = [a.mean(0, keepdims=True) for a in A]
        F = nets.seg_features(A)
        self.m = [RandomForestClassifier(300, n_jobs=8, random_state=seed).fit(F, Y[:, j]) for j in range(Y.shape[1])]
        return self

    def predict(self, B, missing=()):
        B = [np.broadcast_to(self.moy[i], b.shape) if i in missing else b for i, b in enumerate(B)]
        F = nets.seg_features(B)
        return [m.predict(F) for m in self.m]


def main():
    t0 = time.time(); V, Y, stable = data.load(); rows = []
    jobs = [("groupe", n) for n in ["RF segments", *CFG, *[f"seule:{v}" for v in data.VUES]]] + [("aleatoire", "RF segments"), ("aleatoire", "partage+masquage")]
    for mode, nom in jobs:
        for k, (tr, te) in enumerate(plis(Y, mode)):
            A, B = [v[tr] for v in V], [v[te] for v in V]
            sd = [a.std((0, 2), keepdims=True) for a in A]
            for seed in SEEDS:
                base = dict(decoupage=mode, modele=nom, pli=k, graine=seed)
                if nom == "RF segments":
                    m = RF().fit(A, Y[tr], seed); pr = lambda B_, miss: m.predict(B_, miss)
                else:
                    a, b, kw = A, B, CFG.get(nom)
                    if nom == "plat":
                        a = aplatir(A)
                    if nom.startswith("seule:"):
                        i = list(data.VUES).index(nom[6:]); a, kw = [A[i]], dict(fusion="concat")
                    net, sc = nets.fit(a, Y[tr], N_CLS, seed, **kw)

                    def pr(B_, miss, nom=nom, net=net, sc=sc):
                        if nom == "plat":
                            B_ = aplatir(B_)
                        if nom.startswith("seule:"):
                            B_ = [B_[list(data.VUES).index(nom[6:])]]
                        return [p.argmax(1) for p in nets.predict(net, sc, B_, miss)]
                sc_list = scenarios(B, sd) if (mode == "groupe" and nom in ROBUSTES) else [("normal", "", B, ())]
                for cond, vue, B_, miss in sc_list:
                    p = pr(B_, miss)
                    rows.append(dict(base, condition=cond, vue=vue, **f1s(Y[te], p),
                                     **{f"{c}_stable": f1_score(Y[te][stable[te] == 0, j], p[j][stable[te] == 0], average="macro") for j, c in enumerate(data.CIBLES)} if cond == "normal" else {}))
            print(mode, nom, "pli", k, round(time.time() - t0), "s", flush=True)
        pd.DataFrame(rows).to_csv(R / "runs.csv", index=False)


if __name__ == "__main__":
    main()
