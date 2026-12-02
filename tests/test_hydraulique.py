import numpy as np
import pytest
import torch
from src import data, nets
import run

N_CLS = [3, 4, 3, 4]


def faux(n=40, seed=0):
    r = np.random.default_rng(seed)
    V = [r.normal(size=(n, d, t)).astype("float32") for d, t in ((6, 600), (1, 600), (2, 600), (4, 60), (1, 60))]
    Y = np.stack([r.integers(0, k, n) for k in N_CLS], 1)
    return V, Y


def test_reduire_moyenne_par_blocs():
    x = np.arange(12, dtype="float32").reshape(1, 1, 12)
    assert np.allclose(data.reduire(x, 3), [[[1.5, 5.5, 9.5]]])
    assert data.reduire(x[..., :2], 3).shape[-1] == 2          # déjà court : inchangé


def test_capteurs_virtuels_exclus():
    tous = sum(data.VUES.values(), [])
    assert not {"CE", "CP", "SE"} & set(tous) and len(tous) == 14


def test_groupes_combinaisons():
    Y = np.array([[0, 1, 0, 2], [0, 1, 0, 2], [1, 1, 0, 2]])
    g = data.groupes(Y)
    assert g[0] == g[1] != g[2]


def test_plis_groupes_sans_combinaison_partagee():
    _, Y = faux(200)
    g = data.groupes(Y)
    for tr, te in run.plis(Y, "groupe"):
        assert not set(g[tr]) & set(g[te])


@pytest.mark.parametrize("fusion", ["concat", "partage", "attention"])
def test_sorties_multitache(fusion):
    V, _ = faux(8)
    net = nets.Net([v.shape[1] for v in V], N_CLS, fusion=fusion).eval()
    out = net.split(net([torch.from_numpy(v) for v in V]))
    assert [o.shape for o in out] == [(8, k) for k in N_CLS]


def test_vue_absente_sans_effet():
    """Une vue masquée ne doit plus influencer la prédiction."""
    V, Y = faux(30)
    net, sc = nets.fit(V, Y, N_CLS, 0, epochs=1, fusion="partage", drop=.3)
    a = nets.predict(net, sc, V, missing=(0,))
    V2 = [V[0] * 0 + 5, *V[1:]]
    b = nets.predict(net, sc, V2, missing=(0,))
    assert all(np.allclose(x, y, atol=1e-5) for x, y in zip(a, b))


def test_normalisation_apprise_sur_le_train():
    V, _ = faux(20)
    sc = nets.Scaler().fit(V)
    Z = sc(V)
    assert abs(float(Z[0].mean())) < 1e-4 and abs(float(Z[0].std()) - 1) < 1e-2


def test_rf_vue_absente_remplacee_par_moyenne():
    V, Y = faux(60)
    m = run.RF().fit(V, Y, 0)
    V2 = [V[0] + 100, *V[1:]]
    assert all((a == b).all() for a, b in zip(m.predict(V, (0,)), m.predict(V2, (0,))))


def test_aplatir():
    V, _ = faux(4)
    assert run.aplatir(V)[0].shape == (4, 14, 600)
