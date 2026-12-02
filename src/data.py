"""Banc hydraulique (UCI 447) : 2205 cycles de 60 s, 4 composants à diagnostiquer, 5 vues capteurs."""
import io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "hydraulic.zip"
CACHE = ROOT / "data" / "cycles.npz"
# capteurs virtuels CE, CP, SE exclus : calculés à partir des autres et du refroidisseur.
VUES = {"pression": ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6"], "puissance": ["EPS1"],
        "debit": ["FS1", "FS2"], "temperature": ["TS1", "TS2", "TS3", "TS4"], "vibration": ["VS1"]}
CIBLES = {"refroidisseur": [3, 20, 100], "valve": [73, 80, 90, 100], "pompe": [0, 1, 2], "accumulateur": [90, 100, 115, 130]}
LONG = 600  # 100 Hz moyenné à 10 Hz ; les capteurs à 10 Hz et 1 Hz gardent leur résolution


def _lire(z, nom):
    return pd.read_csv(io.BytesIO(z.read(nom + ".txt")), sep="\t", header=None).values.astype("float32")


def reduire(x, long=LONG):
    """Moyenne par blocs jusqu'à `long` pas (si la série est plus longue)."""
    k = x.shape[-1] // long
    return x if k <= 1 else x[..., :k * long].reshape(*x.shape[:-1], long, k).mean(-1)


def construire():
    with zipfile.ZipFile(ZIP) as z:
        V = {v: np.stack([reduire(_lire(z, c)) for c in cs], 1) for v, cs in VUES.items()}
        prof = pd.read_csv(io.BytesIO(z.read("profile.txt")), sep="\t", header=None).values
    Y = np.stack([np.searchsorted(niv, prof[:, i]) for i, niv in enumerate(CIBLES.values())], 1)
    for i, niv in enumerate(CIBLES.values()):
        assert (np.asarray(niv)[Y[:, i]] == prof[:, i]).all()
    return V, Y, prof[:, 4]


def groupes(Y):
    """Identifiant de la combinaison d'états (144 combinaisons)."""
    return np.unique(Y, axis=0, return_inverse=True)[1].ravel()


def load():
    if not CACHE.exists():
        V, Y, stable = construire()
        np.savez(CACHE, Y=Y, stable=stable, **V)
    z = np.load(CACHE)
    return [z[v] for v in VUES], z["Y"], z["stable"]
