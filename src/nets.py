"""Réseau multi-vue et multi-tâche : une liste de vues (n, variables, temps) -> un état par composant."""
import numpy as np
import torch
from torch import nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def encoder(d, w):
    def bloc(a, b, k):
        return [nn.Conv1d(a, b, k, padding=k // 2), nn.BatchNorm1d(b), nn.ReLU()]
    return nn.Sequential(*bloc(d, w, 7), nn.MaxPool1d(2), *bloc(w, w, 5), nn.MaxPool1d(2), *bloc(w, w, 3))


class Net(nn.Module):
    """fusion = 'concat' | 'partage' | 'attention' ; `n_cls` = nombre d'états de chaque composant.
    'partage' : cartes de chaque vue ramenées à 32 pas, concaténées, puis encodeur commun.
    `drop` : probabilité de masquer chaque vue à l'entraînement (au moins une vue reste)."""

    def __init__(self, dims, n_cls, fusion="partage", width=48, drop=0.0):
        super().__init__()
        self.fusion, self.drop, self.n_cls = fusion, drop, list(n_cls)
        self.enc = nn.ModuleList(encoder(d, width) for d in dims)
        if fusion == "partage":
            self.shared = nn.Sequential(nn.Conv1d(width * len(dims), 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU())
            self.out = nn.Linear(128, 64)
        else:
            self.proj = nn.ModuleList(nn.Linear(2 * width, 64) for _ in dims)
            self.att = nn.Linear(64, 1) if fusion == "attention" else None
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(64 * (len(dims) if fusion == "concat" else 1), sum(n_cls)))

    def _masque(self, n, k, dev):
        m = (torch.rand(n, k, device=dev) > self.drop).float()
        vide = m.sum(1) == 0
        m[vide, torch.randint(k, (int(vide.sum()),), device=dev)] = 1
        return m

    def forward(self, views, mask=None):
        n, k, dev = len(views[0]), len(views), views[0].device
        if mask is None:
            mask = self._masque(n, k, dev) if self.training and self.drop else torch.ones(n, k, device=dev)
        self.weights = None
        if self.fusion == "partage":
            h = [nn.functional.adaptive_avg_pool1d(e(x), 32) * mask[:, i, None, None] for i, (e, x) in enumerate(zip(self.enc, views))]
            h = self.shared(torch.cat(h, 1))
            return self.head(torch.relu(self.out(torch.cat([h.mean(2), h.amax(2)], 1))))
        z = torch.stack([torch.relu(p(torch.cat([e(x).mean(2), e(x).amax(2)], 1))) for e, p, x in zip(self.enc, self.proj, views)], 1)
        if self.fusion == "concat":
            return self.head((z * mask[..., None]).flatten(1))
        a = self.att(torch.tanh(z)).squeeze(-1).masked_fill(mask == 0, -1e9).softmax(1)
        self.weights = a.detach()
        return self.head((a[..., None] * z).sum(1))

    def split(self, logits):
        return logits.split(self.n_cls, 1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


class Scaler:
    """Moyenne / écart-type par variable, appris sur le train seulement."""

    def fit(self, views):
        self.s = [(v.mean((0, 2), keepdims=True), v.std((0, 2), keepdims=True) + 1e-6) for v in views]
        return self

    def __call__(self, views):
        return [torch.from_numpy(((v - m) / s).astype("float32")).to(DEV) for v, (m, s) in zip(views, self.s)]


def fit(views, Y, n_cls, seed, epochs=40, lr=2e-3, batch=64, **kw):
    torch.manual_seed(seed)
    sc = Scaler().fit(views)
    X, T = sc(views), torch.from_numpy(np.asarray(Y)).long().to(DEV)
    net = Net([v.shape[1] for v in views], n_cls, **kw).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2 * lr, total_steps=epochs * -(-len(T) // batch))
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(T), device=DEV).split(batch):
            if len(b) > 1:
                opt.zero_grad()
                sum(nn.functional.cross_entropy(o, T[b, j]) for j, o in enumerate(net.split(net([x[b] for x in X])))).backward()
                opt.step()
            sch.step()
    return net.eval(), sc


def predict(net, sc, views, missing=()):
    """Liste de probabilités, une matrice (n, états) par composant ; `missing` = vues absentes au test."""
    X, out = sc(views), []
    with torch.no_grad():
        for i in torch.arange(len(X[0])).split(512):
            m = torch.ones(len(i), len(X), device=DEV); m[:, list(missing)] = 0
            out.append([o.softmax(1).cpu() for o in net.split(net([x[i.to(DEV)] for x in X], m))])
    return [torch.cat(c).numpy() for c in zip(*out)]


def seg_features(views, n_seg=10):
    """Statistiques globales et par segment, pour la référence Random Forest."""
    out = []
    for v in views:
        s = v[..., :v.shape[2] // n_seg * n_seg].reshape(*v.shape[:2], n_seg, -1)
        out += [v.mean(2), v.std(2), v.min(2), v.max(2), np.abs(np.diff(v, axis=2)).mean(2),
                s.mean(3).reshape(len(v), -1), s.std(3).reshape(len(v), -1)]
    return np.concatenate(out, 1)
