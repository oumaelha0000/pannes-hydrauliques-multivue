# Règles pour les agents de code (Claude Code, Codex…)

- **Vérifier** : `python -m pytest -q` doit passer avant et après chaque modification.
- **Protocole d'abord** : les comparaisons principales sont fixées dans `PROTOCOLE.md`. Toute analyse ajoutée ensuite est marquée *exploratoire*.
- **Pas de fuite** : plis groupés par combinaison d'états, normalisation apprise sur le train, aucun réglage sur le test. Les capteurs virtuels CE, CP et SE restent exclus.
- **Comparer** toujours à une référence simple (Random Forest sur statistiques par segment, modèle plat).
- **Rapporter** moyenne, écart-type et test apparié par pli ; écrire aussi les résultats négatifs.
- **Ne pas** committer de données (`data/`) ni modifier `results/` à la main.
- Relecture humaine obligatoire : l'auteur doit pouvoir expliquer chaque ligne.
