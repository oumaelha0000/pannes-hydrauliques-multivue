# Diagnostiquer quatre composants d'une machine hydraulique, même avec un capteur absent

Classification **multi-vue et multi-tâche** de séries temporelles. Un banc hydraulique répète des cycles de 60 s ; dans chaque cycle, cinq groupes de capteurs (les **vues**) doivent dire l'état de **quatre composants** : refroidisseur, valve, pompe, accumulateur. Le tout est évalué sur des **combinaisons de pannes jamais vues**.

Les comparaisons principales ont été écrites **avant** les calculs dans [`PROTOCOLE.md`](PROTOCOLE.md).

**En bref**
1. **Un découpage aléatoire gonfle les scores.** Il donne 0,998 de F1. Sur des combinaisons de pannes jamais vues, on tombe à 0,905 (Random Forest) et 0,939 (réseau) : des cycles voisins presque identiques se retrouvaient dans l'entraînement et dans le test.
2. **Si un capteur manque, le réseau entraîné avec masquage tient** (0,92 en moyenne, contre 0,78 sans masquage et 0,82 pour le Random Forest). C'est significatif (p corrigée ≤ 0,02), et vrai pour 10 plis sur 10 contre le même réseau sans masquage.
3. **Si un capteur est mal étalonné, le masquage ne protège pas.** Le réseau tombe à 0,33 avec un débit décalé. Le Random Forest résiste mieux (0,72). Le masquage apprend à se passer d'une vue absente, pas à ignorer une vue fausse.
4. Tous capteurs présents, les modèles ne sont **pas départagés** : réseau masqué contre Random Forest, +3,3 points, p = 0,19.

## Données

[Condition monitoring of hydraulic systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) (UCI, CC BY 4.0, Helwig et al. 2015) : 2 205 cycles, 144 combinaisons d'états.

| Vue | Capteurs | Fréquence utilisée |
|---|---|---|
| Pression | PS1 à PS6 | 100 Hz moyennés à 10 Hz |
| Puissance moteur | EPS1 | 100 Hz moyennés à 10 Hz |
| Débit | FS1, FS2 | 10 Hz |
| Température | TS1 à TS4 | 1 Hz |
| Vibration | VS1 | 1 Hz |

| Composant | États |
|---|---|
| Refroidisseur | 3 %, 20 %, 100 % d'efficacité |
| Valve | 73 %, 80 %, 90 %, 100 % |
| Fuite de pompe | aucune, faible, forte |
| Accumulateur | 90, 100, 115, 130 bar |

Les capteurs *virtuels* CE, CP et SE sont **exclus**. Ils sont calculés à partir des autres capteurs et du refroidisseur, ce qui donnerait la réponse au modèle.

## Méthode

- **Évaluation** : 10 plis **groupés par combinaison d'états**. Une combinaison du test n'a jamais été vue à l'entraînement, mais chaque état pris seul l'a été. Les plis sont les mêmes pour tous les modèles. Un découpage aléatoire sert de contrôle.
- **Métrique** : F1 macro par composant, puis moyenne des quatre. L'unité statistique est le pli. Les comparaisons utilisent un test de Wilcoxon apparié avec correction de Holm sur les 4 comparaisons du protocole. Chaque résultat est la moyenne de 3 graines.
- **Réseaux** (PyTorch sur GPU, 97 000 à 154 000 paramètres) : un encodeur CNN par vue, puis une fusion *plate*, *concaténée*, *partagée* ou par *attention*. Une seule tête de sortie prédit les quatre composants (somme de quatre pertes).
- **Masquage** : à l'entraînement, chaque vue est effacée avec une probabilité de 30 %.
- **Référence** (scikit-learn) : un Random Forest par composant, sur des statistiques globales et sur 10 segments du cycle.
- **Pannes simulées au test** : une vue **absente** (le RF reçoit la moyenne du train), ou une vue **décalée** de +1 écart-type, comme un capteur mal étalonné.

## Résultats

### Combinaisons jamais vues, tous capteurs présents

| Modèle | Refroidisseur | Valve | Pompe | Accumulateur | **Moyenne** |
|---|---|---|---|---|---|
| Partagé | 0,979 | 1,000 | 0,994 | 0,910 | **0,971** |
| Concat | 0,977 | 1,000 | 0,952 | 0,952 | 0,970 |
| Plat | 0,977 | 1,000 | 0,978 | 0,869 | 0,956 |
| Partagé + masquage | 0,964 | 1,000 | 0,975 | 0,816 | 0,939 |
| Attention | 0,982 | 1,000 | 0,867 | 0,879 | 0,932 |
| RF segments | 0,934 | 0,783 | 0,999 | 0,905 | 0,905 |

- L'**accumulateur** est le composant le plus difficile, comme dans la publication d'origine.
- Le masquage a un **coût** quand tout fonctionne : −9 points sur l'accumulateur. Ce coût n'apparaissait pas sur le projet d'activité physique.
- Le RF reconnaît mal la valve à 90 % sur des combinaisons nouvelles (0,78), alors que les réseaux sont parfaits sur la valve.

### Le piège du découpage aléatoire

![Plis aléatoires contre plis groupés](figures/fuite.png)

| Modèle | Plis aléatoires | Plis groupés |
|---|---|---|
| RF segments | 0,998 | 0,905 |
| Partagé + masquage | 0,998 | 0,939 |

Les cycles se suivent par séries d'environ 10 avec le même état et se ressemblent presque à l'identique. Un découpage aléatoire mesure donc surtout la mémoire du modèle. Le même risque existe dès que plusieurs mesures viennent d'un même échantillon, par exemple plusieurs vidéos d'une même culture.

### Capteur absent ou faux

![Robustesse](figures/robustesse.png)

| Modèle | Normal | Vue absente (moyenne des 5) | Débit décalé | Pression décalée |
|---|---|---|---|---|
| RF segments | 0,905 | 0,816 | 0,720 | 0,690 |
| Partagé | 0,971 | 0,779 | 0,314 | 0,450 |
| **Partagé + masquage** | 0,939 | **0,923** | 0,330 | 0,448 |

Comparaisons du protocole (10 plis, p corrigées par Holm) :

| Comparaison | Écart | Plis gagnés | p corrigée |
|---|---|---|---|
| Vue absente : partagé + masquage vs partagé | +14,4 pts | 10/10 | **0,008** |
| Vue absente : partagé + masquage vs RF | +10,6 pts | 9/10 | **0,018** |
| Tous présents : partagé + masquage vs plat | −1,7 pt | 2/10 | 0,13 |
| Tous présents : partagé + masquage vs RF | +3,3 pts | 8/10 | 0,19 |

**À retenir** : le masquage règle le cas « capteur débranché ». Pour un capteur qui envoie des valeurs fausses, il faut d'abord **détecter** le capteur défaillant, puis le masquer. Cette étape n'est pas faite ici. Le Random Forest, qui découpe ses entrées par seuils, se laisse moins entraîner par un décalage.

### Quelle vue pour quel composant ?

![Vue par composant](figures/vue_par_composant.png)

- La **valve** et l'**accumulateur** se lisent dans la pression, le débit et la puissance. La température et la vibration n'en disent presque rien (F1 de 0,12 à 0,46).
- La **pompe** se lit surtout dans le **débit** (0,92).
- Le **refroidisseur** se lit partout, même dans la vibration (0,98). C'est logique physiquement (température de l'huile), mais voir la limite ci-dessous.

## Limites

- **Un seul banc**, 10 plis : un autre banc pourrait se comporter autrement.
- Les trois états du refroidisseur ont été testés **dans trois blocs de temps successifs**. Une dérive lente du banc peut donc aider à le reconnaître. Le découpage par combinaison ne l'empêche pas.
- Panne idéalisée : vue entièrement absente et panne connue ; décalage constant sur toute la vue.
- Le RF à sorties multiples de scikit-learn donnait 0,04 sur la valve lors d'un essai préliminaire. Il a été remplacé, **avant** le calcul principal, par un RF par composant.
- Seuils et réglages non optimisés : ils ont été fixés a priori pour éviter tout réglage sur le test.

## Lancer

```
pip install -r requirements.txt
python telecharger.py        # 73 Mo
python run.py                # ~2 h avec un GPU (RTX 4050)
python analyse.py
python -m pytest -q          # 11 tests
```

| Fichier | Rôle |
|---|---|
| `PROTOCOLE.md` | Hypothèses et comparaisons fixées avant les calculs |
| `src/data.py` | Lecture, vues, combinaisons d'états |
| `src/nets.py` | Réseau multi-vue multi-tâche, entraînement GPU |
| `run.py` | Plis, références, pannes simulées |
| `analyse.py` | Statistiques et figures |
| `AGENTS.md` | Règles de travail avec un agent de code (Claude Code, Codex) |
