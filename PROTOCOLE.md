# Protocole (écrit le 2 décembre 2026, avant tout entraînement)

Les choix ci-dessous sont fixés **avant** de voir un seul résultat. Toute analyse ajoutée ensuite sera signalée comme *exploratoire* dans le README.

## Question
Un banc hydraulique répète des cycles de 60 s. Pour chaque cycle, diagnostiquer l'état de **quatre composants** : refroidisseur (3 états), valve (4), fuite de pompe (3), accumulateur (4). Les capteurs sont regroupés en **cinq vues** : pression (PS1-6), puissance moteur (EPS1), débit (FS1-2), température (TS1-4), vibration (VS1).

Les capteurs virtuels CE, CP et SE sont **exclus**, car ils sont calculés à partir des autres capteurs et du refroidisseur.

## Découpage
- **Principal** : 10 plis groupés par **combinaison d'états** (144 combinaisons). Une combinaison vue au test n'a jamais été vue à l'entraînement, mais chaque état pris isolément l'a été. Les plis sont identiques pour tous les modèles.
- **Contrôle de fuite** : 10 plis aléatoires (cycles voisins, presque identiques, répartis entre entraînement et test). L'écart attendu entre les deux découpages est rapporté de façon descriptive.

## Modèles
- RF sur statistiques par segment (10 segments × moyenne/écart-type + statistiques globales).
- Réseaux : plat (toutes variables ensemble), concat, partagé, attention, **partagé + masquage** (p = 0,3), et un réseau par vue seule.
- Tête **multi-tâche** : un seul réseau prédit les quatre composants.
- 3 graines, 40 époques, réglages fixés a priori.

## Métrique
F1 macro par composant, puis **moyenne des quatre** par pli. L'unité statistique est le pli (n = 10).

## Comparaisons principales (Wilcoxon apparié sur les plis, correction de Holm sur ces quatre comparaisons)
1. Partagé + masquage vs RF segments, tous capteurs présents.
2. Partagé + masquage vs plat, tous capteurs présents.
3. Partagé + masquage vs partagé, moyenne sur les vues manquantes.
4. Partagé + masquage vs RF segments, moyenne sur les vues manquantes. Pour le RF, la vue manquante est remplacée par la moyenne du train.

## Tests de robustesse (au test seulement)
- **Vue absente** : chacune des 5 vues, tour à tour.
- **Décalage d'étalonnage** : +1 écart-type (calculé sur le train) ajouté à tous les canaux d'une vue.

## Analyse secondaire (descriptive)
Matrice vue seule × composant. Attendu physique : température → refroidisseur ; pression → accumulateur et valve.
