# Reconnaissance des iris avec NumPy

## Reproduire les résultats
Décompresser le dossier entier puis ouvrir un terminal dans le dossier qui contient projet.py. Essais personnels sous Windows avec Python 3.14 et pandas 2.3.3. Pour choisir cette version de Python sous Windows, utiliser py -3.14 -m venv .venv. Vérification complémentaire sous Python 3.12.16 avec pandas 2.2.3.

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python projet.py
    .venv\Scripts\python verifier.py

Sous macOS ou Linux, remplacer .venv\Scripts\python par .venv/bin/python. Avec un environnement déjà configuré, lancer simplement python projet.py puis python verifier.py. Aucun téléchargement de données nécessaire.

## Faire ses propres expériences
Dans projet.py, POIDS multiplie l’écart-type Xavier de toutes les matrices. PAS définit les pas de SGD. Ajouter des valeurs positives en conservant 1.0 dans POIDS et 0.1 dans PAS, ainsi que les valeurs du protocole pour les graphiques de référence. Pour un essai libre indépendant, utiliser la console Python dans le dossier du projet.

    from projet import *
    X,Z,Y,tr,va,te,sc = donnees()
    essai = dict(BASE, act="ELU", k=2., pas=0.03)
    P,h,temps = entrainer(Z[tr],Y[tr],Z[va],Y[va],**essai)
    print(h[-1])

La dernière ligne donne époque, perte et accuracy d’entraînement puis perte et accuracy de validation. Modifier un seul facteur à la fois. Garder le test pour l’évaluation finale. Les nouvelles exécutions remplacent les CSV et figures du même nom. Les documents décrivent l’exécution conservée dans cette archive. Les temps dépendent de la machine.

## Où lire les résultats
- NewIris.csv contient une constante, quatre mesures en cm et trois indicatrices. Les identifiants commencent à 1 hors en-tête. Si le CSV manque, le script le recrée à partir de load_iris.
- projet.py définit la propagation, la dérivée, les optimisations et les comparaisons. figures.py utilise les sorties calculées. verifier.py contrôle le gradient par différences finies et recharge le modèle final.
- resultats/validation.csv regroupe 60 essais croisés, 23 variantes et 3 diagnostics. seuil_02 vide signifie que le seuil n’a pas été atteint. Une patience vide signifie que l’arrêt anticipé est inactif. La colonne act ne s’applique pas à l’ANN sans couche cachée.
- resultats/test.csv donne les évaluations finales prévues. Les fichiers classes, confusion et predictions détaillent les deux MLP sélectionnés et l’ANN. Les métriques sont des proportions. Les CSV utilisent le point décimal et le séparateur point-virgule.
- historiques.csv conserve les mesures à chaque époque avant restauration. Pour arret, lire la ligne 50 pour les poids retenus et la ligne 75 pour l’arrêt. bruit.csv recense les étiquettes artificiellement modifiées, numérotées 0, 1, 2. Le CSV source reste intact.
- modele.npz contient les matrices et biais en alternance, la moyenne, l’écart-type et l’activation. execution.txt résume les CSV de la remise et précise leur provenance. Les figures ROC et PR se superposent pour le modèle final. Celles de Tanh sont fournies pour comparaison.

## Origine et adaptations
R. A. Fisher, Iris (1936), https://doi.org/10.24432/C56C76. Licence indiquée par UCI, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Données utilisées via sklearn.datasets.load_iris, version corrigée, colonnes renommées, ajout de la constante et encodage indicateur. Les supports fournis (devoir ANN/MLP, Suite ANN, captures, test deep.py et RNN Python.docx) ont guidé le protocole. Le code reprend la logique de propagation du cours avec des observations en lignes, softmax multiclasse, biais séparés et validation indépendante.

## Comparaison interactive
Lancer python essai.py et saisir successivement le multiplicateur Xavier et le pas, avec un point ou une virgule. Les cinq entraînements utilisent 200 époques et le même partage. Le dossier essais_libres reçoit un tableau de validation et les courbes. Les partitions et statistiques identiques sont réécrites. Les évaluations de test ne sont pas recalculées.

## Reproduire le tableau de comparaison finale
La commande python projet.py sélectionne les modèles avant de calculer les scores de test. Dans les deux cas, on maximise le F1 macro de validation puis on minimise la perte de validation en cas d’égalité.

- final désigne le meilleur des cinq réseaux à Xavier × 1 et pas 0,1 (Sigmoïde, modele.npz).
- grille désigne le meilleur des 60 essais (Tanh, Xavier × 0,05 et pas 0,5, modele_grille.npz). Lire Tanh_0.05_0.5 dans resultats/test.csv et les fichiers portant le suffixe _grille.
- Le suffixe _Tanh des figures correspond au contrôle Tanh à Xavier × 1 et pas 0,1.
- ANN désigne le réseau sans couche cachée. Dans test.csv, sa ligne est couches_().

Les 12 paires de fichiers dans essais_libres correspondent aux saisies manuelles avec python essai.py. Pour les reproduire, croiser 0.05, 1 et 5 avec 0.001, 0.01, 0.1 et 0.5. Le programme principal calcule déjà ces 60 entraînements.

Les temps du tableau A se calculent en multipliant la colonne secondes de validation.csv par 1 000 pour les cinq lignes du réglage commun dans la grille. Ils varient à chaque exécution. Le contrôle sous Python 3.12 a retrouvé les scores de test. La perte de validation RMSprop varie légèrement (0,2539 contre 0,2489 sous Windows), avec les mêmes accuracy et F1. Pour conserver les mesures de la remise, relancer dans une copie du dossier.
