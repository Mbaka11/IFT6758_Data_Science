# Notes pour l'évaluation du jalon 2

Format : présentation individuelle de 30 secondes (une diapositive, ici 3 courtes), puis 2 min 30 de questions sur le fonctionnement et la raison d'être des méthodes et du code. Les chiffres viennent du blog du jalon 2.

## À avoir ouvert pendant l'évaluation

- La présentation `presentation jalon 2.pptx`.
- Le notebook `notebooks/milestone_2/2_Feature_Engineering_I.ipynb` et le fichier `ift6758/features/shot_geometry.py`.
- Le notebook `notebooks/milestone_2/5_Advanced_Models.ipynb`.
- Les fichiers `ift6758/models/tracking.py` et `ift6758/models/data.py`.
- Le projet W&B `nhl-xg-milestone-2` (équipe `IFT6758-2026-A02`) et le registre `wandb-registry-model`.

## Discours (environ 30 secondes, en français)

> Je m'appelle Marsel. Pour le jalon 2, j'ai fait trois choses. D'abord la configuration du suivi des expériences avec W&B : chaque essai est enregistré avec sa configuration et ses métriques, et les modèles sont dans un registre. Ensuite la partie 2 : j'ai construit la distance et l'angle de chaque tir par rapport au filet adverse. Le point délicat est de trouver le bon filet. Enfin la partie 5 : XGBoost. Avec seulement distance et angle, il fait comme la régression logistique. Avec les 19 features et un réglage par recherche aléatoire, l'AUC passe de 0,71 à 0,78. Le gain vient des features plus que du réglage, et SHAP montre que la distance domine.

Si le temps est très court, garder seulement la phrase de la partie 5.

## Partie 1 : suivi W&B

**Qu'est-ce qui est enregistré pour chaque essai ?**
Un nom (par exemple `xg-lr-distance-angle`), un type de tâche (`part5-q2`, `part6`...), des tags, et la configuration : hyperparamètres, liste des features, seed du découpage, nombre de tirs d'entraînement et de validation, nom du fichier de données avec son hash SHA-256. Les métriques sont `val/auc`, `val/log_loss` et `val/brier`, avec les quatre figures d'évaluation.

**Pourquoi enregistrer le hash des données ?**
Pour savoir exactement quelle version des données un essai a utilisée et pouvoir le reproduire.

**Comment les modèles sont-ils sauvegardés ?**
Avec `joblib`, avec la liste des features attendues (`{"model", "features"}`). Le fichier est ajouté à l'essai comme artefact de type `model`, puis lié à une collection du registre `wandb-registry-model` portant le même nom.

**À quoi sert le registre ?**
N'importe quel membre de l'équipe peut charger un modèle par son nom, sans passer par des fichiers. La partie 7 télécharge les cinq modèles de l'évaluation finale depuis le registre, et le jalon 3 s'en sert pour changer de modèle dans l'application.

**Où est la clé de l'API ?**
Dans un fichier `.env` local, jamais dans le dépôt.

## Partie 2 : Feature Engineering I

**Comment calcule-t-on la distance et l'angle ?**
On oriente le tir vers le filet visé, placé en (89, 0). La distance est `hypot(89 - x, y)` et l'angle `degrees(atan2(|y|, 89 - x))`. L'angle est non signé : 0° de face, 90° sur la ligne de but, jusqu'à 180° derrière le filet.

**Pourquoi trouver le filet adverse est-il compliqué ?**
Les équipes changent de côté à chaque période. On utilise `homeTeamDefendingSide` quand il existe. Pour les vieux matchs, on déduit la direction des tirs en zone offensive de la même équipe et de la même période, en exigeant un signe de x cohérent. Un seul tir peut suffire comme indice, donc les groupes très petits restent une limite. Les cas contradictoires restent inconnus.

**Pourquoi 426 événements sont-ils écartés ?**
Leur direction ou leurs coordonnées sont inconnues, donc distance et angle sont indéfinis. Tous les modèles sont évalués sur les mêmes tirs.

**Pourquoi les tirs de barrage sont-ils exclus ?**
Ils ne se jouent pas comme un tir en situation de jeu (3 809 événements exclus).

**Que montre le taux de but selon la distance ?**
Il passe de 19,8 % à 0-10 pieds à 2,5 % à 60-70 pieds, puis remonte pour les très longues distances. Cette remontée vient en partie des filets déserts : parmi les buts à 100 pieds ou plus, 675 ont un code de filet désert et 68 non. Elle ne prouve pas que les tirs lointains sont meilleurs.

**Pourquoi des classes de 10 pieds et de 10 degrés ?**
Un compromis entre lisibilité et nombre de tirs par classe. Les classes derrière le filet ont très peu de tirs (par exemple 6 buts sur 11 tirs à 170-180°), donc leur pourcentage n'est pas fiable.

**Comment gère-t-on le filet désert ?**
Avec le `situationCode` : le chiffre du gardien défendant vaut 0. Les valeurs inconnues restent manquantes. 41 cas sont en désaccord avec l'ancienne règle fondée sur l'identifiant du gardien : ils sont signalés, pas corrigés.

**Avez-vous trouvé des erreurs dans les données ?**
Oui : un but de Jakob Silfverberg (match `2019020096`) est codé avec un filet non désert, alors que le résumé de la LNH dit qu'il a marqué dans un filet désert. Un autre cas (Derek MacKenzie, 187 pieds) reste non résolu.

## Partie 5 : XGBoost

**Pourquoi XGBoost ?**
Il apprend des interactions entre features et traite les valeurs manquantes sans imputation. Avec seulement distance et angle, il n'apporte presque rien, ce qui est attendu : le lien est lisse et la régression logistique le capte déjà.

**Pourquoi le log loss et pas l'AUC pour choisir ?**
Pour un xG, on veut des probabilités fiables, pas seulement un bon classement. L'AUC ne dépend que de l'ordre des prédictions. Le log loss pénalise aussi les probabilités mal calibrées. On enregistre quand même l'AUC.

**Comment avez-vous réglé les hyperparamètres ?**
Recherche aléatoire de 50 configurations (`RandomizedSearchCV`), validation croisée stratifiée à 5 plis, sur l'ensemble d'entraînement seulement, pour que la validation reste intacte. Espace : arbres (100 à 500), taux d'apprentissage (0,02 à 0,3), profondeur (3 à 8), poids minimal d'un enfant (1 à 50), échantillonnage des lignes (0,6 à 1) et des colonnes (0,5 à 1), régularisation L2 (0,1 à 20).

**Pourquoi une recherche aléatoire plutôt qu'une grille ?**
Avec 7 hyperparamètres, une grille serait énorme. La recherche aléatoire explore plus de valeurs différentes pour un même budget.

**Quelle configuration est choisie ?**
413 arbres, taux 0,0355, profondeur 6, poids minimal 2,05, lignes 0,773, colonnes 0,916, L2 1,61. Le log loss en validation croisée (0,2643) est presque celui de la validation (0,2641) : pas de surapprentissage de la sélection.

**Pourquoi le réglage apporte-t-il si peu ?**
Les 10 meilleures configurations ont un log loss entre 0,2643 et 0,2646 : c'est un plateau et non un optimum net. Le gros gain vient des features : de 2 à 19 features, l'AUC passe de 0,710 à 0,772. Le réglage ajoute 0,005.

**Pourquoi ne pas régler `scale_pos_weight` ?**
Repondérer les buts déformerait les probabilités, alors qu'on veut des probabilités calibrées.

**Comment lire SHAP ?**
Une valeur SHAP mesure de combien une feature déplace la prédiction d'un tir. On les calcule sur 30 000 tirs d'entraînement pris au hasard et on moyenne les valeurs absolues. La distance pèse 39,5 % du total, puis le type de tir (10,1 %), l'angle (8,0 %), le temps depuis l'événement précédent (7,7 %) et `y` (7,2 %).

**Pourquoi `empty_net` pèse seulement 4,4 % mais compte beaucoup ?**
Parce qu'il s'applique à peu de tirs. Sur ces tirs, sa valeur SHAP est très grande (environ +5 à +9), le plus gros effet du graphique.

**Comment avez-vous choisi 13 features ?**
On classe les features par SHAP, puis on calcule le log loss en validation croisée pour les k meilleures (de 3 à 19). On garde le plus petit k dont le log loss est à moins d'une erreur-type du meilleur : à qualité équivalente, on préfère le modèle simple. Trois stratégies ont été comparées avec les mêmes 5 plis : retirer les features corrélées (il reste 17 features), classer par SHAP, et garder les k meilleures du classement SHAP.

**Les valeurs manquantes ?**
XGBoost les garde et apprend, à chaque séparation, de quel côté les envoyer. Les deux features catégorielles (`shot_type`, `last_event_type`) utilisent une liste fixe de catégories : une valeur jamais vue à l'entraînement devient manquante.

**Pourquoi un découpage stratifié avec une seed ?**
La proportion de buts reste la même (environ 9,5 %) dans l'entraînement et la validation, et la seed 42 rend le découpage reproductible. Une seule fonction le définit, donc tous les modèles sont comparés sur les mêmes 104 028 tirs de validation.

## Limites à reconnaître honnêtement

- Les résultats sont des résultats de validation sur un seul entraînement. Les saisons de test (2023-24) ne sont utilisées qu'aux parties 7 et 8.
- La différence d'AUC entre XGBoost à 2 features et la régression logistique (0,7103 contre 0,7082) peut être nulle d'après un bootstrap : on n'en tire pas de conclusion.
- Les trois features de jeu de puissance sont une reconstruction approximative (voir la partie 4).
- À la partie 8, XGBoost est réentraîné avec les hyperparamètres du notebook, arrondis à 4 chiffres significatifs, car l'objet de recherche n'était pas sauvegardé.

## Avant le passage

- Tester Zoom et le partage d'écran, avec l'enregistrement.
- Ouvrir la présentation et les notebooks listés plus haut, et se connecter à W&B.
- Se chronométrer : 30 secondes de présentation, puis répondre à chaque question en 20 à 30 secondes.
- Prévoir une réponse courte à « qu'est-ce que tu ferais différemment ? » : sauvegarder l'objet de recherche pour réutiliser les hyperparamètres exacts, et vérifier la direction des tirs sur plus de matchs.
