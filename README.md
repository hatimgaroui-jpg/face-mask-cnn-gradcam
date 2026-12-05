# Face Mask CNN · Classification d’images et Grad-CAM

Peut-on reconnaître le port du masque sur une photo à partir des seules couleurs ? Ce projet compare une régression logistique fondée sur les couleurs à un réseau convolutif qui exploite aussi les formes. Grad-CAM permet ensuite d’examiner les régions qui contribuent à une prédiction.

**Entrée** — Une image centrée sur un seul visage.  
**Sortie** — Classe « avec masque » ou « sans masque », score du modèle et carte d’activation. Le programme ne recherche pas les visages dans une scène.

## Résultats sur 599 images de test

| Modèle | Exactitude | F1 macro |
|---|---:|---:|
| Régression logistique sur les couleurs | 74,46 % | 0,7404 |
| CNN | 92,32 % | 0,9227 |

![Courbes de perte et matrice de confusion](results/evaluation.png)

Le CNN classe correctement 553 images sur 599. Il indique à tort un masque sur 29 des 282 visages sans masque et manque 17 des 317 visages masqués. La première erreur est proportionnellement plus fréquente (10,3 % contre 5,4 %).

Les chiffres détaillés par classe et par époque sont dans [metrics.json](results/metrics.json). Le modèle fourni est celui de l’époque 18, sélectionnée sur la perte de validation.

## Quelles zones influencent le CNN ?

![Cartes Grad-CAM pour quatre cas du jeu de test](results/gradcam.png)

Chaque carte correspond au premier exemple de sa catégorie dans le test. Les photographies sont omises pour éviter de republier des visages. Le jaune indique les contributions positives les plus fortes pour la classe prédite. Chaque carte est normalisée séparément. La commande de prédiction superpose la carte à une image locale.

La dernière couche convolutive produit une grille de 8 × 8. Son agrandissement lisse les contours sans ajouter de précision. Une zone claire peut correspondre au fond ou à un vêtement. Pour le vérifier, on peut comparer la prédiction avant et après recadrage.

## Essayer le modèle fourni

Utiliser Python 3.12 sur un ordinateur 64 bits. Depuis la racine du dépôt, sous Windows PowerShell, exécuter les commandes suivantes. Remplacer le chemin de la photo par celui d’une image que vous avez le droit d’utiliser.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict.py "C:\Photos\visage.jpg"
.\.venv\Scripts\python.exe -m unittest -v
```

Sous Linux, créer et activer un environnement virtuel puis lancer les commandes suivantes.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py photo.jpg
python -m unittest -v
```

Le terminal affiche la classe et le score softmax. Le fichier local `overlay.png` contient la superposition Grad-CAM. Le score n’est pas calibré. Les images restent sur l’ordinateur.

## Reproduire l’expérience

Avec l’environnement activé, lancer `python train.py --output local/run1`. Sous Windows, remplacer `python` par `.\.venv\Scripts\python.exe`. Le premier lancement télécharge une archive publique d’environ 190 Mo. Pour utiliser une copie existante, ajouter `--archive chemin/vers/dataset.zip`. Les résultats peuvent varier légèrement selon le matériel et les bibliothèques.

- **Données.** [Face-Mask-Detection de Chandrika Deb et contributeurs](https://github.com/chandrikadeb7/Face-Mask-Detection/tree/7e500749401bad4bb338790fbdb89b58e41ef2d9/dataset). Seules les images du dossier dataset sont lues. Aucun poids du dépôt source n’est utilisé. Vérifier les conditions de réutilisation des images auprès des sources d’origine.
- **Préparation.** Conversion RVB et redimensionnement en 64 × 64. Sur 4 095 images, 104 doublons sont retirés par empreinte SHA-256 des pixels redimensionnés. Les empreintes et les groupes figurent dans [split.csv](results/split.csv).
- **Répartition.** Tirage stratifié par classe, graine 42. L’augmentation par retournement horizontal est réservée à l’entraînement.

| Groupe | Sans masque | Avec masque | Total |
|---|---:|---:|---:|
| Entraînement | 1 314 | 1 479 | 2 793 |
| Validation | 281 | 318 | 599 |
| Test | 282 | 317 | 599 |

- **Référence.** Régression logistique sur six nombres par image, la moyenne et l’écart-type de chacun des trois canaux de couleur.
- **CNN.** Quatre convolutions de 16, 32, 48 et 64 filtres, trois réductions spatiales, moyenne globale puis deux scores. Optimisation Adam, lots de 64, maximum de 18 époques et arrêt anticipé après quatre époques sans amélioration.
- **Évaluation.** Le F1 macro pondère également les deux classes. Le test est réservé à l’évaluation finale. Les tests logiciels vérifient la séparation des groupes, les images, les résultats enregistrés et le calcul Grad-CAM.

## Limites et prolongement vers la segmentation

Le découpage se fait par image. Des photos proches ou représentant la même personne peuvent figurer dans plusieurs groupes. Les performances peuvent donc être optimistes. Une évaluation sur une autre source serait utile. Ce prototype pédagogique ne convient pas aux décisions de santé ou au contrôle d’accès.

Pour une application agricole, une image peut contenir plusieurs espèces. Il faudrait adapter la sortie à la classification multi-label, générer une carte par espèce et comparer les pseudo-masques à des annotations au pixel avec l’IoU. Cette extension reste à réaliser. Le présent jeu ne fournit pas de contours de référence.

## Références et réalisation

- [Selvaraju et al., Grad-CAM, ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
- [Source des données et crédits](https://github.com/chandrikadeb7/Face-Mask-Detection)

Prototype pédagogique préparé avec l’assistance de ChatGPT pour le code, l’exécution de l’expérience et la documentation.
