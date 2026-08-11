# Analyse d'objet en video

Mini-projet OpenCV realise dans le cadre d'un entrainement aux fondations de la vision par ordinateur.

Le programme analyse une video image par image, isole un objet colore, calcule ses mesures geometriques, annote chaque frame et sauvegarde les resultats.

## Objectif

Le pipeline applique les etapes suivantes :

1. Ouvrir une source video avec `cv.VideoCapture`.
2. Convertir chaque frame de BGR vers HSV.
3. Creer un masque binaire avec `cv.inRange` pour isoler le rouge.
4. Nettoyer ce masque par ouverture et fermeture morphologiques.
5. Extraire les contours externes et ignorer les petites zones.
6. Mesurer l'aire, le centre et la boite englobante de chaque objet retenu.
7. Dessiner ces informations et ecrire une video annotee.
8. Exporter les mesures dans un CSV et generer un graphique final.

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer l'analyse

Place une video dans le dossier du projet, puis execute :

```bash
python analyse_video.py ma_video.mp4
```

Pour traiter sans ouvrir les fenetres OpenCV :

```bash
python analyse_video.py ma_video.mp4 --no-display
```

Pour une webcam :

```bash
python analyse_video.py 0
```

La touche `q` arrete proprement l'analyse lorsque l'affichage est actif.

## Resultats produits

Le dossier `resultats/` contient :

- `video_annotee.mp4` : video avec bounding box, centre et aire ;
- `mesures.csv` : une ligne par objet detecte et par frame ;
- `statistiques.png` : evolution de l'aire et du centre de l'objet principal.

## Parametres HSV

Les valeurs actuelles ont ete reglees pour la video de demonstration `IMG_3202.MP4`, afin d'isoler un rouge sombre :

```python
LOWER_HSV = np.array([165, 90, 35])
UPPER_HSV = np.array([180, 255, 180])
```

Elles devront etre ajustees pour une autre scene, une autre lumiere ou une autre couleur ciblee. En HSV, la teinte (`H`) represente la couleur, la saturation (`S`) sa purete et la valeur (`V`) sa luminosite.

## Limites

Cette approche ne reconnait pas un objet par son sens : elle repere une region ayant une couleur definie. Elle peut donc echouer si le fond contient la meme couleur, si la lumiere change fortement, si l'objet est masque ou si plusieurs objets similaires apparaissent. Pour un projet plus robuste, il faudrait envisager un suivi temporel ou un modele de detection appris.
