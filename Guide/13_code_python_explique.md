# 13 — Le code Python de la Jetson, expliqué pour débuter

Ce fichier lit le code Python du dossier `JetsonNano/` fichier par fichier : à quoi sert chaque fichier, comment il est organisé, et les lignes importantes expliquées une à une. Les formules sont au fichier 11 (traitement d'image) et au fichier 12 (IA) ; ici, on fait le lien entre ces formules et le code.

---

## 1. Le minimum de Python pour lire le code

| Écriture | Sens | Exemple du projet |
|---|---|---|
| `import cv2` | charge une bibliothèque (ici OpenCV) | début de chaque fichier |
| `from a.b import f` | charge seulement `f` du fichier `a/b.py` | `from image_processing.detection import zones` |
| `X = 0.80` (nom en majuscules) | constante de réglage | `SEUIL = 0.80` |
| `def f(x):` | définit une fonction ; le corps est **indenté** de 4 espaces | `def masque(hsv, couleur):` |
| `return a, b` | renvoie un résultat (ici deux valeurs, un *tuple*) | `return label, score` |
| `class C:` | regroupe des données et des fonctions (méthodes) ; `self` désigne l'objet lui-même | `class Vote:` |
| `for z in liste:` | répète pour chaque élément | parcours des zones |
| `if ... elif ... else:` | choix | `if label == "UNKNOWN": continue` |
| `[a, b]`, `(a, b)`, `{"cle": v}` | liste (modifiable), tuple (fixe), dictionnaire (associe une clé à une valeur) | `PLAGES = {"rouge": [...], "bleu": [...]}` |
| `[f(z) for z in L if test]` | liste construite en une ligne | `[z for z in deja if z.couleur == "rouge"]` |
| `"""texte"""` sous une fonction | explication de la fonction (*docstring*) | partout |
| `# texte` | commentaire, ignoré par Python | partout |

**NumPy** (`np`) manipule des tableaux de nombres entiers en une seule opération, sans boucle :

| Écriture | Sens |
|---|---|
| `img.shape` | dimensions : `(480, 640, 3)` = hauteur, largeur, 3 couleurs |
| `img[y:y+h, x:x+w]` | découpe le rectangle de coin `(x, y)` ; attention : **ligne d'abord, colonne ensuite** |
| `m > 0` | tableau de vrai/faux, pixel par pixel |
| `v[masque]` | seulement les pixels où le masque est vrai |
| `a & b`, `a \| b`, `~a` | et, ou, non, pixel par pixel |
| `v.mean()`, `v.std()` | moyenne, écart-type (fichier 11, § 10.2) |

**Contrainte du projet** : la Jetson Nano a Python 3.6, OpenCV 4.1.1 et NumPy 1.13 (JetPack 4.6). Le code n'utilise donc rien de plus récent (pas de `f"..."`, pas de `:=`) ; chaque version est vérifiée avec `py -3.6 -m py_compile`.

---

## 2. Organisation des dossiers

```
JetsonNano/
├── main.py                         programme principal : la boucle caméra → UART
├── requirements.txt                bibliothèques à installer sur le PC
├── camera/
│   ├── acquisition.py              ouvre la webcam USB ou la caméra CSI de la Jetson
│   └── camera_test.py              affiche la caméra seule (test du branchement)
├── image_processing/
│   ├── detection.py                trouve les zones candidates (fichier 11, § 2 à 11)
│   └── red_detection.py            masque rouge seul, pour la méthode par modèles
├── road_sign_recognition/
│   ├── classes.py                  les 29 classes et la zone attendue de chacune
│   ├── classifier.py               méthode par modèles + fonction recognize
│   ├── cnn_classifier.py           lecture par le réseau (fichier 12)
│   └── vote.py                     vote 3 sur 5
├── uart_communication/
│   └── link.py                     lignes SIGN,... vers le STM32
├── models/                         réseau entraîné (panneaux_cnn.onnx) et résultats
├── dataset/templates/              images des modèles (30.png, 50.png, ...)
├── tools/                          outils sur PC : entraînement, mesures
├── tests/test_pipeline.py          tests automatiques
└── essais/                         journaux des essais webcam et mesures
```

**Le trajet d'une image dans le code :**

```
main.py ── cap.read() ──────────────────────────── camera/acquisition.py
   │
   ├── recognize(frame, classifier) ────────────── road_sign_recognition/classifier.py
   │      ├── zones(frame) ─────────────────────── image_processing/detection.py
   │      ├── classifier.predict(zone) ─────────── cnn_classifier.py  ou  classifier.py
   │      └── coherent(zone, ZONE_ATTENDUE[...]) ─ classes.py
   │
   ├── vote.ajoute(label, score) ───────────────── road_sign_recognition/vote.py
   └── link.send_periodique(valide, score) ─────── uart_communication/link.py
```

---

## 3. `main.py` : le programme principal

### 3.1 Les options

```python
parser.add_argument("--csi", action="store_true", help="camera CSI de la Jetson")
parser.add_argument("--port", help="port UART (COM3, /dev/ttyTHS1...) ; absent = simulation")
parser.add_argument("--cnn", action="store_true", help="lire le panneau avec le reseau ...")
```

`argparse` lit ce qu'on tape après `python main.py`. `action="store_true"` : l'option vaut `True` si elle est écrite, `False` sinon.

| Option | Effet |
|---|---|
| *(aucune)* | traitement d'image, puis lecture par le réseau de neurones (Guide 19) |
| `--modeles` | lecture par les modèles dessinés au lieu du réseau (méthode d'origine) |
| `--cnn` | ancienne option, sans effet (le réseau est déjà le défaut) |
| `--csi` | caméra CSI de la Jetson au lieu de la webcam USB |
| `--port /dev/ttyTHS1` | envoie vraiment sur l'UART ; sans cette option, les lignes sont seulement affichées |
| `--image photo.jpg` | traite une seule image |
| `--rapide` | sans transformée de Hough |
| `--log essai.csv` | enregistre temps et résultats de chaque image |
| `--zones dossier` | enregistre 2 zones par seconde (pour constituer des photos d'entraînement) |
| `--sans-ecran` | pas de fenêtre (Jetson pilotée à distance par SSH) |

### 3.2 La préparation

```python
classifier = None
if not args.modeles:
    try:
        from road_sign_recognition.cnn_classifier import CnnClassifier
        classifier = CnnClassifier()                      # lit models/panneaux_cnn.onnx
    except Exception as erreur:      # reseau absent ou illisible : modeles dessines
        print("Reseau indisponible ({}) : modeles dessines a la place".format(erreur))
if classifier is None:
    classifier = Classifier(ROOT / "dataset" / "templates")   # lit les modèles PNG
```

- `try ... except` : si le fichier du réseau manque ou ne peut pas être lu, le programme ne s'arrête pas ; il le dit et lit les panneaux avec les modèles dessinés.
- Les deux classifieurs ont la **même interface** : une méthode `predict(zone)` qui renvoie `(label, score)`. Le reste du programme ne sait pas lequel est utilisé ; c'est ce qui permet de changer de méthode avec une seule option.

### 3.3 La boucle, image par image

```python
while True:
    t0 = time.monotonic()                     # heure de départ, pour mesurer les temps
    ok, frame = cap.read()                    # 1. lire une image
    if not ok:
        break
    images_plates = images_plates + 1 if frame.std() < 4 else 0
    if images_plates == 60:                   # 60 images ≈ 2 s à 30 images/s
        print("ATTENTION : image uniforme depuis 2 s, camera bloquee ou masquee ?")
    t1 = time.monotonic()
    label, score, box = recognize(frame, classifier, hough=not args.rapide)  # 2. trouver et lire
    t2 = time.monotonic()
    valide, moyenne = vote.ajoute(label, score)                               # 3. voter
    link.send_periodique(valide, moyenne, t2)                                 # 4. envoyer
```

- `frame.std() < 4` : l'écart-type de toute l'image (fichier 11, § 10.2) est presque nul quand l'image est uniforme. C'est ce qui s'est passé pendant les essais webcam 2 et 3, quand Windows bloquait la caméra (image grise avec un cadenas).
- `recognize` renvoie le label (`"50"`, `"STOP"` ou `"UNKNOWN"`), le score (0 à 1) et la boîte `(x, y, w, h)` de la zone lue.
- `time.monotonic()` donne une heure qui ne recule jamais ; `t1 - t0` = temps de capture, `t2 - t1` = temps de reconnaissance.

**Images par seconde**, lissées pour ne pas trembler à l'écran :

```python
fps = 0.9 * fps + 0.1 / max(t2 - t0, 1e-3)
```

C'est une moyenne glissante exponentielle : $\text{fps}_n = 0{,}9\,\text{fps}_{n-1} + 0{,}1 \times \frac{1}{\Delta t}$. Chaque nouvelle mesure compte pour 10 %. `max(..., 1e-3)` évite une division par 0.

**Affichage** : rectangle vert si le panneau est lu, orange s'il est refusé (`UNKNOWN`), texte « valide : ... FPS » en haut à gauche. La touche `q` arrête le programme (`cv2.waitKey(1)` attend 1 ms une touche).

**`try ... finally`** : quoi qu'il arrive (erreur, touche `q`), la partie `finally` libère la caméra, ferme l'UART et le journal. Sans cela, la caméra peut rester bloquée pour le programme suivant.

---

## 4. `camera/acquisition.py` : ouvrir la caméra

```python
def open_camera(index=0, csi=False):
    if csi:
        cap = cv2.VideoCapture(pipeline_csi(), cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(index)            # webcam USB n° index
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera inaccessible")
```

La caméra CSI de la Jetson (capteur IMX219) ne se lit pas directement : elle passe par **GStreamer**, une chaîne de traitements vidéo décrite en texte :

```
nvarguscamerasrc                        lit le capteur (avec le processeur d'image de NVIDIA)
! video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1
! nvvidconv                             redimensionne avec le circuit vidéo de la Jetson
! video/x-raw, width=640, height=480, format=BGRx
! videoconvert                          convertit dans le format d'OpenCV
! video/x-raw, format=BGR
! appsink drop=1 max-buffers=1          donne l'image au programme ; jette les anciennes
```

`drop=1 max-buffers=1` est important : si le programme est plus lent que la caméra, il reçoit toujours l'image **la plus récente**, jamais une image en retard.

---

## 5. `image_processing/detection.py` : trouver les zones

Chaque fonction correspond à un paragraphe du fichier 11.

### 5.1 Ce que renvoie la détection

```python
Zone = namedtuple("Zone", "x y w h couleur forme")
```

Un `namedtuple` est un tuple dont les cases ont un nom : `z.x`, `z.couleur`… et `z[:4]` donne `(x, y, w, h)`. Exemple : `Zone(x=210, y=95, w=88, h=90, couleur="rouge", forme="rond")`.

### 5.2 Les réglages

```python
PLAGES = {
    "rouge": [((0, 60, 25), (12, 255, 255)), ((160, 60, 25), (179, 255, 255))],
    "bleu": [((100, 70, 20), (125, 255, 255))],
}
```

Chaque couleur est une liste de plages `(H, S, V) minimum, (H, S, V) maximum`. Le rouge en a deux (les deux bouts du cercle des couleurs, fichier 11, § 3).

### 5.3 Fonctions, dans l'ordre d'appel

| Fonction | Fichier 11 | Ce qu'elle fait |
|---|---|---|
| `hsv_egalise(frame)` | § 2, 3, 4 | flou gaussien 5 × 5, passage en TSV, CLAHE sur V |
| `masque(hsv, couleur)` | § 5, 6 | `cv2.inRange` sur chaque plage, réunion par `\|`, ouverture puis fermeture |
| `forme(contour)` | § 8 | enveloppe convexe ; `"rond"`, `"triangle_haut"`, `"triangle_bas"` ou `None` |
| `_agrandie(contour, k, ...)` | § 9 | boîte agrandie autour du centre de gravité |
| `zones_couleur(m, couleur)` | § 7 | contours extérieurs et trous, tris, forme |
| `cercles_hough(image, k, seuil)` | § 10 | `cv2.HoughCircles` sur une copie réduite |
| `zones_hough_couleur(m, couleur, k)` | § 10.1 | cercles du masque, gardés si 25 % de couleur |
| `zones_claires(frame, hsv, deja, k)` | § 10.2 | disques clairs (fin de limitation) |
| `recouvrement(a, b)` | § 11.1 | IoU de deux boîtes |
| `zones(frame, clair, hough)` | § 11.1 | tout assembler, enlever les doublons |

### 5.4 Lecture commentée de `zones_couleur`

```python
contours, hierarchie = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-2:]
```

`[-2:]` garde les deux derniers résultats : OpenCV 3 renvoie 3 valeurs, OpenCV 4 en renvoie 2. Le code marche donc avec les deux versions.

```python
for c, lien in zip(contours, hierarchie[0] if hierarchie is not None else []):
    x, y, w, h = cv2.boundingRect(c)             # boîte droite qui entoure le contour
    if not 0.7 < w / float(h) < 1.4:             # pas assez carré : ce n'est pas un panneau
        continue                                 # passer au contour suivant
    exterieur = lien[3] < 0                      # pas de parent : contour extérieur
```

`zip` parcourt deux listes en même temps. `continue` saute directement au contour suivant.

```python
    if exterieur:
        boite = _agrandie(c, 1 + 2 * MARGE, largeur, hauteur)      # panneau entier + 8 % de marge
    elif couleur == "rouge":
        boite = _agrandie(c, AGRANDIR_TROU[f], largeur, hauteur)   # trou blanc agrandi 1,45 ou 1,6 fois
    trouvees.append(Zone(*(boite + (couleur, f))))
```

`boite + (couleur, f)` met bout à bout deux tuples : `(x, y, w, h, "rouge", "rond")`. L'étoile de `Zone(*...)` « déballe » le tuple en 6 arguments.

### 5.5 Lecture commentée de `zones`

```python
hsv = hsv_egalise(frame)
k = min(1.0, 320.0 / frame.shape[1])            # facteur de réduction pour Hough
contours, hough_zones = [], []
for couleur in ("rouge", "bleu"):
    m = masque(hsv, couleur)
    contours += zones_couleur(m, couleur)
    if hough:
        hough_zones += zones_hough_couleur(m, couleur, k)
gardees = []
for z in sorted(contours, key=lambda z: z.w * z.h, reverse=True) + \
         sorted(hough_zones, key=lambda z: z.w * z.h, reverse=True):
    if all(recouvrement(z[:4], g[:4]) < 0.5 for g in gardees):
        gardees.append(z)
gardees = gardees[:MAX_COULEUR]                  # au plus 3 zones colorées
if clair and hough:
    gardees += zones_claires(frame, hsv, gardees, k)
return gardees
```

- `sorted(..., key=lambda z: z.w * z.h, reverse=True)` : trie par aire décroissante. `lambda z: z.w * z.h` est une petite fonction sans nom qui calcule l'aire d'une zone.
- Les zones de contours passent **avant** celles de Hough : leur forme est plus sûre.
- `all(... for g in gardees)` est vrai si la zone ne recouvre **aucune** zone déjà gardée.

---

## 6. `road_sign_recognition/classes.py` : une seule liste de classes

```python
VITESSES = ["20", "30", "50", "60", "70", "80", "90", "100", "110", "120"]
CLASSES = VITESSES + ["FIN", "STOP", "CEDEZ", "INTERDIT", ..., "AUTRE"]
```

L'**ordre** de `CLASSES` est l'ordre des 29 sorties du réseau : la sortie n° 0 est « 20 », la n° 28 « AUTRE ». Le changer sans réentraîner ferait lire n'importe quoi.

```python
GTSRB = {0: "20", 1: "30", ..., 14: "STOP", 13: "CEDEZ", ...}

def classe_gtsrb(numero):
    return GTSRB.get(numero, "AUTRE")      # numéro absent du dictionnaire → AUTRE
```

`ZONE_ATTENDUE` associe à chaque classe sa couleur et sa forme, par exemple `"CEDEZ": ("rouge", "triangle_bas")`. Elle sert au contrôle de cohérence (fichier 11, § 11.2) et aux mesures.

---

## 7. `road_sign_recognition/cnn_classifier.py` : lire avec le réseau

```python
class CnnClassifier:
    def __init__(self, modele=DOSSIER / "panneaux_cnn.onnx", seuil=SEUIL):
        self.net = cv2.dnn.readNetFromONNX(str(modele))                       # charge le réseau
        self.labels = modele.with_suffix(".txt").read_text(encoding="utf-8").split()  # 29 noms
```

`__init__` est appelée une seule fois, à la création de l'objet (`CnnClassifier()` dans `main.py`) : le réseau est chargé une fois, pas à chaque image.

```python
    def probabilites(self, roi):
        h, w = roi.shape[:2]
        dy, dx = int(h * (1 - CADRAGE) / 2), int(w * (1 - CADRAGE) / 2)
        roi = roi[dy:h - dy, dx:w - dx]                          # garde le centre (48/56)
        blob = cv2.dnn.blobFromImage(roi, 1 / 127.5, (TAILLE, TAILLE),
                                     (127.5, 127.5, 127.5), swapRB=True)
        self.net.setInput(blob)
        logits = self.net.forward()[0]                           # 29 scores bruts
        e = np.exp(logits - logits.max())
        return e / e.sum()                                       # softmax (fichier 12, § 7)
```

`blobFromImage` fait en une ligne : redimensionner à 48 × 48, passer de BVR à RVB (`swapRB`), calculer $(x - 127{,}5)/127{,}5$, et ranger les nombres dans l'ordre attendu par le réseau (couleur, ligne, colonne).

```python
    def predict(self, roi):
        if roi is None or roi.size == 0 or min(roi.shape[:2]) < 8:
            return "UNKNOWN", 0.0                                # zone vide ou minuscule
        p = self.probabilites(roi)
        k = int(p.argmax())                                      # numéro de la classe la plus probable
        label, score = self.labels[k], float(p[k])
        if label == "AUTRE" or score < self.seuil:
            return "UNKNOWN", score
        return label, score
```

---

## 8. `road_sign_recognition/classifier.py` : modèles et `recognize`

### 8.1 La méthode par modèles

Elle suit le fichier 11, § 12 à 14 :

| Élément du code | Rôle |
|---|---|
| `interieur(zone)` | masque de l'intérieur : enveloppe du rouge, remplie, érodée par une ellipse 13 × 13 |
| `nettoie(contenu, utile, fond_rouge)` | `cv2.connectedComponentsWithStats` numérote les taches ; supprime les petites et celles qui touchent le bord |
| `signature(roi)` | Otsu, recadrage, taille 40 × 24, flou ; renvoie `(fond_rouge, glyphe)` ou `None` |
| `Classifier.__init__` | calcule la signature de chaque modèle PNG, tourné de −8° à 8° |
| `Classifier.scores(roi)` | ZNCC (`cv2.matchTemplate(..., TM_CCOEFF_NORMED)`) avec chaque modèle ; meilleur score par classe |
| `Classifier.predict(roi)` | règle de décision : score ≥ 0,55 et avance ≥ 0,05 |

Une ligne clé de `scores` :

```python
if rouge != fond_rouge:
    continue        # un STOP (fond rouge) ne se compare pas à une limitation (fond blanc)
s = float(cv2.matchTemplate(glyphe, t, cv2.TM_CCOEFF_NORMED).max())
```

`matchTemplate` fait glisser le modèle `t` (rogné de 2 pixels) sur la signature et donne un tableau de scores ; `.max()` garde le meilleur placement (tolérance de ± 2 pixels).

### 8.2 La fonction `recognize` : réunir détection et lecture

```python
def recognize(frame, classifier, candidates=None, hough=True):
    hough = hough and getattr(classifier, "accepte_hough", True)
    liste = zones(frame, hough=hough)
    for z in liste:                                       # de la plus grande à la plus petite
        label, score = classifier.predict(frame[z.y:z.y + z.h, z.x:z.x + z.w])
        attendu = ZONE_ATTENDUE.get(label)
        if label == "UNKNOWN":
            continue                                      # zone refusée : essayer la suivante
        if attendu and z.couleur != "?" and not coherent(z, attendu):
            continue                                      # lecture incohérente avec la zone
        return label, score, tuple(z[:4])                 # première lecture acceptée
    return "UNKNOWN", 0.0, (tuple(liste[0][:4]) if liste else None)
```

- `getattr(classifier, "accepte_hough", True)` lit l'attribut `accepte_hough` du classifieur s'il existe, sinon `True`. La méthode par modèles le met à `False` : sans classe de rejet, elle lisait parfois un 30 comme un 70 dans une zone de Hough mal cadrée.
- Le paramètre `candidates` sert seulement aux anciens outils (détection rouge seule).

---

## 9. `road_sign_recognition/vote.py` : le vote

```python
class Vote:
    def __init__(self, taille=5, minimum=3):
        self.minimum = minimum
        self.historique = deque(maxlen=taille)      # garde automatiquement les 5 dernières lectures

    def ajoute(self, label, score):
        self.historique.append((label, score))
        voix = Counter(l for l, _ in self.historique if l != "UNKNOWN")
        if not voix:
            return "NONE", 0.0
        gagnant, nombre = voix.most_common(1)[0]
        if nombre < self.minimum:
            return "NONE", 0.0
        scores = [s for l, s in self.historique if l == gagnant]
        return gagnant, sum(scores) / len(scores)
```

- `deque(maxlen=5)` : une file de 5 places ; quand on ajoute une 6e lecture, la plus ancienne sort toute seule.
- `Counter` compte les apparitions : `Counter(["50", "50", "30"])` donne `{"50": 2, "30": 1}`.
- `most_common(1)[0]` : la classe la plus fréquente et son nombre de voix.
- `_` dans `for l, _ in ...` : une valeur qu'on n'utilise pas.

---

## 10. `uart_communication/link.py` : parler au STM32

```python
def ligne(label, score):
    if label == "STOP" or label.isdigit():
        confiance = int(round(100 * min(max(score, 0.0), 1.0)))
        return "SIGN,{},{}\n".format(label, confiance)
    return "SIGN,NONE,0\n"
```

- `label.isdigit()` : vrai si le label n'a que des chiffres (`"50"`, `"110"`).
- Les autres panneaux (`"CEDEZ"`, `"FIN"`…) partent en `SIGN,NONE,0` : le code C du STM32 ne connaît que STOP et les nombres (fichier 14, § 5). C'est volontaire : une ligne inconnue serait rejetée.
- `"\n"` : retour à la ligne, qui marque la fin du message pour le STM32.

```python
class Link:
    def __init__(self, port=None, baud=115200):
        if port:
            import serial                                       # pyserial, seulement si un port est donné
            self.serial = serial.Serial(port, baud, timeout=1, write_timeout=0.1)

    def send_periodique(self, label, score, maintenant):
        if self.dernier_envoi is not None and maintenant - self.dernier_envoi < PERIODE_S:
            return False                                        # moins de 200 ms depuis le dernier envoi
        self.send(label, score)
        self.dernier_envoi = maintenant
        return True
```

`write_timeout=0.1` : si l'UART est bloqué, l'écriture abandonne au bout de 0,1 s au lieu de figer tout le programme. `encode("ascii")` transforme le texte en octets avant l'envoi.

---

## 11. Les outils (sur PC seulement)

| Fichier | Commande | Rôle |
|---|---|---|
| `tools/train_cnn.py` | `python tools/train_cnn.py --epochs 25` | entraîne le réseau (fichier 12) |
| `tools/test_detection_gtsrb.py` | `python tools/test_detection_gtsrb.py [--lecture]` | mesure sur 12 630 vraies photos |
| `tools/evaluate.py` | `python tools/evaluate.py --cnn --sequences 40` | banc de scènes dessinées, séquences, temps |
| `tools/generate_signs.py` | `python tools/generate_signs.py` | dessine les modèles PNG de la méthode par modèles |

### 11.1 Le cœur de `train_cnn.py`

```python
for epoque in range(1, args.epochs + 1):
    model.train()                                              # active dropout et BatchNorm d'entraînement
    tirage = torch.multinomial(poids, pas_par_epoque * args.lot, replacement=True)   # tirage équilibré
    for k in range(pas_par_epoque):
        idx = tirage[k * args.lot:(k + 1) * args.lot]           # les 256 images de ce lot
        x = normalise(augmente(x_gpu[idx].float() / 255))      # augmentation puis normalisation
        y = y_gpu[idx]                                         # bonnes réponses
        sortie_reseau = model(x)                               # 1. calcul des 29 logits
        perte = perte_fn(sortie_reseau, y)                     # 2. entropie croisée lissée
        opt.zero_grad(set_to_none=True)                        # 3. efface les gradients du lot précédent
        perte.backward()                                       # 4. rétropropagation
        opt.step()                                             # 5. AdamW modifie les poids
        sched.step()                                           # 6. nouveau taux d'apprentissage (OneCycle)
```

Ces six lignes sont la boucle d'apprentissage de tout réseau de neurones ; les formules de chaque étape sont au fichier 12, § 8 et 9. Après chaque époque, la précision sur la validation est mesurée et le meilleur état est gardé :

```python
if precision_val > meilleur:
    meilleur = precision_val
    meilleur_etat = {k: v.detach().clone() for k, v in model.state_dict().items()}
```

Puis : test officiel GTSRB, export ONNX, et vérification qu'OpenCV donne les mêmes sorties que PyTorch (écart affiché : $2{,}86 \times 10^{-6}$).

### 11.2 Le réseau en PyTorch

```python
def bloc(entree, sortie):
    return nn.Sequential(nn.Conv2d(entree, sortie, 3, padding=1, bias=False),
                         nn.BatchNorm2d(sortie), nn.ReLU(inplace=True))
self.features = nn.Sequential(
    bloc(3, 32), bloc(32, 32), nn.MaxPool2d(2),        # 48 -> 24
    bloc(32, 64), bloc(64, 64), nn.MaxPool2d(2),       # 24 -> 12
    bloc(64, 128), bloc(128, 128), nn.MaxPool2d(2))    # 12 -> 6
```

`nn.Sequential` enchaîne des couches. `bias=False` dans la convolution : la BatchNorm qui suit a déjà son propre décalage $\beta$, un biais serait inutile. Le tableau complet des tailles et paramètres est au fichier 12, § 6.

---

## 12. Les tests automatiques

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```

`unittest` exécute chaque méthode dont le nom commence par `test_`. Chacune vérifie une propriété avec `self.assertEqual`, `self.assertGreaterEqual`… ; si une vérification échoue, le test est marqué en échec avec la valeur obtenue.

| Test | Ce qu'il vérifie |
|---|---|
| `PipelineTest.test_templates` | chaque modèle posé sur fond blanc est reconnu ; un modèle de rejet donne `UNKNOWN` |
| `PipelineTest.test_scenes_perturbees` | 100 scènes dessinées (STOP, 30, 50, 70) : au moins 75 lues, aucune confusion ; aucune fausse alerte sur sens interdit, bloc rouge, scène vide |
| `DetectionTest.test_couleur_et_forme` | STOP, 50, cédez, danger, obligation, fin de limitation trouvés avec la bonne couleur et la bonne forme (au moins 9 scènes sur 10) |
| `DetectionTest.test_scene_vide` | aucune zone sur un fond uni |
| `VoteTest.test_une_image_ratee_ne_remet_pas_a_zero` | une lecture ratée ne casse pas le vote |
| `VoteTest.test_score_moyen` | le score envoyé est la moyenne des voix gagnantes |
| `UartTest.test_format_du_noeud_central` | lignes `SIGN,30,97`, `SIGN,STOP,...`, `SIGN,NONE,0` exactes |
| `UartTest.test_envoi_periodique` | une ligne au plus toutes les 200 ms |
| `CnnTest.test_sorties_connues_du_central` | tous les labels du réseau donnent une ligne que le central accepte |
| `CnnTest.test_scenes_perturbees` | lecture par le réseau de scènes dessinées, au plus 2 fausses alertes |

Résultat actuel : 10 tests, tous OK. Les 4 tests du décodage YOLO ont été supprimés avec YOLO.

---

## 13. Modifier le code sans rien casser

1. Changer un réglage (fichier 06 pour la liste) dans un seul fichier.
2. Relancer les tests : `python -m unittest discover -s tests`.
3. Relancer les mesures : `python tools/test_detection_gtsrb.py` et `python tools/evaluate.py --cnn`.
4. Vérifier la syntaxe pour la Jetson : `py -3.6 -m py_compile main.py` (et chaque fichier modifié).
5. Noter le changement et les mesures dans le Guide.
