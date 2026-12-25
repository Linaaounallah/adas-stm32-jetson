# 19 — Le traitement d'image pas à pas (méthode par défaut, sans YOLO)

Version du 07/12/2026. Ce guide reprend **toute la partie traitement** du programme de la Jetson, de l'image de la caméra jusqu'à la ligne `SIGN,50,96` envoyée au STM32, dans l'ordre où le code l'exécute. Pour chaque étape : ce qu'elle fait en mots simples, sa formule, un exemple chiffré vérifié avec OpenCV, les lignes de code et les réglages, et la diapositive du cours de vision industrielle (M. Charfi, ENSIT ; « P1 » = partie 1, « P2 » = partie 2) quand elle existe. Ce qui ne vient pas du cours est signalé comme tel.

Il décrit aussi les trois changements de cette version :

1. **Retour à la méthode sans YOLO** : `python main.py` utilise le traitement d'image (méthode A) pour trouver le panneau et le petit réseau de neurones (CNN) pour le lire. YOLO n'est plus utilisé depuis le 07/12/2026 : l'option `--yolo` est retirée de `main.py` et ses fichiers ont été supprimés.
2. **Deux améliorations tirées du cours** : la croissance de régions (P2 diapo 110, hystérésis P2 diapo 122) et la granulométrie par ouverture (P2 diapos 137 et 143, séparation de particules P2 diapo 153).
3. **Nouvelles données d'entraînement** : photos belges BelgiumTSC et découpes de scènes de rue GTSDB, en plus de GTSRB et des photos françaises Panoramax.

Pour les notions de base (pixel, flou, TSV, CLAHE, moments, Hough), le Guide 11 va plus lentement ; ce guide-ci suit le code.

> Ouvrir ce fichier dans VS Code avec l'aperçu Markdown (`Ctrl+Maj+V`) pour voir les formules et les images.

---

## 1. Logiciels, applications et matériel utilisés

| Outil | Version | Rôle dans ce travail | Où |
|---|---|---|---|
| Windows 11 + PowerShell | — | Système du PC, terminal où l'on tape les commandes | PC |
| Visual Studio Code | récent | Éditeur de code, aperçu Markdown des guides (`Ctrl+Maj+V`) | PC |
| Python | 3.13 (PC), 3.6 (Jetson) | Langage de tout le programme | PC et Jetson |
| Environnement virtuel `.venv` | — | Dossier `JetsonNano/.venv` qui contient les bibliothèques du projet sans toucher au Python du système | PC |
| OpenCV (`opencv-python`) | 4.x (PC), 4.1.1 (Jetson, JetPack) | Tout le traitement d'image, et lecture du réseau `.onnx` (`cv2.dnn`) | PC et Jetson |
| NumPy | 1.x / 2.x | Calcul sur les tableaux de pixels | PC et Jetson |
| pyserial | 3.5 | Liaison série UART vers le STM32 | PC et Jetson |
| Pillow | ≥ 9 | Légendes accentuées des figures du guide (`tools/figures_traitement.py`) | PC seulement |
| PyTorch + torchvision | 2.11.0 + 0.26.0, version CUDA 12.8 | Entraînement du réseau sur la carte graphique, puis export ONNX | PC seulement |
| Carte graphique NVIDIA RTX 3050 Laptop | pilote NVIDIA | Calcul de l'entraînement (environ 20 fois plus rapide que le processeur) | PC |
| `curl` (inclus dans Windows) | — | Téléchargement des jeux de photos | PC |
| Jetson Nano + JetPack 4.6 | Ubuntu 18.04 | Exécution finale dans la voiture miniature | Jetson |

La Jetson n'a besoin que d'OpenCV, NumPy et pyserial : **PyTorch ne sert que sur le PC**, pour fabriquer le fichier `models/panneaux_cnn.onnx` que la Jetson lit ensuite avec OpenCV.

---

## 2. La chaîne complète en un coup d'œil

```
caméra 640 x 480
  └─ 1. flou gaussien 5x5, passage en TSV, CLAHE sur V           detection.hsv_egalise
  └─ 2. masques rouge et bleu (+ croissance de régions, rouge)   detection.masque
  └─ 3. ouverture 3x3 puis fermeture 5x5                          detection.masque
  └─ 4. contours et trous, test de forme (rond / triangles)       detection.zones_couleur, forme
  └─ 5. tache refusée : granulométrie (ouverture adaptée)         detection.granulometrie
  └─ 6. cercles de Hough (rattrapage, fin de limitation)          detection.zones_hough_couleur, zones_claires
  └─ 7. tri par confiance, doublons supprimés, 3 zones + 1 claire detection.zones
  └─ 8. lecture de chaque zone par le CNN (48 x 48, seuil 0,80)   cnn_classifier.predict
  └─ 9. contrôle de cohérence couleur / forme / classe            classifier.recognize
  └─ 10. vote : 3 fois la même classe sur les 5 dernières images  vote.Vote
  └─ 11. UART toutes les 200 ms : SIGN,<classe>,<score %>         uart_communication.link
```

Les figures de ce guide sont produites par `tools/figures_traitement.py` sur une vraie scène de rue (GTSDB, scène 00668, une limitation 50 vue à environ 40 px de large).

---

## 3. Étape 1 — préparer l'image : flou, TSV, CLAHE

![Étape 1](images/19_etape1_couleurs.jpg)

**Ce que fait le code** (`image_processing/detection.py`) :

```python
def hsv_egalise(frame):
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return cv2.merge((h, s, CLAHE.apply(v)))
```

- **Flou gaussien 5 × 5** : chaque pixel devient une moyenne pondérée de ses voisins, les plus proches comptant le plus. Il enlève le bruit du capteur, qui sinon donnerait des pixels rouges isolés partout. Formule du noyau : $G(x,y)=\dfrac{1}{2\pi\sigma^2}e^{-\frac{x^2+y^2}{2\sigma^2}}$ (cours P1, filtrage ; Guide 11 § 2).
- **Passage en TSV** (teinte, saturation, valeur ; HSV en anglais) : la **teinte** H dit « quelle couleur », la **saturation** S dit « à quel point elle est franche », la **valeur** V dit « à quel point c'est clair ». Une ombre change V mais presque pas H : c'est pour cela qu'on cherche le rouge en TSV et pas en RVB. Dans OpenCV, H va de 0 à 179 (la moitié des degrés), S et V de 0 à 255.
- **CLAHE sur V** (égalisation d'histogramme adaptative et limitée) : l'image est coupée en 8 × 8 tuiles, l'histogramme de chaque tuile est étalé, avec une limite (`clipLimit=2.0`) pour ne pas amplifier le bruit. Un panneau à l'ombre devient assez clair pour passer les seuils. L'égalisation d'histogramme est au cours (P1, amélioration de contraste) ; la version par tuiles CLAHE va un peu plus loin que le cours.

---

## 4. Étape 2 — le masque de couleur et la croissance de régions (amélioration du cours)

![Étape 2](images/19_etape2_masque.jpg)

### 4.1 Le seuillage simple (méthode d'origine)

Un pixel est blanc dans le masque rouge si sa teinte est proche de 0 ou de 180 (le rouge est des deux côtés du cercle des teintes) et s'il est assez saturé et assez clair :

$$
M(x,y)=\begin{cases}255 & \text{si } (H\le 12 \text{ ou } H\ge 160) \text{ et } S\ge 60 \text{ et } V\ge 25\\ 0 & \text{sinon}\end{cases}
$$

```python
PLAGES = {
    "rouge": [((0, 60, 25), (12, 255, 255)), ((160, 60, 25), (179, 255, 255))],
    "bleu": [((100, 70, 20), (125, 255, 255))],
}
```

C'est le seuillage du cours (P2, segmentation par seuillage). **Le défaut constaté sur les vraies photos** : le bord rouge d'un panneau lointain, sale ou à contre-jour n'est pas uniformément saturé. Une partie du bord passe le seuil, une autre non : l'anneau ou le triangle se retrouve **en morceaux**, et aucun morceau n'a la forme d'un panneau.

Baisser le seuil de saturation pour tout le monde ne marche pas : on récupère alors aussi les briques, les toits et les visages.

### 4.2 La solution du cours : la croissance de régions avec deux seuils

Le cours présente la **croissance de régions** (P2 diapo 110, « segmentation par agglomération de pixels ») : on part de germes sûrs et on agrège les pixels voisins qui se ressemblent. Le même principe à deux seuils sert à Canny (P2 diapo 122, **seuillage par hystérésis**) : un pixel faible n'est gardé que s'il est relié à un pixel fort.

Appliqué ici :

- **masque fort** : les seuils habituels ($S\ge 60$, $V\ge 25$), ce sont les germes ;
- **masque faible** : des seuils plus bas ($S\ge 35$, $V\ge 15$) ;
- on fait grandir le masque fort d'un pixel à la fois, **seulement sur des pixels du masque faible**, pendant 2 pas.

Une étape de croissance est une **dilatation conditionnelle** (dilatation du cours, P2 morphologie, puis « ET » avec le masque faible) :

$$
R_0 = F,\qquad R_{k+1} = (R_k \oplus C)\cap f,\qquad \text{résultat} = R_2 \cup F
$$

où $F$ est le masque fort, $f$ le masque faible, $C$ la croix 3 × 3 (le pixel et ses 4 voisins), $\oplus$ la dilatation et $\cap$ le « ET ».

```python
PLAGES_FAIBLES = {
    "rouge": [((0, 35, 15), (12, 255, 255)), ((160, 35, 15), (179, 255, 255))],
}
CROISSANCE = 2
CROIX = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

def croissance(fort, faible, pas):
    m = fort
    for _ in range(pas):
        m = cv2.dilate(m, CROIX) & faible
    return m | fort
```

**Exemple vérifié avec OpenCV** : une ligne de 10 pixels de teinte rouge (H = 5, V = 150), avec les saturations `200 200 50 45 200 200 40 20 20 50`.

| Pixel | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| S | 200 | 200 | 50 | 45 | 200 | 200 | 40 | 20 | 20 | 50 |
| fort ($S\ge 60$) | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| faible ($S\ge 35$) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 |
| après croissance | 1 | 1 | **1** | **1** | 1 | 1 | **1** | 0 | 0 | **0** |

Le trou 2-3 du bord est rebouché, car ses pixels faibles touchent des pixels forts. Le pixel 9 est aussi faible ($S=50$) mais **isolé** : il reste noir. C'est toute la différence avec un simple seuil plus bas.

**Pourquoi seulement sur le rouge** : essayée aussi sur le bleu, la croissance collait les panneaux bleus au ciel (giratoire GTSRB trouvé 87 % → 67 %) et doublait les fausses alertes dans les scènes de rue. Elle est donc limitée au rouge ; c'est écrit dans le commentaire du code.

![Croissance de régions](images/19_cours_croissance.jpg)

*Trois vraies photos : seuils francs seuls (milieu) puis avec la croissance (droite). Le bord rouge, en morceaux au milieu, redevient une forme complète.*

---

## 5. Étape 3 — nettoyer le masque : ouverture et fermeture

```python
NOYAU_OUVERTURE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
NOYAU = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, NOYAU_OUVERTURE)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, NOYAU)
```

- **Ouverture** = érosion puis dilatation : $A\circ B=(A\ominus B)\oplus B$. Elle efface ce qui est plus petit que l'élément structurant (points isolés) sans réduire le reste.
- **Fermeture** = dilatation puis érosion : $A\bullet B=(A\oplus B)\ominus B$. Elle bouche les petits trous et les fentes.

Cours : P2, morphologie mathématique (érosion, dilatation, ouverture, fermeture). L'ouverture est volontairement petite (3 × 3) : en 5 × 5 elle effaçait le bord rouge fin (2 à 3 px) des triangles vus de loin (triangles français trouvés 34,6 % → 54,5 % après ce changement, Guide 10).

---

## 6. Étape 4 — trouver les objets et tester leur forme

![Étape 3](images/19_etape3_formes.jpg)

### 6.1 Contours et trous

```python
contours, hierarchie = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-2:]
```

`RETR_CCOMP` donne deux niveaux : les **contours extérieurs** (le panneau entier) et les **trous** (le disque blanc à l'intérieur d'une limitation). Un trou rond entouré de rouge est un très bon indice : le panneau est ce trou agrandi 1,45 fois (rond) ou 1,6 fois (triangle) autour de son centre de gravité.

### 6.2 Tri par taille et proportions

```python
if not 0.7 < w / float(h) < 1.4:          # un panneau est à peu près aussi large que haut
    return None
if min(w, h) < (TAILLE_MIN if exterieur else 0.6 * TAILLE_MIN):   # TAILLE_MIN = 24 px
    return None
```

### 6.3 Rond ou triangle ? Le rapport de remplissage

Le test se fait sur l'**enveloppe convexe** (le contour « tendu comme un élastique »), qui ignore les dents du bord d'une vraie photo.

$$
\text{rond si } \frac{\text{aire de l'enveloppe}}{\pi r^2}\ \ge 0{,}70
\qquad
\text{triangle si } \frac{\text{aire de l'enveloppe}}{\text{aire du triangle englobant}}\ \ge 0{,}80
$$

où $r$ est le rayon du plus petit cercle englobant.

| Forme | Remplissage du cercle englobant | Décision |
|---|---|---|
| Disque | $\pi r^2/\pi r^2 = 1$ | rond |
| Octogone (STOP) | $2\sqrt2/\pi \approx 0{,}90$ | rond |
| Carré | $2/\pi \approx 0{,}64$ | ni l'un ni l'autre |
| Triangle équilatéral | $\dfrac{3\sqrt3}{4\pi}\approx 0{,}41$ | non rond, puis testé : remplit son triangle englobant à 1 → triangle |

La pointe est **en bas** (cédez le passage) si le sommet isolé du triangle englobant est le plus bas des trois. Les calculs d'aire, de cercle et de triangle englobants sont dans le Guide 11 § 8 ; le cours en donne les outils (P2, descripteurs de forme et moments). Les seuils 0,70 et 0,80 ont été réglés sur photos (Guide 09) : ils ne viennent pas du cours.

---

## 7. Étape 5 — la granulométrie : décoller le panneau de son poteau (amélioration du cours)

**Le défaut constaté** : sur une vraie photo, le masque rouge du panneau touche souvent autre chose de rouge ou de sombre-rouge : le poteau, un mur, un autre panneau. La tache devient « panneau + bout de poteau » : ses proportions et sa forme ne passent plus le test de l'étape 4, et le panneau est perdu.

**Ce que dit le cours** : la **granulométrie** (P2 diapo 143) étudie la taille des objets par des ouvertures de plus en plus grandes ; une ouverture par un disque de diamètre $d$ efface tout ce qui est plus étroit que $d$ (P2 diapo 137, propriétés de l'ouverture) et garde les parties plus larges. C'est aussi la méthode de **séparation de particules collées** des applications industrielles (P2 diapo 153).

**Comment le code l'applique** à chaque tache extérieure refusée (au plus 6 par couleur, les plus grandes) :

1. la tache est **remplie** (contour extérieur dessiné plein) : le pictogramme blanc ne la coupe plus en bandes minces ;
2. elle est **ouverte** par un disque de diamètre $d = 0{,}25 \times \min(w,h)$, arrondi à un nombre impair d'au moins 3 px ;
3. chaque morceau restant repasse le test de forme de l'étape 4.

$$
d=\max\big(3,\ \lfloor 0{,}25\cdot \min(w,h)\rfloor \text{ rendu impair}\big)
$$

Exemples vérifiés : tache de 100 px → disque de 25 px ; 76 px → 19 px ; 40 px → 11 px. Un poteau de 6 px de large disparaît, le disque du panneau (bien plus large que 25 px) reste.

```python
OUVERTURES = (0.25,)
MAX_REESSAIS = 6

def granulometrie(m, c, couleur):
    hauteur, largeur = m.shape
    x, y, w, h = cv2.boundingRect(c)
    tache = np.zeros((h, w), np.uint8)
    cv2.drawContours(tache, [c - (x, y)], -1, 255, -1)        # tache pleine
    trouvees = []
    for fraction in OUVERTURES:
        k = max(3, int(fraction * min(w, h)) | 1)            # diamètre impair
        ouverte = cv2.morphologyEx(tache, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        for morceau in cv2.findContours(ouverte, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)[-2]:
            z = _zone_contour(morceau + (x, y), True, couleur, largeur, hauteur)
            if z is not None:
                trouvees.append(z)
        if trouvees:
            break
    return trouvees
```

`| 1` force le dernier bit à 1 : le nombre devient impair (un élément structurant a besoin d'un centre). `morceau + (x, y)` replace le morceau dans les coordonnées de l'image entière.

![Granulométrie](images/19_cours_granulometrie.jpg)

*À gauche la photo, au milieu la tache pleine collée au poteau (refusée), à droite après ouverture : le poteau a disparu, le panneau est trouvé.*

**Ordre de confiance** : ces zones « après ouverture » passent **après** les contours directs et **avant** les cercles de Hough. Au premier essai elles étaient triées avec les autres par taille ; comme elles sont souvent grandes, elles prenaient la place de la vraie zone dans les 3 gardées. Ce défaut a été vu dans les mesures et corrigé.

---

## 8. Étape 6 — les cercles de Hough

Deux usages, inchangés dans cette version (détail : Guide 11 § 10, cours P2 transformée de Hough) :

- **sur les masques rouge et bleu** : rattraper un sens interdit coupé en deux par sa barre blanche, ou un anneau ouvert. Un cercle est gardé si au moins 25 % du disque est de la couleur ;
- **sur l'image en gris** : trouver la **fin de limitation**, disque blanc ou gris sans couleur. Gardé si l'intérieur est peu saturé ($\bar S\le 90$), non uni (écart-type de $V\ge 12$, à cause des bandes) et plus clair que l'anneau autour ($\bar V_{\text{dedans}}\ge \bar V_{\text{autour}}+10$).

Hough travaille sur une copie réduite à 320 px de large ($k = \min(1, 320/\text{largeur})$) : c'est ce qui le rend assez rapide pour la Jetson. `main.py --rapide` le supprime si la Jetson est trop lente.

---

## 9. Étape 7 — choisir les zones à lire

![Étape 4](images/19_etape4_zones.jpg)

```python
for z in par_taille(contours) + par_taille(reessayees) + par_taille(hough_zones):
    if all(recouvrement(z[:4], g[:4]) < 0.5 for g in gardees):
        gardees.append(z)
gardees = gardees[:MAX_COULEUR]          # 3 zones rouges ou bleues
gardees += zones_claires(...)            # + 1 disque clair au plus
```

Deux zones qui se recouvrent à plus de 50 % sont des doublons ; on garde la plus sûre. Le recouvrement est l'**IoU** (intersection sur union) :

$$
\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A|+|B|-|A\cap B|}
$$

Exemple : deux boîtes 10 × 10 décalées de 5 px : intersection 50, union $100+100-50=150$, IoU $=0{,}33$ : ce ne sont pas des doublons. L'IoU n'est pas dans le cours ; c'est la mesure standard en détection d'objets.

Pourquoi limiter à 3 + 1 zones : chaque zone coûte une lecture par le réseau (0,8 ms sur le PC, sans doute quelques dizaines de millisecondes sur la Jetson, **à mesurer** avec `--log`, Guide 08 § 8) ; au-delà, le gain est faible et le temps augmente.

---

## 10. Étape 8 — lire la zone avec le réseau de neurones

![Étape 5](images/19_etape5_lecture.jpg)

```python
CADRAGE = 48 / 56
dy, dx = int(h * (1 - CADRAGE) / 2), int(w * (1 - CADRAGE) / 2)
roi = roi[dy:h - dy, dx:w - dx]                               # partie centrale
blob = cv2.dnn.blobFromImage(roi, 1 / 127.5, (48, 48), (127.5, 127.5, 127.5), swapRB=True)
logits = self.net.forward()[0]
p = exp(logits - max) / somme                                 # softmax
```

1. **Recadrage** : on garde la partie centrale (48/56 de la zone), exactement comme à l'entraînement, où chaque découpe faisait 56 × 56 et le réseau en voyait 48 × 48.
2. **Mise à l'échelle** en 48 × 48 et **normalisation** : $x=(p-127{,}5)/127{,}5$, donc un pixel noir donne $-1$ et un pixel blanc $+1$. `swapRB=True` remet les couleurs dans l'ordre RVB attendu par le réseau (OpenCV lit en BVR).
3. **Softmax** : le réseau sort un nombre par classe (les « logits » $z_i$), transformés en probabilités :

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Exemple vérifié : logits $(2,\ 1,\ 0)$ → $e^2=7{,}389$, $e^1=2{,}718$, $e^0=1$, somme $11{,}107$ → probabilités $(0{,}665;\ 0{,}245;\ 0{,}090)$. On retranche le plus grand logit avant l'exponentielle (`logits - logits.max()`) : le résultat est le même, mais on évite un dépassement de capacité.

4. **Seuil** : la classe la plus probable n'est acceptée que si $p\ge 0{,}80$ et si ce n'est pas la classe **AUTRE** (« pas un panneau du projet »). Sinon la réponse est `UNKNOWN`.

Le réseau lui-même (convolutions, ReLU, BatchNorm, MaxPool) est expliqué dans le Guide 12 ; le cours en donne les bases (P2, perceptron, apprentissage profond, CNN pour l'aide à la conduite).

---

## 11. Étape 9 — le contrôle de cohérence

Chaque zone connaît sa couleur et sa forme ; chaque classe a une zone attendue (`road_sign_recognition/classes.py`, `ZONE_ATTENDUE`) :

| Classes | Zone attendue |
|---|---|
| Limitations, STOP, sens interdit | rouge, rond |
| Cédez le passage | rouge, triangle pointe en bas |
| Danger, virages, piétons, école | rouge, triangle pointe en haut |
| Obligations, contournement, giratoire | bleu, rond |
| Fin de limitation | clair, rond |

Une lecture incohérente est refusée et la zone suivante est essayée : un « STOP » lu dans un cercle bleu est forcément une erreur. C'est la fusion des deux informations : la forme vient du traitement d'image, le contenu vient du réseau.

---

## 12. Étapes 10 et 11 — le vote et l'envoi au STM32

- **Vote** (`road_sign_recognition/vote.py`) : on garde les 5 dernières lectures ; une classe est validée si elle sort **au moins 3 fois** sur ces 5. Une image ratée au milieu ne remet rien à zéro. Le score envoyé est la moyenne des scores de la classe gagnante.
- **UART** (`uart_communication/link.py`) : une ligne toutes les 200 ms, par exemple `SIGN,50,96`, ou `SIGN,NONE,0` quand rien n'est validé (sert aussi de signe de vie au nœud central).

---

## 13. Ce que les deux améliorations du cours ont apporté (mesures)

Méthode de réglage : les valeurs ont été choisies sur un **sous-ensemble de réglage** (1 040 photos GTSRB, 40 par classe, et les scènes GTSDB 00000 à 00599), puis vérifiées sur des jeux complets. Les **300 scènes GTSDB 00600 à 00899** n'ont servi à aucun réglage : ce sont elles qui disent la vérité.

### 13.1 Choix des réglages (sous-ensemble de réglage, réseau d'avant)

| Réglage | Panneau trouvé, 1 040 photos GTSRB | Panneaux proches lus, scènes 0 à 599 | Fausses alertes, scènes 0 à 599 |
|---|---|---|---|
| Sans rien (version précédente) | 82,0 % | 62,6 % | 5 |
| Croissance 2 pas (rouge) | 83,7 % | 70,0 % | 6 |
| Croissance 4 pas | 82,2 % | — | — |
| Ouverture 0,25 seule | 83,3 % | 62,6 % | 6 |
| **Croissance 2 pas + ouverture 0,25 (retenu)** | **85,0 %** | **71,6 %** | 7 |

### 13.2 Vérification sur les jeux complets (réseau d'avant)

| Mesure | Avant | Après (réglage final : croissance sur le rouge seulement) |
|---|---|---|
| Panneau trouvé, 10 290 photos GTSRB | 81,6 % | **85,2 %** |
| Panneau lu, photos GTSRB | 78,5 % | **81,6 %** |
| Fausses alertes, 2 340 photos GTSRB hors projet | 1,15 % | 1,20 % |
| Panneau lu, 4 088 photos françaises Panoramax | 61,8 % | **65,5 %** |
| Fausses alertes, 9 796 photos françaises hors projet | 1,28 % | 1,21 % |
| Confusions, photos françaises | — | 0,5 % |

Résultats bruts : `JetsonNano/essais/detection_finale_gtsrb.txt`, `lecture_gtsrb_ancien_reseau.txt`, `lecture_fr_ancien_reseau.txt`.

### 13.3 Les 300 scènes de rue jamais vues (réseau d'avant)

| Réglage | Proches trouvés | Proches lus | Lointains lus | Fausses alertes (300 images) | Temps par image (PC) |
|---|---|---|---|---|---|
| Sans rien (version précédente) | 65,8 % | 64,6 % | 3,3 % | 2 + 1 | 35,8 ms |
| Croissance seule | 64,6 % | 62,0 % | 3,7 % | 3 + 1 | — |
| Ouverture seule | 65,8 % | 64,6 % | 3,3 % | 4 + 1 | — |
| Les deux | 64,6 % | 62,0 % | 3,7 % | 5 + 1 | 45,3 ms |

« 2 + 1 » : 2 fausses alertes sur le fond de rue, 1 sur un panneau d'une autre classe. Les temps des lignes du milieu ne sont pas comparables (deux mesures lancées en même temps).

**Lecture honnête** : sur les photos centrées (GTSRB, Panoramax), les deux améliorations font gagner 2 à 4 points. Sur les 300 scènes de rue jamais vues, **elles n'apportent rien** avec le réseau d'avant : 79 panneaux proches, la différence est de 2 panneaux, dans un sens comme dans l'autre selon le réglage, et les fausses alertes passent de 2 à 5 sur 300 images. Le gain vu sur les scènes 0 à 599 ne s'est pas confirmé : c'était en partie un réglage trop ajusté à ces scènes-là. Le § 15.9 montre ce que change le nouveau réseau, entraîné avec ces zones : il supprime les fausses alertes sur ces 300 scènes (5 + 1 → 0 + 0) et lit un panneau proche de plus.

---

## 14. Les données ajoutées pour l'entraînement

### 14.1 Les quatre sources

| Jeu | Contenu | Taille téléchargée | Licence | Partie utilisée |
|---|---|---|---|---|
| GTSRB (Allemagne) | Panneaux découpés, 43 classes | déjà présent | académique | 39 209 photos d'entraînement, 12 630 de test |
| Panoramax (France) | Panneaux français découpés, codes officiels | déjà présent (742 Mo) | etalab-2.0 (libre) | `train` pour apprendre, `val` pour mesurer |
| **GTSDB** (Allemagne) | 900 scènes de rue entières, panneaux repérés | déjà présent (mesures) | académique | **nouveau pour l'entraînement** : scènes 00000 à 00599 seulement |
| **BelgiumTSC** (Belgique) | 62 sortes de panneaux, dessin très proche du français | **nouveau** : 248 Mo (Training 171 Mo, Testing 77 Mo) | académique, à citer | Training pour apprendre, Testing pour mesurer |

Référence à citer dans le rapport pour BelgiumTSC : R. Timofte, K. Zimmermann, L. Van Gool, *Multi-view traffic sign detection, recognition, and 3D localisation*, Machine Vision and Applications, 2014.

### 14.2 Le principe : passer chaque photo par notre propre détection

Le réseau ne voit jamais une photo telle quelle : il voit **la zone que notre détection découpe**, avec son cadrage, ses marges et ses défauts. Pour qu'il apprenne exactement ce qu'il verra dans la voiture, chaque photo d'entraînement passe d'abord par `image_processing/detection.py` :

- **photos découpées** (BelgiumTSC, Panoramax) : la photo est agrandie et entourée de son bord prolongé (`mise_en_scene`), pour ressembler à un panneau dans une scène ; la zone trouvée par la détection qui correspond au panneau devient un exemple de sa classe ;
- **scènes de rue** (GTSDB) : chaque zone proposée par la détection est comparée aux vrais panneaux repérés. Si elle recouvre un panneau (IoU > 0,4), elle devient un exemple de la classe de ce panneau. Si elle tombe sur le fond de rue (IoU ≤ 0,1), elle devient un exemple **AUTRE**, au plus 3 par scène.

Ce dernier point est le plus utile : ces exemples AUTRE sont **les vraies fausses alertes** de notre détection (feux arrière, enseignes, vêtements rouges, toits). Le réseau apprend à les refuser.

Comme la détection a changé (croissance + granulométrie), les découpes Panoramax ont été refaites : 71,2 % des panneaux du projet sont maintenant trouvés dans `train` (66,9 % avant) et 69,1 % dans `val`. Les anciennes découpes sont gardées sous `cache_56_train_detection_v1.npz` et `cache_56_val_detection_v1.npz`.

### 14.3 Correspondance des panneaux belges avec nos classes

Les 62 dossiers BelgiumTSC (00000 à 00061) ont été attribués en regardant les photos de chaque dossier (`road_sign_recognition/classes.py`, `BELGIQUE`) :

| Dossiers BelgiumTSC | Classe du projet |
|---|---|
| 0, 1, 2, 8 à 18 | DANGER |
| 5, 6 | DOUBLE_VIRAGE |
| 7 | ECOLE |
| 19 | CEDEZ |
| 21 | STOP |
| 22 | INTERDIT |
| 34 | OBLIG_TOUT_DROIT |
| 36 | OBLIG_TOUT_DROIT_DROITE |
| 37 | GIRATOIRE |
| 3, 4, 32, 35 | **écartés** |
| tous les autres | AUTRE |

Pourquoi écarter 4 dossiers : le 32 met **toutes** les limitations de vitesse ensemble (30, 50, 70…), le 35 mélange les flèches à gauche et à droite, et sur les petites photos des dossiers 3 et 4 le sens du virage n'est pas sûr. Les garder aurait appris de fausses réponses au réseau.

### 14.4 Ce que la préparation a produit

| Source | Photos | Découpes gardées | Fichier |
|---|---|---|---|
| BelgiumTSC Training | 4 185 | 3 020 | `dataset/belgiumts/cache_56_Training.npz` |
| BelgiumTSC Testing (mesure seulement) | 1 932 | 1 467 | `dataset/belgiumts/cache_56_Testing.npz` |
| GTSDB, scènes 0 à 599 | 600 scènes | 1 646 (174 panneaux du projet, 13 autres panneaux, 1 472 fonds de rue) | `dataset/gtsdb/cache_56_gtsdb.npz` |
| Panoramax `train` | — | 53 663 | `dataset/panoramax_fr/cache_56_train.npz` |
| Panoramax `val` (mesure seulement) | — | 13 917 | `dataset/panoramax_fr/cache_56_val.npz` |

Les taux de détection par classe sont dans `JetsonNano/essais/preparation_belgiumts.txt`, `preparation_gtsdb_cnn.txt` et `preparation_panoramax_detection_v2.txt`.

---

## 15. Le réseau de neurones expliqué pas à pas (niveau débutant)

Le Guide 12 reprend l'IA depuis zéro. Ici, on suit **notre** réseau, couche par couche, avec ses vrais nombres. Tous les comptes ci-dessous ont été recalculés avec Python.

### 15.1 L'idée en une phrase

Le réseau est une **grande fonction** : elle reçoit les 48 × 48 × 3 = 6 912 nombres d'une image et rend 29 nombres, un par classe. Elle contient **1 474 813 nombres réglables** (les « poids »). Au départ ils sont tirés au hasard et le réseau répond n'importe quoi ; l'**entraînement** les ajuste petit à petit, sur des dizaines de milliers d'exemples dont on connaît la bonne réponse, jusqu'à ce qu'il réponde juste. Personne n'écrit à la main « un STOP a 4 lettres blanches » : le réseau le découvre seul à partir des exemples.

Le cours présente ce principe (P2 : perceptron, fonctions d'activation, apprentissage automatique et profond, « CNN et vision par ordinateur… aide à la conduite autonome »).

### 15.2 Un neurone

Un neurone fait une somme pondérée de ses entrées, ajoute un biais, puis applique une fonction d'activation :

$$
y=\mathrm{ReLU}\Big(\sum_i w_i x_i + b\Big),\qquad \mathrm{ReLU}(z)=\max(0,z)
$$

Exemple : entrées $x=(0{,}5;\ -1;\ 0{,}2)$, poids $w=(0{,}8;\ 0{,}3;\ -0{,}5)$, biais $b=0{,}1$.
Somme : $0{,}4-0{,}3-0{,}1+0{,}1=0{,}1$, donc $y=\mathrm{ReLU}(0{,}1)=0{,}1$. Si la somme avait été négative, $y$ vaudrait 0 : le neurone « ne s'allume pas ».

ReLU (P2, fonctions d'activation) est ce qui permet au réseau d'apprendre autre chose que des droites : sans elle, empiler des couches reviendrait à une seule somme pondérée.

### 15.3 La convolution : un neurone qui balaie l'image

Dans une image, un même motif (un bord, un coin, un arrondi) peut être n'importe où. Une **convolution 3 × 3** est un petit neurone à 9 poids par canal (le « noyau ») qu'on fait glisser sur toute l'image : en chaque position il multiplie les 9 pixels par ses 9 poids et additionne.

$$
S(x,y)=\sum_{c}\sum_{i=-1}^{1}\sum_{j=-1}^{1} K_c(i,j)\, I_c(x+i,\ y+j)
$$

Exemple : noyau qui détecte un bord vertical (sombre à gauche, clair à droite), appliqué à un morceau d'image qui contient justement ce bord :

$$
K=\begin{pmatrix}-1&0&1\\-1&0&1\\-1&0&1\end{pmatrix},\quad
I=\begin{pmatrix}0&0&1\\0&0&1\\0&0&1\end{pmatrix}
\ \Rightarrow\ S=3\times(-1\cdot 0+0\cdot 0+1\cdot 1)=3
$$

Sur une zone uniforme, la même opération donne 0. C'est exactement le filtre de Prewitt du cours (P2, détection de contours) : **la différence est que le réseau choisit lui-même ses noyaux** pendant l'entraînement, au lieu qu'on les écrive. Les premières couches apprennent des bords et des couleurs ; les suivantes combinent ces bords en morceaux de chiffres, d'anneaux, de flèches.

`padding=1` ajoute un bord d'un pixel autour de l'image : la sortie garde la même taille que l'entrée.

### 15.4 BatchNorm, MaxPool, Dropout

- **BatchNorm** (normalisation par lot) : remet chaque canal autour de 0 avec un écart-type de 1, puis le réétale avec deux nombres appris $\gamma$ et $\beta$ :
$$\hat x=\gamma\,\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta$$
L'apprentissage devient plus rapide et plus stable. (Hors cours.)
- **MaxPool 2 × 2** : garde le plus grand des 4 nombres de chaque carré 2 × 2 ; l'image est divisée par 2 en largeur et en hauteur. Exemple : $\begin{pmatrix}1&5\\3&2\end{pmatrix}\to 5$. Le réseau devient moins sensible à un décalage d'un pixel, et les couches suivantes « voient » une plus grande partie du panneau.
- **Dropout 0,4** : pendant l'entraînement seulement, 40 % des neurones sont éteints au hasard à chaque passage. Le réseau ne peut pas compter sur un seul détail et apprend plusieurs indices à la fois ; il généralise mieux aux photos qu'il n'a jamais vues. (Hors cours.)

### 15.5 Notre réseau, couche par couche

Fichier `tools/train_cnn.py`, classe `PetitCNN`. Les tailles sont « hauteur × largeur × canaux ».

| Couche | Sortie | Nombres réglables | Calcul |
|---|---|---|---|
| Image d'entrée | 48 × 48 × 3 | — | — |
| Conv 3×3, 3 → 32, BatchNorm, ReLU | 48 × 48 × 32 | 864 + 64 | $3\times32\times9$ ; BatchNorm $2\times32$ |
| Conv 3×3, 32 → 32, BatchNorm, ReLU | 48 × 48 × 32 | 9 216 + 64 | $32\times32\times9$ |
| MaxPool 2×2 | 24 × 24 × 32 | 0 | |
| Conv 3×3, 32 → 64, BatchNorm, ReLU | 24 × 24 × 64 | 18 432 + 128 | $32\times64\times9$ |
| Conv 3×3, 64 → 64, BatchNorm, ReLU | 24 × 24 × 64 | 36 864 + 128 | $64\times64\times9$ |
| MaxPool 2×2 | 12 × 12 × 64 | 0 | |
| Conv 3×3, 64 → 128, BatchNorm, ReLU | 12 × 12 × 128 | 73 728 + 256 | $64\times128\times9$ |
| Conv 3×3, 128 → 128, BatchNorm, ReLU | 12 × 12 × 128 | 147 456 + 256 | $128\times128\times9$ |
| MaxPool 2×2 | 6 × 6 × 128 | 0 | |
| Flatten (mise à plat) | 4 608 | 0 | $6\times6\times128$ |
| Dropout 0,4 + Linear 4 608 → 256 + ReLU | 256 | 1 179 904 | $4\,608\times256+256$ |
| Dropout 0,4 + Linear 256 → 29 | 29 | 7 453 | $256\times29+29$ |
| **Total** | | **1 474 813** | |

Pour lire une zone, le réseau fait environ **88 millions de multiplications**, presque toutes dans les convolutions. Sur le processeur du PC, cela prend 0,8 ms.

Les convolutions n'ont pas de biais (`bias=False`) parce que le $\beta$ de la BatchNorm qui suit joue déjà ce rôle. Le réseau n'utilise que des couches simples (Conv, BatchNorm, ReLU, MaxPool, Flatten, Linear) : ce sont celles que l'OpenCV 4.1.1 de la Jetson sait lire.

### 15.6 Les 29 sorties

`20, 30, 50, 60, 70, 80, 90, 100, 110, 120, FIN, STOP, CEDEZ, INTERDIT, VIRAGE_GAUCHE, VIRAGE_DROITE, DOUBLE_VIRAGE, PIETONS, ECOLE, DANGER, OBLIG_DROITE, OBLIG_GAUCHE, OBLIG_TOUT_DROIT, OBLIG_TOUT_DROIT_DROITE, OBLIG_TOUT_DROIT_GAUCHE, CONTOURNER_DROITE, CONTOURNER_GAUCHE, GIRATOIRE, AUTRE`

La dernière, **AUTRE**, veut dire « ce n'est pas un panneau du projet » : un autre panneau, un feu arrière, une enseigne. Sans elle, le réseau serait obligé de choisir un panneau même devant un toit rouge. Les 29 nombres de sortie passent par le softmax (§ 10) et deviennent des probabilités.

### 15.7 Comment le réseau apprend

**1. Mesurer l'erreur : l'entropie croisée.** Pour une image dont la bonne classe a reçu la probabilité $p$, l'erreur (la « perte ») vaut :

$$
L=-\ln p
$$

Si $p=0{,}665$ (exemple du § 10) : $L=-\ln 0{,}665=0{,}408$. Si $p=0{,}99$ : $L=0{,}01$. Si $p=0{,}01$ : $L=4{,}6$. Plus le réseau se trompe avec assurance, plus il est puni. Petit réglage en plus, le **lissage des étiquettes** (`label_smoothing=0.05`) : on demande au réseau 95 % de certitude au lieu de 100 %, pour qu'il ne devienne pas trop sûr de lui sur des photos mal cadrées.

**2. Corriger les poids : la descente de gradient.** Pour chaque poids, on calcule dans quel sens il faut le bouger pour faire baisser la perte (la dérivée $\partial L/\partial w$, obtenue par **rétropropagation**, P2), et on fait un petit pas dans ce sens :

$$
w \leftarrow w-\eta\,\frac{\partial L}{\partial w}
$$

$\eta$ est le **pas d'apprentissage**. Exemple : $w=0{,}50$, dérivée $0{,}20$, $\eta=0{,}003$ → $w=0{,}50-0{,}0006=0{,}4994$. Chaque pas est minuscule, mais il y en a plusieurs milliers.

Ce que le code utilise en pratique :

| Réglage | Valeur | Pourquoi |
|---|---|---|
| Optimiseur | AdamW, pas 0,002, `weight_decay` 0,0005 | Adam adapte le pas de chaque poids ; le `weight_decay` tire légèrement tous les poids vers 0 (le réseau évite les solutions extrêmes) |
| Pas variable (OneCycle) | monte jusqu'à 0,003 puis redescend presque à 0 | grands pas au début pour avancer vite, petits pas à la fin pour s'affiner |
| Lot | 256 images à la fois | la carte graphique traite 256 images en parallèle ; la direction de correction est la moyenne sur ces 256 |
| Époques | 20 | une époque = autant d'images tirées qu'il y en a dans le jeu d'entraînement |
| Tirage équilibré | chaque panneau a autant de chances d'être tiré ; AUTRE reçoit 10 % des tirages (`--part-autre 0.10`) | sinon le réseau verrait 50 fois plus de DANGER que de GIRATOIRE et négligerait ce dernier ; la part d'AUTRE est expliquée au § 15.8 |

**3. Varier les exemples : l'augmentation.** À chaque tirage, l'image est modifiée au hasard sur la carte graphique (fonction `augmente`) : rotation de ±10°, échelle de 0,80 à 1,15, décalage de ±8 %, luminosité, contraste, saturation, flou une fois sur trois, bruit. Jamais de miroir : un 30 retourné n'est plus un 30, une flèche à droite deviendrait une flèche à gauche. Le réseau voit ainsi chaque panneau sous des dizaines d'aspects et résiste mieux à la vraie caméra.

**4. Vérifier sans tricher.** Trois sortes de données, toujours séparées :

| Données | Servent à | Le réseau les voit-il pendant l'apprentissage ? |
|---|---|---|
| Entraînement | Corriger les poids | oui |
| Validation (1 panneau physique sur 10 de GTSRB, 1 photo sur 10 de Panoramax `train`) | Choisir la meilleure époque | non, seulement mesuré |
| Test (GTSRB test, Panoramax `val`, BelgiumTSC Testing, scènes GTSDB 600 à 899) | Donner le résultat final | jamais |

À la fin de chaque époque, la précision de validation est mesurée ; **le réseau gardé est celui de la meilleure époque**, pas forcément de la dernière.

**5. Exporter pour la Jetson.** Le réseau est enregistré au format **ONNX** (`models/panneaux_cnn.onnx`, opset 11), un format standard que `cv2.dnn` sait lire. Le script vérifie que OpenCV et PyTorch donnent la même réponse sur des images de test avant de terminer. La Jetson n'a ensuite besoin ni de PyTorch ni de la carte graphique du PC.

### 15.8 Le nouvel entraînement : ce qui a été essayé

**Les données.** Le réseau d'avant (essai 3) avait appris sur GTSRB et les photos françaises. Le nouveau apprend aussi sur les photos belges et sur les découpes des scènes GTSDB 0 à 599 (§ 14), et sur les découpes Panoramax refaites avec la nouvelle détection. Au total, **83 580 images d'entraînement**, réparties ainsi :

| Source | Images d'entraînement |
|---|---|
| GTSRB (sans la validation) | 23 490 |
| Fonds sans panneau tirés des photos GTSRB (AUTRE) | 3 000 |
| Panneaux dessinés (modèles du projet, déformés) | 4 100 |
| Photos françaises Panoramax `train` (sans la validation) | 48 324 |
| Photos belges BelgiumTSC Training | 3 020 |
| Découpes des scènes GTSDB 0 à 599 | 1 646 |
| **Total** | **83 580** |

Sur ces 83 580 images, 48 699 sont des AUTRE : c'est de loin la plus grosse classe.

**Le problème rencontré.** Avec le tirage équilibré, chaque classe reçoit 1/29 des tirages, soit 3,4 %, AUTRE comprise. Or AUTRE est la classe la plus variée (feux, enseignes, panneaux étrangers, fonds de rue) : c'est elle qui empêche les fausses alertes. Le premier essai avec les nouvelles données (essai 5) lisait mieux les photos belges, mais acceptait **plus** de faux panneaux sur les photos françaises (151 au lieu de 82). Le réseau ne voyait pas assez souvent les exemples à refuser.

**La correction.** Une nouvelle option de `train_cnn.py`, `--part-autre`, fixe directement la part des tirages donnée à AUTRE. Les 28 autres classes se partagent le reste à parts égales. Si $n$ classes sont présentes et qu'on veut une part $q$ pour AUTRE, son poids est multiplié par :

$$
f=\frac{q}{1-q}\,(n-1)
$$

Exemple : $q=0{,}10$, $n=29$ → $f=\frac{0{,}10}{0{,}90}\times 28=3{,}11$. La probabilité de tirer AUTRE devient $\frac{3{,}11}{3{,}11+28}=0{,}10$ : c'est bien 10 %.

**Les essais.** Chaque réseau a été entraîné une fois, avec la même graine de hasard (`--seed`), en 7 à 11 minutes sur la RTX 3050 :

| Essai | Données | Réglage | Dossier |
|---|---|---|---|
| 3 (ancien) | GTSRB + France | 20 époques | `models/essai3_petit_fr/` |
| 5 | + Belgique + scènes GTSDB | 20 époques | `essai5_petit_fr_be_scenes/` (supprimé) |
| 6 | idem | 30 époques | `essai6_petit_30_epoques/` (supprimé) |
| 7 | idem | AUTRE = 25 % des tirages | `essai7_petit_autre25/` (supprimé) |
| 8 | idem | AUTRE = 25 %, 30 époques | `essai8_petit_autre25_30_epoques/` (supprimé) |
| **9 (retenu)** | idem | **AUTRE = 10 % des tirages** | `models/essai9_petit_autre10/` |

![Courbe d'entraînement de l'essai 9](images/19_courbe_entrainement.png)

*Courbe de l'essai 9. À gauche, la perte baisse vite pendant les 3 premières époques, puis lentement. Elle ne descend pas sous 0,4 à cause du lissage des étiquettes et de l'augmentation, et c'est normal. À droite, la précision d'entraînement (bleu) et celle de validation (orange, vert) restent proches. Le réseau n'apprend donc pas « par cœur ». La meilleure époque, gardée, est la 20ᵉ.*

### 15.9 Résultats : ancien réseau contre nouveau

**Sur les découpes** (le réseau seul, `tools/comparer_reseaux.py`). Tous les réseaux voient exactement les mêmes images, par OpenCV comme sur la Jetson. « Lus ≥ 0,8 » : panneaux lus juste avec une confiance d'au moins 0,80, le seuil du programme. « Faux » : zones AUTRE acceptées comme un panneau. « Crit. » : une vitesse lue à la place d'une autre et acceptée.

| Jeu de test | Réseau | Lus | Lus ≥ 0,8 | Faux | Crit. |
|---|---|---|---|---|---|
| GTSRB test (10 290 panneaux) | essai 3 | 99,31 % | 97,96 % | 0 | 1 |
| | essai 5 | 99,36 % | 97,22 % | 0 | 1 |
| | essai 7 (AUTRE 25 %) | 99,33 % | 96,63 % | 0 | 2 |
| | **essai 9 (AUTRE 10 %)** | **99,54 %** | 97,09 % | 0 | 1 |
| France, Panoramax `val` (2 824 panneaux, 11 093 AUTRE) | essai 3 | 96,67 % | 93,27 % | 82 | 1 |
| | essai 5 | 96,53 % | 91,89 % | 151 | 1 |
| | essai 7 | 94,83 % | 89,27 % | **22** | 1 |
| | **essai 9** | 96,07 % | 90,72 % | 49 | **0** |
| Belgique, BelgiumTSC Testing (666 panneaux, 801 AUTRE) | essai 3 | 96,85 % | 91,14 % | 3 | 0 |
| | essai 5 | 98,35 % | 96,85 % | 0 | 0 |
| | essai 7 | 98,80 % | 95,20 % | 1 | 0 |
| | **essai 9** | 98,50 % | **96,25 %** | **0** | 0 |

Tableau complet, essais 6 et 8 compris : `JetsonNano/essais/comparaison_reseaux_decoupes.txt`.

**Dans le programme complet** (détection + réseau + seuil) :

| Mesure | Ancien réseau (essai 3) | Nouveau réseau (essai 9) |
|---|---|---|
| 300 scènes de rue jamais vues : panneaux proches lus | 62,0 % (49 sur 79) | **63,3 % (50 sur 79)** |
| 300 scènes : fausses alertes | 5 fond de rue + 1 autre panneau | **0 + 0** |
| GTSRB : panneau lu / confondu | 81,6 % / 0,4 % | 80,8 % / **0,2 %** |
| GTSRB : fausses alertes sur 2 340 photos hors projet | 1,20 % | 1,20 % |
| France : panneau lu / confondu | 65,5 % / 0,5 % | 63,7 % / **0,2 %** |
| France : fausses alertes sur 9 796 photos hors projet | 1,21 % | **0,79 %** |

Résultats bruts : `JetsonNano/essais/scenes_test300_par_reseau.txt` et `lecture_par_reseau.txt`.

**Lecture honnête et décision.**

- Le gain le plus net porte sur les **fausses alertes**. Il n'en reste plus aucune sur les 300 scènes de rue jamais vues (6 avant), et le taux sur les photos françaises baisse d'un tiers (1,21 % → 0,79 %). Les mauvaises lectures sont divisées par deux (0,4–0,5 % → 0,2 %). Dans une voiture, lire « 30 » à la place de « 50 », ou freiner pour un feu arrière, est pire que ne rien lire : le vote 3 sur 5 rattrape un panneau manqué sur une image, pas une erreur répétée.
- En contrepartie, le nouveau réseau refuse un peu plus souvent un vrai panneau quand il hésite. Sur les photos françaises, 1,8 point de moins est lu (65,5 % → 63,7 %), et 0,8 point de moins sur GTSRB. Sur les scènes de rue, il en lit un de plus.
- Les photos belges, au dessin très proche du français, passent de 91,1 % à 96,3 % lus avec confiance. Les nouvelles données apportent bien quelque chose.
- 30 époques au lieu de 20 (essais 6 et 8) n'apportent rien de régulier : le réseau avait déjà fini d'apprendre (courbe ci-dessus).
- Une part d'AUTRE de 25 % (essai 7) réduit encore les faux panneaux (22), mais fait perdre trop de vrais panneaux (89,3 % lus avec confiance sur la France). 10 % est le meilleur compromis mesuré.
- Ce qui limite le système sur les scènes de rue n'est plus le réseau : sur 79 panneaux proches, la détection en trouve 51 (64,6 %), et le réseau en lit 50. Les lointains (moins de 24 pixels) restent hors de portée : 3,7 %.

**Décision** : l'essai 9 est mis en service (`models/panneaux_cnn.onnx`). L'essai 3 reste dans `models/essai3_petit_fr/` : pour revenir en arrière, il suffit de recopier ses deux fichiers `panneaux_cnn.*` dans `models/`. Le temps de lecture ne change pas, puisque c'est le même réseau avec d'autres poids. **À faire** : mesurer le nouveau réseau sur la Jetson et sur la piste avec la vraie caméra.

---

## 16. Toutes les commandes, dans l'ordre

Toutes se tapent dans PowerShell, depuis le dossier `JetsonNano`.

**Préparer le PC (une seule fois)** :

```powershell
cd C:\Users\user\Downloads\projet\ADAS\ADAS-Miniature-Embedded-System\JetsonNano
```

```powershell
py -3.13 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

La dernière installe PyTorch avec CUDA 12.8 (2,76 Go à télécharger) ; elle n'est utile que pour entraîner. Vérification :

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**Télécharger les photos belges** (248 Mo) :

```powershell
curl.exe -L -o dataset\belgiumts\BelgiumTSC_Training.zip https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Training.zip
```

```powershell
curl.exe -L -o dataset\belgiumts\BelgiumTSC_Testing.zip https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Testing.zip
```

```powershell
Expand-Archive dataset\belgiumts\BelgiumTSC_Training.zip dataset\belgiumts
```

```powershell
Expand-Archive dataset\belgiumts\BelgiumTSC_Testing.zip dataset\belgiumts
```

**Préparer les découpes** (chaque photo passe par notre détection) :

```powershell
.venv\Scripts\python.exe tools\preparer_panoramax.py
```

```powershell
.venv\Scripts\python.exe tools\preparer_belgiumts.py
```

```powershell
.venv\Scripts\python.exe tools\preparer_gtsdb_cnn.py
```

**Entraîner** (environ 15 min sur la RTX 3050) :

```powershell
.venv\Scripts\python.exe tools\train_cnn.py --modele petit --francais --belge --scenes --part-autre 0.10 --dossier models\essai9_petit_autre10
```

Le réseau est écrit dans le dossier donné, **pas** dans `models/` : le programme garde l'ancien tant qu'on ne l'a pas copié. Après les mesures, on le met en service :

```powershell
Copy-Item models\essai9_petit_autre10\panneaux_cnn.onnx, models\essai9_petit_autre10\panneaux_cnn.txt models\
```

**Comparer plusieurs réseaux sur les mêmes découpes** (passe par OpenCV, comme la Jetson) :

```powershell
.venv\Scripts\python.exe tools\comparer_reseaux.py models\essai3_petit_fr\panneaux_cnn.onnx models\essai9_petit_autre10\panneaux_cnn.onnx
```

**Tracer la courbe d'entraînement** :

```powershell
.venv\Scripts\python.exe tools\courbe_entrainement.py models\essai9_petit_autre10 ..\Guide\images\19_courbe_entrainement.png
```

**Mesurer** :

```powershell
.venv\Scripts\python.exe tools\test_detection_gtsrb.py
```

```powershell
.venv\Scripts\python.exe tools\test_detection_gtsrb.py --lecture
```

```powershell
.venv\Scripts\python.exe tools\test_detection_gtsrb.py --lecture --jeu fr
```

```powershell
.venv\Scripts\python.exe tools\test_scenes_gtsdb.py --debut 600
```

Ces deux scripts de mesure acceptent `--reseau models\<essai>\panneaux_cnn.onnx` pour mesurer un réseau qui n'est pas encore en service.

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```

**Refaire les figures de ce guide** :

```powershell
.venv\Scripts\python.exe tools\figures_traitement.py
```

**Lancer le programme** (méthode par défaut : traitement d'image + réseau, sans YOLO) :

```powershell
.venv\Scripts\python.exe main.py
```

| Option | Effet |
|---|---|
| *(aucune)* | Traitement d'image + réseau `models/panneaux_cnn.onnx` |
| `--modeles` | Lecture par corrélation avec les modèles dessinés (STOP, 30, 50, 70), sans réseau |
| `--rapide` | Sans transformée de Hough (Jetson trop lente) |
| `--image photo.jpg` | Une seule image, sans caméra |
| `--port COM3` ou `--port /dev/ttyTHS1` | Envoi réel vers le STM32 |
| `--csi` | Caméra CSI de la Jetson |
| `--cnn` | Ancienne option, sans effet : le réseau est déjà le choix par défaut |

---

## 17. Où sont les fichiers

| Dossier ou fichier | Contenu |
|---|---|
| `JetsonNano/main.py` | Programme principal |
| `JetsonNano/image_processing/detection.py` | Étapes 1 à 7 (toute la détection) |
| `JetsonNano/road_sign_recognition/cnn_classifier.py` | Étape 8 (lecture par le réseau) |
| `JetsonNano/road_sign_recognition/classifier.py` | Étape 9 (`recognize`, cohérence) et méthode par modèles |
| `JetsonNano/road_sign_recognition/classes.py` | Liste des classes, zone attendue, correspondances GTSRB, Panoramax et Belgique |
| `JetsonNano/road_sign_recognition/vote.py` | Étape 10 |
| `JetsonNano/uart_communication/link.py` | Étape 11 |
| `JetsonNano/tools/preparer_belgiumts.py` | Découpes des photos belges |
| `JetsonNano/tools/preparer_gtsdb_cnn.py` | Découpes des scènes de rue GTSDB 0 à 599 |
| `JetsonNano/tools/train_cnn.py` | Entraînement et export ONNX |
| `JetsonNano/tools/test_scenes_gtsdb.py` | Mesure sur scènes de rue (`--debut 600` : les 300 scènes de test) |
| `JetsonNano/tools/figures_traitement.py` | Figures de ce guide |
| `JetsonNano/tools/comparer_reseaux.py` | Compare plusieurs réseaux ONNX sur les mêmes découpes de test |
| `JetsonNano/tools/courbe_entrainement.py` | Courbe d'entraînement d'un essai (perte et précisions) |
| `JetsonNano/models/` | Réseau utilisé (`panneaux_cnn.onnx` + `.txt`, copie de `essai9_petit_autre10/`) et essais précédents, un dossier par essai |
| `JetsonNano/dataset/` | Jeux de photos (non livrés dans le ZIP : trop gros) |
| `JetsonNano/essais/` | Résultats bruts des mesures, en texte |
