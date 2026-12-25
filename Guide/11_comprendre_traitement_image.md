# 11 — Comprendre le traitement d'image, depuis zéro, avec les formules

Ce fichier explique, pour quelqu'un qui débute, chaque opération de traitement d'image faite par le programme : ce qu'elle fait en mots simples, sa formule, un exemple chiffré, la ligne de code qui la fait et le chapitre du cours de vision industrielle (M. Charfi, ENSIT) où elle est vue. Le réseau de neurones est expliqué de la même façon au fichier 12.

**Lire les formules** : ouvrir ce fichier dans VS Code avec l'aperçu Markdown (`Ctrl+Maj+V`), qui affiche les formules mathématiques. Sur GitHub, elles s'affichent aussi.

Tous les exemples chiffrés ont été recalculés avec OpenCV sur le PC : les valeurs données sont celles que le programme obtient réellement.

Références au cours : « P1 diapo 19 » = *Vision industrielle partie 1*, diapositive n° 19 (numéro en bas de la diapositive) ; « P2 » = partie 2.

---

## 0. Vue d'ensemble

Le programme répète ceci pour chaque image de la caméra (environ 30 à 60 fois par seconde) :

```
image caméra (640 × 480 pixels, couleur)
  │
  │  A. TROUVER OÙ IL PEUT Y AVOIR UN PANNEAU          image_processing/detection.py
  ├─ 1. flou gaussien                    (enlève le bruit)
  ├─ 2. passage RVB → TSV                (sépare la couleur de la luminosité)
  ├─ 3. égalisation locale (CLAHE)       (éclaircit les zones sombres)
  ├─ 4. seuillage couleur                (masque rouge, masque bleu : pixels 0 ou 255)
  ├─ 5. morphologie : ouverture, fermeture  (nettoie le masque)
  ├─ 6. contours et trous                (les objets du masque)
  ├─ 7. forme : rond ou triangle         (enveloppe convexe, cercle et triangle englobants)
  ├─ 8. centre de gravité, boîte         (moments)
  ├─ 9. transformée de Hough             (cercles, même coupés ; disques clairs)
  ├─ 10. doublons                        (recouvrement de deux boîtes)
  │
  │  B. LIRE CE QU'IL Y A DANS CHAQUE ZONE
  ├─ réseau de neurones (fichier 12)     ou    méthode par modèles (§ 12 à 14 ici)
  ├─ 11. contrôle de cohérence           (la lecture correspond-elle à la couleur et à la forme ?)
  │
  │  C. DÉCIDER ET ENVOYER
  ├─ 15. vote sur 5 images
  └─ 16. ligne UART vers le STM32 : SIGN,50,97
```

La partie A est de la **segmentation** au sens du cours (P2 diapos 102 à 104) : découper l'image en régions homogènes selon un critère, ici la couleur, puis garder les régions qui ont une forme de panneau.

---

## 1. Qu'est-ce qu'une image pour l'ordinateur ?

**En mots simples.** Une image est un tableau de nombres. Chaque case est un **pixel**. Une image en niveaux de gris a un nombre par pixel, de 0 (noir) à 255 (blanc). Une image couleur en a trois : rouge, vert, bleu (RVB).

**Formule.** On note $I(x, y)$ la valeur du pixel en colonne $x$ et en ligne $y$. L'origine $(0, 0)$ est **en haut à gauche** et $y$ augmente vers le bas.

$$
I : \{0, \dots, W-1\} \times \{0, \dots, H-1\} \to \{0, \dots, 255\}^3
$$

Pour la caméra : $W = 640$, $H = 480$, soit 307 200 pixels, chacun codé sur 3 octets (8 bits par couleur : $2^8 = 256$ niveaux). C'est l'échantillonnage (le nombre de pixels) et la quantification (le nombre de niveaux) du cours (P1 diapos 10 à 15).

**Attention à OpenCV** : il range les couleurs dans l'ordre **B, V, R** (bleu d'abord), pas R, V, B. D'où les `swapRB=True` et `COLOR_BGR2...` dans le code.

**Niveaux de gris.** Quand le programme a besoin d'une seule valeur par pixel, il utilise la luminance $Y$ du cours (P1 diapo 21) :

$$
Y = 0{,}299\,R + 0{,}587\,V + 0{,}114\,B
$$

Le vert compte le plus parce que l'œil y est le plus sensible. Exemple : le rouge d'un panneau $(R, V, B) = (200, 30, 40)$ donne $Y = 59{,}8 + 17{,}6 + 4{,}6 = 82$. Code : `cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)`.

---

## 2. Flou gaussien : enlever le bruit

**En mots simples.** Le capteur de la caméra ajoute un petit bruit : des pixels voisins qui devraient être identiques diffèrent de quelques niveaux. On remplace chaque pixel par une moyenne pondérée de ses voisins, les plus proches comptant plus. Le bruit disparaît, les bords restent nets.

**Formule (cours P1 diapos 95 et 100).** Le filtrage est une **convolution** de l'image par un masque $M$ :

$$
A(x, y) = \sum_{i} \sum_{j} M(i, j)\; I(x - i,\; y - j)
$$

Pour un flou gaussien, le masque suit la gaussienne :

$$
g_\sigma(x, y) = \frac{1}{2\pi\sigma^2}\, e^{-\frac{x^2 + y^2}{2\sigma^2}}
$$

**Ce que fait le programme.** `cv2.GaussianBlur(frame, (5, 5), 0)` : masque 5 × 5, $\sigma$ choisi par OpenCV, $\sigma = 0{,}3\left(\frac{5-1}{2} - 1\right) + 0{,}8 = 1{,}1$. Pour cette taille, OpenCV utilise exactement le masque binomial (valeurs mesurées) :

$$
M = \frac{1}{256}
\begin{pmatrix}
1 & 4 & 6 & 4 & 1\\
4 & 16 & 24 & 16 & 4\\
6 & 24 & 36 & 24 & 6\\
4 & 16 & 24 & 16 & 4\\
1 & 4 & 6 & 4 & 1
\end{pmatrix}
$$

C'est la version 5 × 5 du masque $\frac{1}{16}\begin{pmatrix}1&2&1\\2&4&2\\1&2&1\end{pmatrix}$ du cours. La somme des coefficients vaut 1 : une zone uniforme garde sa valeur.

**Exemple.** Un pixel isolé à 255 au milieu d'un fond à 0 devient $255 \times 36/256 = 36$ : le point de bruit est fortement atténué.

---

## 3. Passer de RVB à TSV (teinte, saturation, valeur)

**En mots simples.** En RVB, un même rouge à l'ombre et au soleil donne des nombres très différents : les trois valeurs baissent ensemble. On veut séparer **quelle couleur** (la teinte) de **combien elle est vive** (la saturation) et **combien elle est claire** (la valeur). Un panneau rouge garde alors à peu près la même teinte, qu'il soit éclairé ou non.

| Composante | Sens | Plage dans OpenCV |
|---|---|---|
| T (H, *hue*) : teinte | la couleur sur le cercle des couleurs : rouge 0°, vert 120°, bleu 240° | 0 à 179 (degrés divisés par 2, pour tenir dans un octet) |
| S : saturation | pureté : 0 = gris, 255 = couleur pure | 0 à 255 |
| V : valeur | luminosité : 0 = noir | 0 à 255 |

**Formules utilisées par OpenCV (images 8 bits).** Avec $M = \max(R, V, B)$, $m = \min(R, V, B)$ et $\Delta = M - m$ :

$$
V = M \qquad\qquad S = 255 \cdot \frac{\Delta}{M} \quad (S = 0 \text{ si } M = 0)
$$

$$
T_{\text{degrés}} =
\begin{cases}
60 \cdot \dfrac{V - B}{\Delta} & \text{si } M = R\\[2mm]
120 + 60 \cdot \dfrac{B - R}{\Delta} & \text{si } M = V\\[2mm]
240 + 60 \cdot \dfrac{R - V}{\Delta} & \text{si } M = B
\end{cases}
\qquad \text{(on ajoute 360 si le résultat est négatif)}, \qquad H = \frac{T_{\text{degrés}}}{2}
$$

Le cours présente l'espace TSL/HSI (P1 diapos 17 et 19), où la luminosité est la moyenne $I = \frac{R+V+B}{3}$ et la teinte se calcule avec un arc cosinus. L'idée est la même ; OpenCV utilise la variante TSV, où la luminosité est le maximum, plus rapide à calculer.

**Exemple calculé.** Rouge de panneau $(R, V, B) = (200, 30, 40)$ : $M = 200$, $m = 30$, $\Delta = 170$.

- $V = 200$ ; $S = 255 \times 170/200 = 216{,}75 \to 217$.
- $M = R$, donc $T = 60 \times (30 - 40)/170 = -3{,}53°$, soit $356{,}5°$ après ajout de 360, et $H = 178$.

Le rouge est au bord du cercle des couleurs : il est à la fois près de 0 et près de 179. D'où **deux plages de teinte** pour le rouge.

| Couleur réelle (R, V, B) | H | S | V | Rouge ? | Bleu ? |
|---|---|---|---|---|---|
| Rouge de panneau (200, 30, 40) | 178 | 217 | 200 | oui | non |
| Rouge de panneau la nuit (90, 25, 30) | 178 | 184 | 90 | oui | non |
| Bleu d'obligation (30, 80, 180) | 110 | 213 | 180 | non | oui |
| Blanc du fond (240, 240, 235) | 30 | 5 | 240 | non (S trop faible) | non |
| Orange (240, 140, 30) | 16 | 223 | 240 | non (H > 12) | non |
| Peau claire (230, 190, 170) | 10 | 67 | 230 | **oui** | non |
| Peau mate (200, 150, 120) | 11 | 102 | 200 | **oui** | non |
| Ciel (135, 180, 230) | 106 | 105 | 230 | non | **oui** |

La peau et le ciel passent les seuils de couleur : la couleur seule ne suffit pas. C'est pourquoi la suite vérifie la **forme**, puis le **contenu** (réseau), puis la **répétition** sur plusieurs images (vote).

Code : `cv2.cvtColor(..., cv2.COLOR_BGR2HSV)` dans `hsv_egalise` ([detection.py](../JetsonNano/image_processing/detection.py)).

---

## 4. CLAHE : éclaircir les zones sombres sans brûler les zones claires

**En mots simples.** Un panneau à l'ombre a une valeur V faible : il risque de passer sous le seuil. On étire les niveaux de luminosité pour utiliser toute la plage 0–255, mais **zone par zone** : une partie sombre de l'image est éclaircie sans que le ciel devienne tout blanc.

**L'histogramme (cours P1 diapo 89).** $H(n)$ = nombre de pixels de niveau $n$. $\frac{H(n)}{N}$ est la probabilité qu'un pixel ait le niveau $n$ ($N$ = nombre de pixels).

**L'histogramme cumulé (P1 diapo 90).** $H_c(n) = \sum_{k=0}^{n} H(k)$ : nombre de pixels de niveau inférieur ou égal à $n$.

**L'égalisation d'histogramme (P1 diapo 92).** Pour une image de $N$ pixels :

$$
I'(x, y) = \frac{255}{N}\; H_c\big(I(x, y)\big)
$$

(le cours écrit $N^2$ pour une image carrée de $N \times N$ pixels). Un niveau sous lequel se trouve la moitié des pixels devient 128 : l'histogramme est « aplati » et le contraste est maximal.

**CLAHE** (*Contrast Limited Adaptive Histogram Equalization*) apporte deux changements :

1. **Adaptatif** : l'image est découpée en $8 \times 8 = 64$ tuiles et chaque tuile est égalisée avec son propre histogramme. Pour éviter des marches entre tuiles, la valeur d'un pixel est interpolée entre les 4 tuiles voisines (interpolation bilinéaire).
2. **Contraste limité** : avant le calcul, chaque case de l'histogramme d'une tuile est plafonnée à

$$
\text{plafond} = \text{clipLimit} \times \frac{\text{pixels de la tuile}}{256}
$$

et le surplus est réparti sur toutes les cases. Sans plafond, une tuile presque uniforme (un mur) verrait son bruit amplifié jusqu'à 0–255.

**Valeurs du programme.** `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`. Image 640 × 480 : tuiles de 80 × 60 = 4 800 pixels, plafond $= 2 \times 4800/256 = 37{,}5$ pixels par niveau.

CLAHE est appliqué **seulement à V** : la teinte et la saturation ne changent pas, la couleur reste la même, seule sa luminosité est rehaussée. Code : `hsv_egalise`.

---

## 5. Seuillage couleur : le masque

**En mots simples.** Pour chaque pixel, on répond oui ou non à la question « est-il rouge ? ». Le résultat est une image en noir et blanc, le **masque** : 255 (blanc) si oui, 0 sinon.

**Formule.** C'est la binarisation du cours (P1 diapo 93), avec un intervalle sur chacune des trois composantes au lieu d'un seul seuil :

$$
\text{masque}_{\text{rouge}}(x, y) =
\begin{cases}
255 & \text{si } \big(H \le 12 \;\text{ou}\; H \ge 160\big) \;\text{et}\; S \ge 60 \;\text{et}\; V \ge 25\\
0 & \text{sinon}
\end{cases}
$$

$$
\text{masque}_{\text{bleu}}(x, y) =
\begin{cases}
255 & \text{si } 100 \le H \le 125 \;\text{et}\; S \ge 70 \;\text{et}\; V \ge 20\\
0 & \text{sinon}
\end{cases}
$$

| Seuil | Rôle | Comment il a été choisi |
|---|---|---|
| $H \le 12$ ou $H \ge 160$ | le rouge, des deux côtés du cercle | mesuré sur les vraies photos GTSRB (fichier 09) |
| $S \ge 60$ | écarte le blanc, le gris, le noir | plus bas : beaucoup plus de peau (fichier 09) |
| $V \ge 25$ | écarte le noir, où la teinte n'a plus de sens | garde les panneaux de nuit |

Code : `cv2.inRange(hsv, bas, haut)` dans `masque`, avec les plages `PLAGES`.

---

## 6. Morphologie : nettoyer le masque

**En mots simples.** Le masque brut contient des points isolés (bruit, reflets) et des petits trous dans les zones rouges. La morphologie mathématique les enlève en « promenant » une petite forme, l'**élément structurant** $B$, sur le masque (cours P2 diapos 132 à 140).

**Formules.** $A$ est l'ensemble des pixels blancs du masque, $B_x$ l'élément structurant placé au pixel $x$.

| Opération | Formule | Effet |
|---|---|---|
| Érosion | $A \ominus B = \{\, x \mid B_x \subseteq A \,\}$ | un pixel reste blanc seulement si **tout** $B$ autour de lui est blanc : les objets maigrissent, les points isolés disparaissent |
| Dilatation | $A \oplus B = \{\, x \mid B_x \cap A \neq \varnothing \,\}$ | un pixel devient blanc si **au moins un** pixel de $B$ autour de lui est blanc : les objets grossissent, les petits trous se bouchent |
| Ouverture | $A \circ B = (A \ominus B) \oplus B$ | enlève ce qui est plus petit que $B$, sans faire maigrir le reste |
| Fermeture | $A \bullet B = (A \oplus B) \ominus B$ | bouche les trous et les fentes plus petits que $B$, sans faire grossir le reste |

**Valeurs du programme.** $B$ = ellipse de 5 × 5 pixels (`cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))`). D'abord une ouverture (enlève les points rouges de moins de 5 pixels), puis une fermeture (recolle un anneau rouge coupé par un reflet de moins de 5 pixels). Code : fonction `masque`.

---

## 7. Contours et trous : les objets du masque

**En mots simples.** On cherche le bord de chaque tache blanche du masque. Un panneau de limitation donne un **anneau** : une tache rouge avec un **trou** blanc au milieu. On récupère les deux : le contour extérieur (le panneau entier) et le contour du trou (le fond blanc).

**Comment.** `cv2.findContours` suit le bord de chaque tache pixel par pixel (algorithme de suivi de bord de Suzuki). Un contour est une suite de points voisins ; c'est le principe du codage de Freeman du cours (P1 diapo 101), où chaque pas vers un voisin est codé par une direction de 0 à 7. Avec `CHAIN_APPROX_SIMPLE`, OpenCV ne garde que les extrémités des segments droits (un rectangle = 4 points).

**Hiérarchie.** Avec `cv2.RETR_CCOMP`, chaque contour sait s'il est **extérieur** (bord d'une tache) ou **intérieur** (bord d'un trou). Pour chaque contour, `hierarchie[0][i][3]` donne son « parent » : $-1$ pour un contour extérieur, le numéro de la tache qui l'entoure pour un trou.

**Premiers tris** (fonction `zones_couleur`) :

| Test | Formule | Pourquoi |
|---|---|---|
| Proportions | $0{,}7 < \frac{w}{h} < 1{,}4$ | un panneau est à peu près aussi large que haut ($w$, $h$ : largeur et hauteur de la boîte du contour) |
| Taille | $\min(w, h) \ge 24$ px (contour extérieur), $\ge 14$ px (trou) | en dessous, trop peu de pixels pour lire le contenu |

**Distance maximale de lecture**, avec le modèle sténopé du cours (P1 diapos 30 et 77 à 82). Un objet de taille $Y$ à la distance $D$ donne une image de taille $y = f\,\frac{Y}{D}$, avec $f$ la focale exprimée en pixels :

$$
f_{\text{px}} = \frac{W/2}{\tan(\alpha/2)} \qquad D_{\max} = f_{\text{px}}\,\frac{Y}{y_{\min}}
$$

Exemple, à refaire avec la caméra du prototype : champ horizontal $\alpha = 62°$, $W = 640$ donne $f_{\text{px}} = 320/\tan 31° \approx 533$ px. Pour un panneau de 10 cm et $y_{\min} = 24$ px : $D_{\max} = 533 \times 0{,}10/24 \approx 2{,}2$ m.

---

## 8. La forme : rond ou triangle ?

### 8.1 Enveloppe convexe

**En mots simples.** Le bord d'un vrai panneau sur une photo est dentelé : flou, pixels manquants, reflets. On l'entoure d'un « élastique » tendu : l'**enveloppe convexe**, le plus petit polygone convexe qui contient tous les points. Les creux disparaissent, la forme générale reste.

Code : `cv2.convexHull(contour)`.

### 8.2 Aire d'un polygone

L'aire de l'enveloppe, de sommets $(x_1, y_1), \dots, (x_n, y_n)$, se calcule par la formule de Gauss (dite « du lacet ») :

$$
\mathcal{A} = \frac{1}{2}\,\left\lvert\, \sum_{i=1}^{n} \big(x_i\, y_{i+1} - x_{i+1}\, y_i\big) \right\rvert \qquad (x_{n+1}, y_{n+1}) = (x_1, y_1)
$$

Exemple vérifié : triangle de sommets (100, 20), (180, 160), (20, 160) : $\mathcal{A} = 11\,200$ pixels², comme `cv2.contourArea`.

### 8.3 Rapport de remplissage

**En mots simples.** On compare l'aire de la forme à celle du plus petit cercle qui l'entoure. Un disque remplit tout son cercle ; un triangle n'en remplit que 41 %.

$$
\rho_{\text{cercle}} = \frac{\mathcal{A}_{\text{enveloppe}}}{\pi\, r^2}
$$

$r$ : rayon du plus petit cercle englobant (`cv2.minEnclosingCircle`).

Valeurs exactes pour des formes inscrites dans un cercle de rayon $R$ :

| Forme | Aire | $\rho_{\text{cercle}}$ |
|---|---|---|
| Disque | $\pi R^2$ | 1 (0,995 mesuré sur un disque dessiné) |
| Octogone régulier (STOP) | $2\sqrt{2}\,R^2$ | $\frac{2\sqrt{2}}{\pi} = 0{,}900$ |
| Carré | $2R^2$ | $\frac{2}{\pi} = 0{,}637$ |
| Triangle équilatéral | $\frac{3\sqrt{3}}{4}R^2$ | $\frac{3\sqrt{3}}{4\pi} = 0{,}413$ |

**Règle du programme** : rond si $\rho_{\text{cercle}} \ge 0{,}70$. Le seuil est entre l'octogone (0,90) et le carré (0,64).

Sinon, même calcul avec le plus petit **triangle** englobant (`cv2.minEnclosingTriangle`) :

$$
\rho_{\text{triangle}} = \frac{\mathcal{A}_{\text{enveloppe}}}{\mathcal{A}_{\text{triangle englobant}}}
$$

Un triangle donne 1 (0,9997 mesuré), un disque $\frac{\pi}{3\sqrt{3}} = 0{,}605$. **Règle** : triangle si $\rho_{\text{triangle}} \ge 0{,}80$.

### 8.4 Pointe en haut ou en bas ?

On trie les ordonnées des 3 sommets du triangle englobant : $y_0 \le y_1 \le y_2$ ($y$ augmente vers le bas). Le sommet **isolé** est celui qui est loin des deux autres :

$$
\text{pointe en bas (cédez le passage)} \iff y_2 - y_1 > y_1 - y_0
$$

Exemple mesuré : triangle de danger, sommets à $y$ = 19, 160, 160 : $y_2 - y_1 = 0$ et $y_1 - y_0 = 141$, donc pointe en haut.

Code : fonction `forme`.

---

## 9. Centre de gravité et boîte du panneau

**En mots simples.** Quand on a trouvé le **trou** blanc d'un panneau, le panneau entier est la même forme en plus grand, autour du même centre. On agrandit donc la boîte du trou autour de son centre de gravité.

**Moments (cours P2 diapo 103 : attributs d'une région — aire, centre de gravité).** Pour une région $R$ :

$$
m_{pq} = \sum_{(x, y) \in R} x^p\, y^q \qquad \text{aire} = m_{00} \qquad c_x = \frac{m_{10}}{m_{00}} \qquad c_y = \frac{m_{01}}{m_{00}}
$$

Exemple mesuré : le triangle du § 8.2 a $m_{00} = 11\,200$ et son centre de gravité en $(100 ;\, 113{,}3)$, au tiers de la hauteur en partant de la base, comme prévu pour un triangle.

**Agrandissement d'un facteur $k$ autour du centre** (fonction `_agrandie`) : chaque bord de la boîte $[x_0, x_1] \times [y_0, y_1]$ s'éloigne du centre :

$$
x_0' = c_x + k\,(x_0 - c_x) \qquad x_1' = c_x + k\,(x_1 - c_x) \qquad (\text{idem en } y)
$$

| Cas | $k$ | Raison |
|---|---|---|
| Trou rond (fond d'une limitation) | 1,45 | rapport mesuré entre le diamètre du panneau et celui de son fond blanc |
| Trou triangulaire (cédez, danger) | 1,6 | idem pour les triangles |
| Contour extérieur | $1 + 2 \times 0{,}08 = 1{,}16$ | 8 % de marge de chaque côté |

---

## 10. Transformée de Hough : trouver des cercles même coupés

Cette méthode n'est pas dans le cours ; elle utilise le gradient et le détecteur de Canny, qui y sont (P2 diapos 118 à 122).

**En mots simples.** Quand le contour d'un cercle est coupé (la barre blanche du sens interdit le coupe en deux demi-disques) ou collé à autre chose, l'analyse des contours échoue. La transformée de Hough fait **voter** chaque point de bord : « si je suis sur un cercle, son centre est dans cette direction ». Là où beaucoup de votes s'accumulent, il y a un centre de cercle. Un cercle à moitié visible reçoit encore assez de votes.

**Formule du cercle.** Centre $(a, b)$, rayon $r$ :

$$
(x - a)^2 + (y - b)^2 = r^2
$$

**Étapes de `cv2.HoughCircles` (méthode `HOUGH_GRADIENT`)** :

1. **Bords** par le détecteur de Canny : gradient de Sobel (cours P2 diapo 119), suppression des non-maxima, seuillage par hystérésis avec seuil haut `param1 = 100` et seuil bas 50 (P2 diapos 121–122).
2. **Gradient** en chaque point de bord, par les masques de Sobel :

$$
h_x = \begin{pmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{pmatrix} \qquad h_y = \begin{pmatrix}-1&-2&-1\\0&0&0\\1&2&1\end{pmatrix} \qquad \lVert \nabla I \rVert = \sqrt{I_x^2 + I_y^2} \qquad \theta = \arctan\frac{I_y}{I_x}
$$

3. **Vote** : sur un cercle, le gradient pointe vers le centre (ou à l'opposé). Chaque point de bord $(x, y)$ ajoute une voix à toutes les cases de l'**accumulateur** situées sur la droite

$$
(a, b) = (x, y) \pm t\,(\cos\theta, \sin\theta) \qquad r_{\min} \le t \le r_{\max}
$$

   L'accumulateur est un tableau de compteurs de la taille de l'image divisée par `dp = 1,2`.
4. **Centres** : les cases avec au moins `param2` voix (22 sur les masques couleur, 30 sur l'image en gris), séparées d'au moins `minDist = 20` pixels.
5. **Rayon** : pour chaque centre, le rayon qui a le plus de points de bord à cette distance.

**Pour aller plus vite**, Hough tourne sur une copie réduite de l'image à 320 pixels de large, puis les résultats sont ramenés à la taille d'origine :

$$
k = \min\left(1, \frac{320}{W}\right) \qquad (x, y, r)_{\text{origine}} = \frac{(x, y, r)_{\text{réduite}}}{k}
$$

Pour 640 × 480 : $k = 0{,}5$, l'image traitée a 4 fois moins de pixels. Code : `cercles_hough`.

### 10.1 Hough sur les masques de couleur

Un cercle trouvé sur le masque rouge (ou bleu) est gardé si au moins 25 % du disque est de cette couleur :

$$
\frac{\text{pixels du disque présents dans le masque}}{\text{pixels du disque}} \ge 0{,}25
$$

Un anneau rouge de limitation remplit environ 35 % de son disque, un STOP plein près de 100 %. Code : `zones_hough_couleur`.

### 10.2 Hough sur l'image en gris : la fin de limitation

La fin de limitation n'a pas de couleur. On cherche des cercles sur l'image en gris rehaussée (CLAHE), puis on mesure trois statistiques. Pour $n$ pixels de valeurs $v_1, \dots, v_n$ :

$$
\mu = \frac{1}{n}\sum_{i=1}^{n} v_i \qquad\qquad \sigma = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (v_i - \mu)^2}
$$

($\mu$ : moyenne ; $\sigma$ : écart-type, qui mesure combien les valeurs s'écartent de la moyenne : 0 pour une zone parfaitement uniforme.)

Le disque intérieur est pris de rayon $0{,}8\,r$, l'anneau extérieur entre $1{,}1\,r$ et $1{,}4\,r$. Le cercle est gardé si :

| Condition | Formule | Sens |
|---|---|---|
| Peu coloré | $\mu_S(\text{intérieur}) \le 90$ | blanc, gris ou noir (90 et non 60 : de nuit ces panneaux paraissent bleutés) |
| Plus clair que son entourage | $\mu_V(\text{intérieur}) \ge \mu_V(\text{anneau}) + 10$ | contraste relatif, valable de jour comme de nuit |
| Pas uni | $\sigma_V(\text{intérieur}) \ge 12$ | il y a des bandes ou des chiffres ; une assiette ou une lampe unie est écartée |

Code : `zones_claires`.

---

## 11. Doublons et cohérence

### 11.1 Recouvrement de deux boîtes (IoU)

**En mots simples.** Un même panneau peut être trouvé deux fois (par son contour et par Hough). On mesure combien deux boîtes se recouvrent : 1 = identiques, 0 = séparées.

$$
\text{IoU}(A, B) = \frac{\text{aire}(A \cap B)}{\text{aire}(A) + \text{aire}(B) - \text{aire}(A \cap B)}
$$

Avec $A = (x_A, y_A, w_A, h_A)$ et $B$ de même, la largeur de l'intersection est $\max\big(0,\; \min(x_A + w_A, x_B + w_B) - \max(x_A, x_B)\big)$, idem pour la hauteur.

Exemple calculé : boîtes 60 × 60 en (100, 100) et (120, 110) : intersection $40 \times 50 = 2000$, IoU $= 2000/(3600 + 3600 - 2000) = 0{,}38$.

**Règles** : une zone colorée est un doublon si IoU ≥ 0,5 avec une zone déjà gardée ; une zone claire, si IoU ≥ 0,3 avec une zone rouge. On garde au plus 3 zones colorées et 1 zone claire. Code : `recouvrement`, `zones`.

### 11.2 Contrôle de cohérence (fusion des deux informations)

Chaque classe a une zone attendue (`ZONE_ATTENDUE` dans [classes.py](../JetsonNano/road_sign_recognition/classes.py)). Une lecture est acceptée si :

$$
\text{accepté} \iff \text{couleur}_{\text{zone}} = \text{couleur}_{\text{attendue}} \;\text{et}\; \text{forme}_{\text{zone}} \in \{\text{forme}_{\text{attendue}},\ \text{hough}\}
$$

Exemple : le réseau lit « STOP » dans une zone bleue ronde : couleur bleue ≠ rouge, la lecture est refusée et la zone suivante est essayée. Code : `coherent`, `recognize` ([classifier.py](../JetsonNano/road_sign_recognition/classifier.py)).

---

## 12. Méthode par modèles (1) : isoler le contenu du panneau

La méthode par modèles (sans réseau) est celle du ZIP d'origine, améliorée. Elle reconnaît STOP, 30, 50 et 70. Le réseau (fichier 12) remplace les § 12 à 14.

**Étapes** (fonction `signature`) :

1. La zone est redimensionnée à 96 × 96 pixels.
2. **Intérieur** : l'enveloppe convexe du rouge est remplie puis **érodée** par une ellipse 13 × 13 (environ 6 pixels vers l'intérieur) : l'anneau rouge et le liseré blanc du STOP sont exclus (§ 6).
3. **Fond** : si plus de la moitié de l'intérieur est rouge, le panneau est un STOP (lettres claires sur fond rouge) ; sinon, une limitation (chiffres sombres sur fond blanc).
4. **Seuil d'Otsu** calculé uniquement sur les pixels de l'intérieur (§ 13).
5. **Nettoyage** : ouverture 2 × 2 (§ 6), puis étiquetage des composantes connexes (chaque tache séparée reçoit un numéro, cours P2 diapo 103 : « région = ensemble de points connexes ») ; on supprime les taches de moins de 20 % de la plus grande et, sur fond rouge, celles qui touchent le bord.
6. **Recadrage** : boîte des pixels restants, cadre de 15 %, redimensionnement à 40 × 24 pixels. La signature ne dépend plus ni de la distance ni de la position.
7. **Léger flou gaussien** ($\sigma = 1{,}5$) : tolère une police ou une épaisseur de trait différente.

---

## 13. Seuil d'Otsu : séparer le contenu du fond automatiquement

**En mots simples.** Pour séparer les chiffres noirs du fond blanc, il faut un seuil. Un seuil fixe (par exemple 128) échoue à l'ombre, où le « blanc » vaut 90. Otsu essaie tous les seuils possibles et garde celui qui sépare le mieux les pixels en deux groupes bien distincts.

**Formules (cours P2 diapo 107).** Pour un seuil $t$, les pixels se répartissent en deux classes : classe 0 (niveau ≤ $t$) et classe 1 (niveau > $t$). Avec $p(i)$ la proportion de pixels de niveau $i$ :

$$
\omega_0(t) = \sum_{i \le t} p(i) \qquad \omega_1(t) = 1 - \omega_0(t) \qquad \mu_0(t) = \frac{1}{\omega_0}\sum_{i \le t} i\,p(i) \qquad \mu_1(t) = \frac{1}{\omega_1}\sum_{i > t} i\,p(i)
$$

Otsu choisit le seuil qui **minimise la variance intra-classe** $\sigma_w^2 = \omega_0 \sigma_0^2 + \omega_1 \sigma_1^2$, ce qui revient à **maximiser la variance inter-classe** :

$$
t^{\star} = \arg\max_t\; \sigma_b^2(t) \qquad \sigma_b^2(t) = \omega_0(t)\,\omega_1(t)\,\big(\mu_0(t) - \mu_1(t)\big)^2
$$

**Exemple calculé** sur 20 pixels : six à 30, quatre à 40 (chiffre), cinq à 200, cinq à 220 (fond).

| Seuil $t$ | Classe 0 | $\omega_0$ | $\mu_0$ | $\mu_1$ | $\sigma_b^2$ |
|---|---|---|---|---|---|
| 30 | les six à 30 | 0,30 | 30 | 161,4 | 3 627 |
| **40 à 199** | les dix sombres | **0,50** | **34** | **210** | **7 744** (maximum) |
| 200 | sombres + 200 | 0,75 | 89,3 | 220 | 3 201 |

Tout seuil entre 40 et 199 sépare les deux groupes de la même façon ; OpenCV renvoie le premier, 40 (vérifié avec `cv2.threshold(..., cv2.THRESH_OTSU)`).

---

## 14. Méthode par modèles (2) : comparer par corrélation (ZNCC)

**En mots simples.** On superpose la signature du panneau vu et celle de chaque modèle (30, 50, 70, STOP) et on mesure leur ressemblance par un nombre entre −1 et 1. C'est la « localisation par corrélation avec un modèle » du cours (P2 diapo 157).

**Formule : corrélation croisée normalisée centrée (ZNCC, cours P1 diapo 88).** C'est exactement ce que calcule `cv2.matchTemplate(..., cv2.TM_CCOEFF_NORMED)` :

$$
C(x, y) = \frac{\displaystyle\sum_{i, j} \big(T(i, j) - \bar{T}\big)\big(I(x+i, y+j) - \bar{I}_{x,y}\big)}{\sqrt{\displaystyle\sum_{i, j} \big(T(i, j) - \bar{T}\big)^2 \;\sum_{i, j} \big(I(x+i, y+j) - \bar{I}_{x,y}\big)^2}}
$$

$T$ : le modèle ; $I$ : la signature du panneau vu ; $\bar{T}$ et $\bar{I}_{x,y}$ : leurs moyennes sur la fenêtre. Soustraire la moyenne et diviser par l'écart rend le score insensible à l'éclairage : $C$ ne change pas si on remplace $I$ par $aI + b$ ($a > 0$).

| Exemple calculé (motifs 3 × 3) | $C$ |
|---|---|
| Même motif, deux fois plus contrasté et plus clair ($2T + 10$) | 1,00 |
| Motif inversé (noir et blanc échangés) | −1,00 |
| Croix comparée à un trait vertical | 0,63 |

Le cours présente aussi SSD, SAD et NCC (P1 diapos 86 et 87). ZNCC est le seul des quatre insensible à la fois à un changement de luminosité et de contraste.

**Tolérances ajoutées** :

| Tolérance | Comment | Valeur |
|---|---|---|
| Position | le modèle est rogné de 2 pixels de chaque côté et glissé sur la signature ; on garde le maximum de $C$ | ± 2 pixels |
| Rotation | chaque modèle est enregistré tourné de −8°, −4°, 0°, 4°, 8° | ± 8° |

Rotation d'un angle $\theta$ autour du centre $(c_x, c_y)$ (`cv2.getRotationMatrix2D`) : un point $(x, y)$ va en

$$
\begin{pmatrix} x' \\ y' \end{pmatrix} =
\begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix}
\begin{pmatrix} x - c_x \\ y - c_y \end{pmatrix} +
\begin{pmatrix} c_x \\ c_y \end{pmatrix}
$$

**Décision** (fonction `predict`) : avec $C_1$ le meilleur score et $C_2$ le score de la deuxième classe,

$$
\text{label accepté} \iff C_1 \ge 0{,}55 \;\text{et}\; C_1 - C_2 \ge 0{,}05
$$

et le gagnant ne doit pas être un modèle de rejet (nom commençant par `_`, comme `_INTERDIT`). La deuxième condition refuse les cas douteux, par exemple un 30 et un 50 presque à égalité.

---

## 15. Le vote : confirmer sur plusieurs images

**En mots simples.** Une image peut se tromper (reflet, flou). On ne valide un panneau que s'il sort **au moins 3 fois sur les 5 dernières images**. Une image ratée au milieu ne remet pas tout à zéro.

**Formule.** Avec $\ell_1, \dots, \ell_5$ les lectures des 5 dernières images (UNKNOWN exclus) et $n(c)$ le nombre de fois où la classe $c$ apparaît :

$$
c^{\star} = \arg\max_c\, n(c) \qquad \text{validé} \iff n(c^{\star}) \ge 3 \qquad \text{score} = \frac{1}{n(c^{\star})}\sum_{\ell_k = c^{\star}} s_k
$$

**Ordre de grandeur.** Si une image donnait une lecture fausse avec une probabilité $p$, indépendamment des autres, il faudrait 3 erreurs identiques sur 5 :

$$
P \approx \binom{5}{3} p^3 = 10\,p^3 \qquad p = 0{,}002 \Rightarrow P \approx 8 \times 10^{-8}
$$

En réalité les images successives se ressemblent, donc les erreurs ne sont pas indépendantes : le vote protège surtout contre une erreur **isolée**. Code : [vote.py](../JetsonNano/road_sign_recognition/vote.py).

---

## 16. L'envoi vers le STM32

Toutes les 200 ms, une ligne de texte part sur la liaison série (UART, 115 200 bauds) :

```
SIGN,50,97      limitation 50 km/h validée, confiance 97 %
SIGN,STOP,95    STOP validé
SIGN,NONE,0     rien de validé (sert aussi de signe de vie)
```

$$
\text{confiance} = \operatorname{arrondi}\big(100 \times \min(\max(s, 0), 1)\big)
$$

Durée d'envoi d'une ligne de 12 caractères : chaque caractère prend 10 bits (1 bit de départ, 8 bits de données, 1 bit d'arrêt), soit $12 \times 10 / 115\,200 \approx 1$ ms, très inférieur aux 200 ms entre deux lignes. Code : [link.py](../JetsonNano/uart_communication/link.py).

---

## 17. Correspondance avec le cours

| Notion du cours | Diapo | Où dans le programme | § |
|---|---|---|---|
| Image numérique, pixel, quantification | P1 10–15 | toute l'image caméra | 1 |
| Espaces de couleur RVB, TSL, YUV | P1 16–21 | TSV pour la couleur, $Y$ pour le gris | 1, 3 |
| Modèle sténopé, focale | P1 30, 77–82 | distance maximale de lecture | 7 |
| SSD, SAD, NCC, ZNCC | P1 86–88 | méthode par modèles (`matchTemplate`) | 14 |
| Histogramme, histogramme cumulé, égalisation | P1 89–92 | CLAHE | 4 |
| Binarisation, seuillage | P1 93 | masques couleur, contenu du panneau | 5, 12 |
| Convolution, filtre moyenneur, filtre gaussien | P1 95–96, 100 | flou gaussien ; flou de l'augmentation (fichier 12) | 2 |
| Codage de Freeman | P1 101 | suivi des contours | 7 |
| Segmentation en régions, attributs (aire, centre de gravité) | P2 102–105 | zones candidates, moments | 7, 9 |
| Méthode d'Otsu | P2 107 | contenu du panneau | 13 |
| Gradient, Sobel, Canny | P2 118–122 | intérieur de la transformée de Hough | 10 |
| Érosion, dilatation, ouverture, fermeture | P2 132–140 | nettoyage du masque, intérieur du panneau | 6, 12 |
| Localisation par corrélation avec un modèle | P2 157 | méthode par modèles | 14 |
| Intelligence artificielle, CNN | P2 144–152 | fichier 12 | — |
| Transformée de Hough | hors cours | cercles coupés, fin de limitation | 10 |
| Enveloppe convexe, cercle et triangle englobants | hors cours | reconnaissance de la forme | 8 |

## 18. Petit lexique

| Mot | Sens |
|---|---|
| Pixel | une case de l'image |
| Canal | une des couleurs (R, V ou B ; ou H, S, V) |
| Masque | image noir et blanc qui dit, pour chaque pixel, oui ou non |
| Contour | suite des points du bord d'une tache |
| Enveloppe convexe | polygone « élastique » tendu autour d'une forme |
| Zone candidate | rectangle de l'image où il y a peut-être un panneau |
| Seuil | valeur limite qui sépare oui et non |
| Accumulateur | tableau de compteurs de votes (Hough) |
| Convolution | moyenne pondérée des voisins, avec un masque de coefficients |
| Corrélation | mesure de ressemblance entre deux images |
| Faux positif, fausse alerte | le programme voit un panneau qui n'existe pas |
| Faux négatif, refus | le programme ne voit pas un panneau présent |
