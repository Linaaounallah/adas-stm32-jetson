# 12 — Comprendre l'IA du projet, depuis zéro, avec les formules

Ce fichier explique, pour quelqu'un qui débute, le réseau de neurones qui lit les panneaux : ce qu'est l'IA, comment un neurone calcule, comment le réseau apprend, et chaque formule utilisée, avec les vrais nombres de notre entraînement. Le traitement d'image qui trouve les zones est au fichier 11 ; l'entraînement pas à pas (commandes, fichiers) au fichier 08 ; les 29 classes et les mesures au fichier 10.

Lire les formules : aperçu Markdown de VS Code (`Ctrl+Maj+V`). Références au cours de M. Charfi : « P2 diapo 145 » = *Vision industrielle partie 2*, diapositive 145.

---

## 1. IA, apprentissage automatique, apprentissage profond

| Terme | Sens (cours P2 diapos 144 à 152) | Dans le projet |
|---|---|---|
| Intelligence artificielle (IA) | des programmes qui réalisent des tâches qu'on croyait réservées à l'humain | reconnaître un panneau |
| Apprentissage automatique (*machine learning*) | le programme apprend à partir d'exemples au lieu d'être programmé règle par règle | on ne code pas « un 50 a un 5 et un 0 » : on montre 1 650 images de 50 |
| Apprentissage supervisé | chaque exemple est fourni avec la bonne réponse (son **étiquette**) | chaque photo GTSRB est fournie avec son numéro de panneau |
| Apprentissage profond (*deep learning*) | réseaux de neurones à plusieurs couches | 8 couches de calcul |
| CNN (réseau convolutif) | réseau spécialisé pour les images (cours P2 diapo 152 : « aide à la conduite autonome ») | `PetitCNN`, dans [train_cnn.py](../JetsonNano/tools/train_cnn.py) |

**Différence avec la méthode par modèles (fichier 11, § 12 à 14).** Les modèles comparent l'image à quatre dessins fixés à la main. Le réseau, lui, a vu des dizaines de milliers de vraies photos : de nuit, floues, sales, de biais. Il a appris lui-même ce qui distingue un 50 d'un 30. C'est pour cela qu'il lit 71 % des vraies photos dès une image, contre 21 % pour les modèles (fichier 09).

Le programme ne fait que deux choses avec le réseau :

1. **Sur le PC, une fois** : l'**entraînement**. Le réseau apprend sur 30 590 images, avec la carte graphique NVIDIA (environ 4 minutes).
2. **Sur la Jetson, à chaque image** : l'**inférence**. Le réseau entraîné reçoit une zone de 48 × 48 pixels et donne une probabilité pour chacune des 29 classes (moins de 1 ms par zone sur le PC).

---

## 2. Le neurone : une somme pondérée puis une décision

**En mots simples.** Un neurone reçoit plusieurs nombres, multiplie chacun par un **poids** (son importance), additionne, ajoute un **biais**, puis passe le résultat dans une **fonction d'activation**.

**Formule du perceptron (cours P2 diapo 145).**

$$
y = f\left(\sum_{i=1}^{n} w_i\, x_i + b\right)
$$

| Symbole | Nom | Rôle |
|---|---|---|
| $x_i$ | entrées | par exemple les valeurs des pixels |
| $w_i$ | poids | appris : ce que le neurone « regarde » |
| $b$ | biais | appris : décale le seuil de déclenchement (le cours : « décalage de la fonction d'activation vers la droite ou vers la gauche ») |
| $f$ | fonction d'activation | rend le calcul non linéaire |

**Exemple.** Entrées $x = (0{,}5;\ -1;\ 2)$, poids $w = (0{,}4;\ 0{,}3;\ 0{,}1)$, biais $b = -0{,}05$ :

$$
\sum w_i x_i + b = 0{,}2 - 0{,}3 + 0{,}2 - 0{,}05 = 0{,}05
$$

**La fonction d'activation du projet : ReLU** (cours P2 diapos 146–147, fonctions non linéaires) :

$$
\text{ReLU}(z) = \max(0, z)
$$

Ici $\text{ReLU}(0{,}05) = 0{,}05$ ; pour $z = -0{,}3$ on aurait 0. Sans fonction non linéaire, empiler des couches ne servirait à rien : une suite de sommes pondérées reste une seule somme pondérée. ReLU est la plus simple et la plus rapide à calculer.

**Une couche entière (couche dense).** $m$ neurones qui lisent les mêmes $n$ entrées s'écrivent avec une matrice $W$ de taille $m \times n$ :

$$
\mathbf{y} = f(W\mathbf{x} + \mathbf{b})
$$

Elle a $m \times n + m$ paramètres (poids + biais).

---

## 3. L'image vue par le réseau

La zone trouvée par la détection est :

1. **recadrée** : on garde la partie centrale, $\frac{48}{56} = 86\,\%$ de la largeur, comme à l'entraînement (`CADRAGE`) ;
2. **redimensionnée** à 48 × 48 pixels ;
3. **normalisée** : chaque valeur passe de 0–255 à −1–1 :

$$
x' = \frac{x - 127{,}5}{127{,}5} \qquad 0 \to -1 \qquad 127{,}5 \to 0 \qquad 255 \to 1
$$

Des entrées centrées autour de 0 facilitent l'apprentissage. Le réseau reçoit donc un tableau de $3 \times 48 \times 48 = 6\,912$ nombres (3 couleurs, 48 lignes, 48 colonnes). Code : `cv2.dnn.blobFromImage(roi, 1/127.5, (48, 48), (127.5, 127.5, 127.5), swapRB=True)` dans [cnn_classifier.py](../JetsonNano/road_sign_recognition/cnn_classifier.py), et la même formule `normalise` dans `train_cnn.py`.

---

## 4. La convolution : un filtre que le réseau apprend lui-même

**En mots simples.** Une couche dense relierait chaque neurone aux 6 912 pixels : beaucoup trop de poids, et aucune notion de voisinage. La convolution fait glisser un **petit filtre 3 × 3** sur toute l'image, exactement comme le flou gaussien du fichier 11 (§ 2) ou le filtre de Sobel (§ 10). La différence : **les 9 coefficients ne sont pas choisis à la main, ils sont appris**. Un filtre apprend à réagir aux bords verticaux, un autre au rouge, un autre aux coins…

**Formule (convolution du cours P1 diapo 95, étendue à plusieurs canaux).** Pour le canal de sortie $k$, au pixel $(x, y)$ :

$$
z_k(x, y) = \sum_{c=1}^{C_{\text{entrée}}} \;\sum_{i=-1}^{1} \sum_{j=-1}^{1} w_{k,c}(i, j)\; I_c(x + i,\; y + j) + b_k
$$

puis $a_k(x, y) = \text{ReLU}(z_k(x, y))$. Le résultat $a_k$ est une **carte de caractéristiques** : une image qui dit, en chaque endroit, combien le motif du filtre $k$ est présent.

(Les réseaux calculent en réalité une corrélation, sans retourner le masque ; comme le masque est appris, cela revient au même.)

**Exemple.** Un point brillant (200) sur un fond à 10, et un filtre qui détecte les points isolés (le laplacien du cours, P2 diapo 123) :

$$
I = \begin{pmatrix}10&10&10\\10&200&10\\10&10&10\end{pmatrix} \qquad w = \begin{pmatrix}0&-1&0\\-1&4&-1\\0&-1&0\end{pmatrix} \qquad z = 4 \times 200 - 4 \times 10 = 760
$$

Sur un fond uniforme, ce filtre donne 0. Le réseau découvre seul des filtres de ce genre.

**Remplissage (*padding*).** Une bordure d'un pixel est ajoutée autour de l'image : la sortie garde la taille 48 × 48.

**Nombre de paramètres** d'une couche de convolution 3 × 3 : $3 \times 3 \times C_{\text{entrée}} \times C_{\text{sortie}}$. Exemple : la première couche, 3 couleurs vers 32 filtres : $9 \times 3 \times 32 = 864$ poids.

---

## 5. Les autres couches

### 5.1 Normalisation par lot (BatchNorm)

**En mots simples.** Après chaque convolution, on remet les valeurs à une échelle stable : moyenne 0, écart-type 1, puis une échelle et un décalage appris. L'apprentissage devient plus rapide et plus stable.

$$
\hat{z} = \frac{z - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}} \qquad y = \gamma\,\hat{z} + \beta
$$

$\mu_B$, $\sigma_B^2$ : moyenne et variance du canal sur le lot d'images en cours ; $\gamma$, $\beta$ : appris ; $\varepsilon = 10^{-5}$ évite la division par 0. Après l'entraînement, on utilise des moyennes et variances fixes, mesurées pendant l'entraînement.

**À l'export pour la Jetson**, la normalisation est fusionnée dans la convolution qui la précède (le calcul est le même, en une seule opération) :

$$
w' = \frac{\gamma}{\sqrt{\sigma^2 + \varepsilon}}\, w \qquad b' = \beta - \frac{\gamma\,\mu}{\sqrt{\sigma^2 + \varepsilon}}
$$

### 5.2 Sous-échantillonnage (MaxPool 2 × 2)

On découpe la carte en carrés de 2 × 2 et on garde le maximum de chaque carré :

$$
a'(x, y) = \max\big(a(2x, 2y),\ a(2x+1, 2y),\ a(2x, 2y+1),\ a(2x+1, 2y+1)\big)
$$

La carte est divisée par 2 en largeur et en hauteur. Le réseau devient tolérant à un petit décalage, et les couches suivantes voient une zone plus large de l'image.

### 5.3 Mise à plat et couches denses

À la fin, les $128 \times 6 \times 6 = 4\,608$ valeurs sont mises bout à bout (*Flatten*) et passent dans deux couches denses (§ 2) : 4 608 → 256 → 29. Les 29 nombres de sortie s'appellent les **logits** : un score par classe.

### 5.4 Dropout (pendant l'entraînement seulement)

À chaque image d'entraînement, chaque valeur entrant dans une couche dense est mise à 0 avec une probabilité $p = 0{,}4$ ; celles qui restent sont multipliées par $\frac{1}{1-p} = 1{,}67$ pour garder la même moyenne. Le réseau ne peut pas compter sur un seul neurone et apprend des indices redondants : il généralise mieux. Pendant l'inférence, le dropout est désactivé.

---

## 6. Le réseau complet (`PetitCNN`)

| Étape | Opération | Taille en sortie | Paramètres |
|---|---|---|---|
| Entrée | zone normalisée | 3 × 48 × 48 | — |
| Bloc 1 | conv 3×3 (3→32), BN, ReLU | 32 × 48 × 48 | 864 + 64 |
| | conv 3×3 (32→32), BN, ReLU | 32 × 48 × 48 | 9 216 + 64 |
| | MaxPool 2×2 | 32 × 24 × 24 | — |
| Bloc 2 | conv 3×3 (32→64), BN, ReLU | 64 × 24 × 24 | 18 432 + 128 |
| | conv 3×3 (64→64), BN, ReLU | 64 × 24 × 24 | 36 864 + 128 |
| | MaxPool 2×2 | 64 × 12 × 12 | — |
| Bloc 3 | conv 3×3 (64→128), BN, ReLU | 128 × 12 × 12 | 73 728 + 256 |
| | conv 3×3 (128→128), BN, ReLU | 128 × 12 × 12 | 147 456 + 256 |
| | MaxPool 2×2 | 128 × 6 × 6 | — |
| Tête | Flatten | 4 608 | — |
| | Dropout 0,4, dense 4 608 → 256, ReLU | 256 | 1 179 904 |
| | Dropout 0,4, dense 256 → 29 | 29 | 7 453 |
| **Total** | | | **1 474 813** |

Vérification : $286\,560$ (convolutions) $+\ 896$ (BatchNorm, $\gamma$ et $\beta$) $+\ 1\,179\,904 + 7\,453 = 1\,474\,813$, le nombre affiché par l'entraînement. À 4 octets par nombre : 5,9 Mo, la taille du fichier `panneaux_cnn.onnx`.

**Calculs par zone** : environ 88 millions de multiplications-additions (par exemple, la deuxième convolution : $48 \times 48 \times 32 \times (3 \times 3 \times 32) = 21{,}2$ millions). C'est ce qu'il faudra mesurer sur la Jetson.

**Pourquoi les filtres deviennent de plus en plus « intelligents ».** Les premiers filtres voient 3 × 3 pixels : ils détectent des bords et des couleurs. Après chaque MaxPool, un filtre 3 × 3 couvre une zone deux fois plus grande de l'image d'origine : le bloc 2 combine des bords en traits et en arcs, le bloc 3 en chiffres et en symboles. Les couches denses décident à partir de ces symboles.

Pourquoi seulement ces couches : l'OpenCV de la Jetson (version 4.1.1, JetPack 4.6) ne sait lire que des couches simples (Conv, BatchNorm, ReLU, MaxPool, Flatten, Gemm).

---

## 7. De 29 scores à une probabilité : softmax

**En mots simples.** Les logits peuvent être négatifs et ne somment pas à 1. Softmax les transforme en probabilités : toutes positives, de somme 1, la plus grande restant la plus grande.

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{29} e^{z_j}}
$$

**Exemple avec 3 classes.** Logits $z = (4;\ 1{,}5;\ 0{,}2)$ : $e^4 = 54{,}6$, $e^{1{,}5} = 4{,}48$, $e^{0{,}2} = 1{,}22$, somme $60{,}3$, donc

$$
p = (0{,}905;\ 0{,}074;\ 0{,}020)
$$

Dans le code, on soustrait d'abord le plus grand logit ($e^{z_k - z_{\max}}$) : le résultat est identique et on évite de dépasser la capacité des nombres pour de grands logits.

**Décision** (fonction `predict`) :

$$
k^{\star} = \arg\max_k\, p_k \qquad \text{lecture} =
\begin{cases}
\text{classe } k^{\star} & \text{si } p_{k^{\star}} \ge 0{,}80 \text{ et } k^{\star} \neq \text{AUTRE}\\
\text{UNKNOWN} & \text{sinon}
\end{cases}
$$

**La classe AUTRE.** Un réseau de classification choisit toujours une de ses classes. Sans classe « rien de connu », une tache rouge ou un panneau hors projet serait forcément lu comme un panneau du projet. AUTRE a été apprise sur 7 260 images : 4 260 photos GTSRB de panneaux hors projet et 3 000 exemples fabriqués (taches rouges et bleues, disques clairs, panneaux mal cadrés).

---

## 8. Mesurer l'erreur : la fonction de perte

**En mots simples (cours P2 diapo 149).** Pour apprendre, il faut un nombre qui dit « à quel point le réseau s'est trompé » : la **perte**. Elle vaut presque 0 si le réseau donne une forte probabilité à la bonne classe, et beaucoup plus si la bonne classe a une faible probabilité. Apprendre = changer les poids pour faire baisser la perte.

**Entropie croisée.** Si la bonne classe est $y$ :

$$
L = -\ln p_y
$$

| Probabilité donnée à la bonne classe | Perte |
|---|---|
| 0,9 | $-\ln 0{,}9 = 0{,}105$ |
| 0,3 | $-\ln 0{,}3 = 1{,}204$ |
| 0,01 | $-\ln 0{,}01 = 4{,}6$ |

Une erreur sûre d'elle coûte très cher : le réseau apprend à être prudent.

**Lissage des étiquettes ($\varepsilon = 0{,}05$).** Au lieu d'exiger 100 % pour la bonne classe, on vise une cible un peu adoucie. Avec $K = 29$ classes :

$$
q_k =
\begin{cases}
1 - \varepsilon + \dfrac{\varepsilon}{K} = 0{,}9517 & \text{pour la bonne classe}\\[2mm]
\dfrac{\varepsilon}{K} = 0{,}0017 & \text{pour chacune des 28 autres}
\end{cases}
\qquad
L = -\sum_{k=1}^{K} q_k \ln p_k
$$

Le réseau évite de donner des probabilités de 0,99999 : ses probabilités sont plus honnêtes, et le seuil de 0,80 a plus de sens.

**Conséquence visible dans le journal** : la perte ne descend jamais à 0. Même un réseau parfait, qui donnerait $p = q$, aurait une perte égale à l'entropie de $q$ :

$$
-\big(0{,}9517 \ln 0{,}9517 + 28 \times 0{,}0017 \ln 0{,}0017\big) \approx 0{,}354
$$

Notre perte finale est 0,390 (le dropout et l'augmentation ajoutent un peu).

---

## 9. Apprendre : descente de gradient et rétropropagation

**En mots simples (cours P2 diapo 152 : « ajuste ses paramètres par rétropropagation et descente de gradient »).** Imaginez être dans le brouillard sur une colline et vouloir descendre : on tâte la pente sous ses pieds et on fait un pas vers le bas. Le **gradient** est cette pente : pour chaque poids, de combien la perte change si on augmente un peu ce poids.

**Formule de base.** Pour chaque poids $w$, avec un **taux d'apprentissage** $\eta$ (la longueur du pas) :

$$
w \leftarrow w - \eta\, \frac{\partial L}{\partial w}
$$

**Exemple complet avec un seul neurone.** Prédiction $\hat{y} = w\,x$, entrée $x = 2$, valeur voulue $t = 3$, poids de départ $w = 0{,}5$, perte $L = (\hat{y} - t)^2$, $\eta = 0{,}05$.

| | Calcul | Valeur |
|---|---|---|
| Prédiction | $\hat{y} = 0{,}5 \times 2$ | 1 |
| Perte | $(1 - 3)^2$ | 4 |
| Gradient | $\frac{\partial L}{\partial w} = 2(\hat{y} - t)\,x = 2 \times (-2) \times 2$ | −8 |
| Nouveau poids | $0{,}5 - 0{,}05 \times (-8)$ | 0,9 |
| Nouvelle prédiction et perte | $\hat{y} = 1{,}8$ ; $(1{,}8 - 3)^2$ | 1,44 |

En un pas, la perte passe de 4 à 1,44. Le réseau fait la même chose pour ses 1 474 813 poids à la fois.

**Rétropropagation.** Pour un poids d'une couche du début, la perte dépend de lui à travers toutes les couches suivantes. On calcule le gradient en partant de la fin, couche par couche, avec la règle de dérivation des fonctions composées :

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a_{\text{sortie}}} \cdot \frac{\partial a_{\text{sortie}}}{\partial a_{\text{avant}}} \cdots \frac{\partial a}{\partial w}
$$

PyTorch fait ce calcul automatiquement (`perte.backward()`).

**Par lots.** On ne calcule pas le gradient sur une seule image mais sur un **lot** de 256 images (la moyenne de leurs gradients) : la direction est plus fiable, et la carte graphique traite les 256 en parallèle. Un passage sur toutes les images s'appelle une **époque** : $30\,590 / 256 = 119$ pas par époque, 25 époques, soit 2 975 pas, environ 8 secondes par époque sur la RTX 3050.

### 9.1 L'optimiseur AdamW

La descente simple utilise le même pas pour tous les poids. AdamW adapte le pas de chaque poids en gardant une moyenne de ses gradients passés ($g_t$ : gradient au pas $t$) :

$$
m_t = \beta_1\, m_{t-1} + (1 - \beta_1)\, g_t \qquad v_t = \beta_2\, v_{t-1} + (1 - \beta_2)\, g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t} \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \qquad w \leftarrow w - \eta\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda\, w\right)
$$

| Symbole | Valeur | Rôle |
|---|---|---|
| $\beta_1$ | 0,9 | moyenne des gradients : garde l'élan, lisse le bruit |
| $\beta_2$ | 0,999 | moyenne des carrés : un poids aux gradients très variables fait des pas plus prudents |
| $\epsilon$ | $10^{-8}$ | évite la division par 0 |
| $\lambda$ | $5 \times 10^{-4}$ | « décroissance des poids » : tire légèrement chaque poids vers 0, ce qui limite l'apprentissage par cœur |

### 9.2 Le taux d'apprentissage en un cycle (OneCycle)

$\eta$ ne reste pas fixe :

| Phase | Pas | $\eta$ |
|---|---|---|
| Montée | 30 % premiers pas | de $3 \times 10^{-3}/25 = 1{,}2 \times 10^{-4}$ à $3 \times 10^{-3}$ |
| Descente (en cosinus) | 70 % restants | de $3 \times 10^{-3}$ à presque 0 |

Petits pas au début (le réseau est encore aléatoire), grands pas pour avancer, puis pas de plus en plus fins pour se poser au fond de la vallée.

---

## 10. Les données d'entraînement

### 10.1 D'où viennent les 30 590 images

| Source | Images | Rôle |
|---|---|---|
| GTSRB, vraies photos (part entraînement) | 23 490 | tous les panneaux du projet sauf 90 et 110 |
| Panneaux dessinés dans des scènes | 4 100 | 300 par vitesse et STOP, 700 pour 90 et 110 (absents de GTSRB) |
| Exemples négatifs fabriqués | 3 000 | taches rouges, bleues, disques clairs, panneaux mal cadrés : classe AUTRE |

**Validation sans tricher.** GTSRB filme chaque panneau 30 fois en s'approchant (une « piste »). Si on tirait la validation au hasard, une photo presque identique serait dans les deux groupes et le score serait faussement bon. Une piste sur dix part entière en validation : 3 150 images que le réseau ne voit jamais pendant l'apprentissage. Le test final se fait sur les 12 630 photos de test officielles.

### 10.2 Tirage équilibré

Il y a 1 650 images de 50 mais 120 de virage à gauche. Si on tirait au hasard, le réseau verrait surtout des 50. Chaque image est tirée avec une probabilité inversement proportionnelle à l'effectif de sa classe :

$$
P(\text{tirer l'image } i) \propto \frac{1}{n_{c(i)}}
$$

($n_{c(i)}$ : nombre d'images de la classe de l'image $i$.) Chaque classe est alors vue aussi souvent que les autres.

### 10.3 Augmentation : de nouvelles images à chaque lot

À chaque pas, chaque image est déformée au hasard sur la carte graphique, pour que le réseau ne voie jamais deux fois exactement la même (fonction `augmente`) :

**Géométrie** : rotation $\theta \in [-10°, 10°]$, zoom $s \in [0{,}80 ;\ 1{,}15]$, décalage $(t_x, t_y)$ de ±8 %, par une transformation affine :

$$
\begin{pmatrix} x' \\ y' \end{pmatrix} =
\begin{pmatrix} s\cos\theta & -s\sin\theta \\ s\sin\theta & s\cos\theta \end{pmatrix}
\begin{pmatrix} x \\ y \end{pmatrix} +
\begin{pmatrix} t_x \\ t_y \end{pmatrix}
$$

**Couleur**, sur des valeurs entre 0 et 1, $\bar{x}$ étant la moyenne de l'image et $g$ son niveau de gris :

| Effet | Formule | Plage tirée |
|---|---|---|
| Luminosité et contraste | $x' = (x - \bar{x})\,c + \bar{x}\,\ell$ | $c \in [0{,}6 ;\ 1{,}4]$, $\ell \in [0{,}5 ;\ 1{,}5]$ |
| Saturation | $x' = g + (x - g)\,s$ | $s \in [0{,}6 ;\ 1{,}4]$ |
| Flou (une image sur 3 environ) | filtre moyenneur 3 × 3 (cours P1 diapo 96) | — |
| Bruit | $x' = x + \mathcal{N}(0, \sigma^2)$ | $\sigma \in [0 ;\ 0{,}04]$ |

**Jamais de miroir** : un 50 retourné n'est plus un 50, et une flèche à droite deviendrait une flèche à gauche.

---

## 11. Évaluer le réseau

| Mesure | Formule | Notre résultat (test GTSRB, 12 630 photos) |
|---|---|---|
| Précision globale | $\frac{\text{images bien classées}}{\text{images}}$ | 99,47 % |
| Rappel d'une classe | $\frac{\text{images de la classe bien lues}}{\text{images de la classe}}$ | de 51,7 % (piétons) à 100 % |
| Taux d'acceptation au seuil 0,80 | $\frac{\text{images avec } p_{\max} \ge 0{,}80}{\text{images}}$ | 97,12 % |
| Précision des images acceptées | $\frac{\text{acceptées et justes}}{\text{acceptées}}$ | 99,98 % |
| Erreurs critiques | une vitesse lue à la place d'une autre | 15 sur 4 170 ; 2 au seuil 0,80 |

**Matrice de confusion** : un tableau $C$ de 29 × 29 où $C_{ij}$ = nombre d'images de la vraie classe $i$ lues comme $j$ (fichier `models/confusion_test.png`). La diagonale contient les bonnes lectures ; tout ce qui est en dehors est une erreur. On y voit d'un coup d'œil que les erreurs restantes sont entre panneaux de danger (piétons lus « danger »).

**Courbe d'apprentissage** (`models/entrainement.csv`) :

| Époque | Perte | Précision entraînement | Précision validation |
|---|---|---|---|
| 1 | 2,274 | 37,1 % | 54,5 % |
| 2 | 0,958 | 81,7 % | 91,6 % |
| 5 | 0,520 | 97,7 % | 94,9 % |
| 12 | 0,417 | 99,6 % | 99,3 % |
| 25 | 0,390 | 99,9 % | 99,6 % |

Les deux précisions montent ensemble et restent proches : le réseau n'apprend pas par cœur (sinon la précision d'entraînement monterait seule et celle de validation stagnerait). Le réseau gardé est celui de la meilleure validation.

### 11.1 Le piège de l'écart de domaine

Un réseau excellent sur les images qui ressemblent à son entraînement peut échouer sur d'autres. Le premier essai, entraîné sur GTSRB seul, lisait 99,8 % des photos GTSRB mais refusait presque tous les STOP dessinés (fichier 08, § 6). Les panneaux du prototype seront imprimés et filmés par une autre caméra : c'est pourquoi la vraie validation reste l'essai avec le prototype (EXG-61), et pourquoi des photos prises avec cette caméra devraient être ajoutées à l'entraînement.

---

## 12. Du PC à la Jetson

| Étape | Outil | Formule ou valeur |
|---|---|---|
| Entraînement | PyTorch + CUDA sur la RTX 3050 | § 8 à 10 |
| Export | `torch.onnx.export`, format ONNX opset 11 | BatchNorm fusionnée dans les convolutions (§ 5.1) |
| Vérification | relecture par OpenCV, comparaison des sorties | écart maximal $2{,}9 \times 10^{-6}$ |
| Inférence sur la Jetson | `cv2.dnn.readNetFromONNX`, sans PyTorch | même recadrage, même normalisation (§ 3) |

ONNX est un format standard qui décrit les couches et contient les 1 474 813 poids. La Jetson n'a besoin que d'OpenCV, déjà présent dans JetPack.

---

## 13. Les quatre sécurités autour du réseau

Le réseau seul ne décide jamais. Une lecture n'arrive au STM32 que si elle franchit quatre barrières :

| Barrière | Ce qu'elle refuse | Où |
|---|---|---|
| Classe AUTRE | ce qui n'est pas un panneau du projet | réseau (§ 7) |
| Seuil 0,80 | les lectures hésitantes | `CnnClassifier.predict` |
| Cohérence couleur/forme | un « STOP » dans un cercle bleu, une vitesse dans un triangle | `recognize` (fichier 11, § 11.2) |
| Vote 3 sur 5 | une erreur isolée sur une image | `Vote` (fichier 11, § 15) |

Mesuré sur 2 340 photos de panneaux hors projet : 0,21 % de fausses alertes sur une seule image, avant le vote.

---

## 14. Petit lexique

| Mot | Sens |
|---|---|
| Poids, biais | nombres appris par le réseau |
| Paramètres | l'ensemble des poids et biais (1 474 813 ici) |
| Couche | un ensemble de neurones qui font le même type de calcul |
| Logit | score brut d'une classe, avant softmax |
| Étiquette | la bonne réponse associée à une image d'entraînement |
| Époque | un passage sur toutes les images d'entraînement |
| Lot (*batch*) | groupe d'images traitées ensemble (256) |
| Taux d'apprentissage | longueur du pas de la descente de gradient |
| Surapprentissage | le réseau apprend par cœur les images d'entraînement au lieu de la règle générale |
| Validation | images mises de côté pour choisir le meilleur réseau |
| Test | images jamais utilisées, pour la mesure finale |
| Inférence | utiliser le réseau entraîné sur une nouvelle image |
| Augmentation | déformations aléatoires des images d'entraînement |
| ONNX | format de fichier standard pour un réseau entraîné |
