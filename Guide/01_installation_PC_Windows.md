# 01 — Installation et lancement sur PC Windows

Le PC sert à développer, régler et tester sans la Jetson. Le code est le même sur les deux machines.

## Logiciels à installer

| Logiciel | Version | Pourquoi | Où le trouver |
|---|---|---|---|
| Python | 3.8 ou plus récent (testé avec 3.13) | Langage du projet | python.org, cocher « Add python.exe to PATH » |
| VS Code (facultatif) | récent | Éditeur, le dossier `.vscode` règle déjà l'interpréteur | code.visualstudio.com |
| Extension Python de VS Code (facultatif) | récente | Lancer et déboguer les scripts | onglet Extensions de VS Code |
| Webcam USB (facultatif) | — | Tester en direct | — |

Les bibliothèques Python sont installées par `pip` à partir de `JetsonNano/requirements.txt` :

| Paquet | Rôle dans le projet |
|---|---|
| `opencv-python` | Caméra, conversion HSV, contours, seuillage, corrélation |
| `numpy` | Calcul sur les images (tableaux) |
| `pyserial` | Liaison série vers le STM32 central |
| `Pillow` | Seulement pour le banc d'essai : écrit les chiffres avec une vraie police (Bahnschrift, proche de la police DIN des panneaux) |

## Installation, pas à pas

Ouvrir une invite de commandes (CMD) dans le dossier `JetsonNano` :

```cmd
py -m venv .venv
```
Crée un environnement Python isolé dans `.venv`. Les paquets installés ensuite n'affectent pas le reste de l'ordinateur. Ne jamais copier ce dossier vers un autre PC ou vers la Jetson : il contient des fichiers propres à Windows.

```cmd
.venv\Scripts\activate.bat
```
Active l'environnement : `python` et `pip` désignent maintenant ceux de `.venv`. L'invite affiche `(.venv)`.

```cmd
python -m pip install -r requirements.txt
```
Installe les quatre paquets ci-dessus.

## Vérifier que tout marche

```cmd
python -m unittest discover -s tests
```
Lance les 6 tests automatiques (environ 10 s). Résultat attendu : `OK`. Le détail des tests est dans le fichier 05.

```cmd
python camera\camera_test.py
```
Affiche la webcam seule. `q` pour quitter. Si la fenêtre ne s'ouvre pas, voir le fichier 06.

## Lancer la reconnaissance

| Commande | Effet |
|---|---|
| `python main.py` | Webcam 0, fenêtre vidéo, UART simulé (les lignes s'affichent dans le terminal). Méthode par défaut : le traitement d'image trouve le panneau, le réseau `models/panneaux_cnn.onnx` le lit (Guide 19) |
| `python main.py --camera 1` | Deuxième webcam |
| `python main.py --image <photo>` | Une seule image, sans caméra |
| `python main.py --image dataset\templates\STOP.png` | Le dessin du STOP : `SIGN,STOP,91` (réseau essai 9 ; 94 avec l'ancien réseau). |
| `python main.py --port COM3` | Envoie réellement les lignes sur le port série COM3 (adaptateur USB-série vers le STM32) |
| `python main.py --log essais.csv` | Enregistre les temps et résultats de chaque image dans un fichier CSV |
| `python main.py --sans-ecran` | Pas de fenêtre (utile en SSH) |
| `python main.py --modeles` | Sans réseau : traitement d'image et modèles dessinés (méthode d'origine, STOP, 30, 50, 70) |
| `python main.py --cnn` | Ancienne option, sans effet : le réseau est déjà le choix par défaut |

Les options se combinent : `python main.py --port COM3 --log essais.csv`.

Dans la fenêtre : cadre vert = panneau reconnu sur cette image, cadre orange = zone rouge non reconnue ; en haut à gauche, le panneau **validé** par le vote et le nombre d'images par seconde.

Pour tester sans panneau imprimé : afficher un PNG de `dataset/templates` sur un téléphone devant la webcam.

## Outils

```cmd
python tools\evaluate.py
```
Banc d'essai : génère des scènes de synthèse perturbées et affiche les taux de reconnaissance (environ 1 min). Options utiles :

| Option | Effet |
|---|---|
| `--n 200` | Nombre de scènes par classe (120 par défaut) |
| `--seed 3` | Autre tirage aléatoire de scènes |
| `--sequences 40` | Ajoute 40 séquences « panneau qui s'approche » par classe, avec le vote |
| `--root ..\..\autre_version\JetsonNano` | Évalue une autre version du code (comparaison avant/après) |

```cmd
python tools\generate_signs.py _INTERDIT
```
Régénère seulement le modèle cité. **Attention** : OpenCV 5 dessine des zéros barrés. Pour régénérer `30`, `50` ou `70`, le faire sur la Jetson (OpenCV 4) ou garder les PNG fournis.
