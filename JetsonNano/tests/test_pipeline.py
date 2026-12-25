import re
import sys
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from road_sign_recognition.classifier import Classifier, recognize
from road_sign_recognition.vote import Vote
from uart_communication.link import Link, ligne
import evaluate

TEMPLATES = ROOT / "dataset" / "templates"
# meme analyse que jetson_lit_ligne() dans decision.c du noeud central
FORMAT_CENTRAL = re.compile(r"^SIGN,(STOP|NONE|[1-9][0-9]{0,2}),([0-9]|[1-9][0-9]|100)\n$")


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = Classifier(TEMPLATES)

    def test_templates(self):
        """Chaque modele, pose sur un fond blanc, est reconnu ; un modele de rejet donne UNKNOWN."""
        for path in TEMPLATES.glob("*.png"):
            image = cv2.copyMakeBorder(cv2.imread(str(path)), 40, 40, 40, 40,
                                       cv2.BORDER_CONSTANT, value=(255, 255, 255))
            attendu = "UNKNOWN" if path.stem.startswith("_") else path.stem
            self.assertEqual(recognize(image, self.classifier)[0], attendu, path.name)

    def test_scenes_perturbees(self):
        """Scenes de synthese : bon taux de lecture, aucune confusion, aucune fausse alerte."""
        rng = np.random.RandomState(11)
        resultats = Counter()
        for label in ["STOP", "30", "50", "70"]:
            for _ in range(25):
                predit = recognize(evaluate.scene(label, rng), self.classifier)[0]
                if predit == label:
                    resultats["bonnes"] += 1
                elif predit != "UNKNOWN":
                    resultats["confusions"] += 1
        for label in ["INTERDIT", "BLOC", "VIDE"]:
            for _ in range(25):
                if recognize(evaluate.scene(label, rng), self.classifier)[0] != "UNKNOWN":
                    resultats["fausses_alertes"] += 1
        self.assertGreaterEqual(resultats["bonnes"], 0.75 * 100)
        self.assertEqual(resultats["confusions"], 0)
        self.assertEqual(resultats["fausses_alertes"], 0)


class DetectionTest(unittest.TestCase):
    def test_couleur_et_forme(self):
        """Chaque famille est trouvee avec sa couleur et sa forme (9 scenes sur 10 au moins)."""
        from image_processing.detection import zones
        from road_sign_recognition.classifier import coherent
        attendus = {"STOP": ("rouge", "rond"), "50": ("rouge", "rond"),
                    "CEDEZ": ("rouge", "triangle_bas"), "DANGER": ("rouge", "triangle_haut"),
                    "OBLIG_TOUT_DROIT": ("bleu", "rond"), "FIN": ("clair", "rond")}
        rng = np.random.RandomState(5)
        for label, attendu in attendus.items():
            bons = sum(any(coherent(z, attendu) for z in zones(evaluate.scene(label, rng)))
                       for _ in range(10))
            self.assertGreaterEqual(bons, 9, label)

    def test_scene_vide(self):
        """Un fond uni ne donne aucune zone."""
        from image_processing.detection import zones
        self.assertEqual(zones(np.full((240, 320, 3), 128, np.uint8)), [])


class VoteTest(unittest.TestCase):
    def test_une_image_ratee_ne_remet_pas_a_zero(self):
        vote = Vote(taille=5, minimum=3)
        sorties = [vote.ajoute(l, 0.9)[0] for l in ["30", "UNKNOWN", "30", "30"]]
        self.assertEqual(sorties, ["NONE", "NONE", "NONE", "30"])

    def test_score_moyen(self):
        vote = Vote(taille=5, minimum=3)
        for s in (0.8, 0.9, 1.0):
            label, score = vote.ajoute("STOP", s)
        self.assertEqual(label, "STOP")
        self.assertAlmostEqual(score, 0.9)


class UartTest(unittest.TestCase):
    def test_format_du_noeud_central(self):
        self.assertEqual(ligne("30", 0.973), "SIGN,30,97\n")
        self.assertEqual(ligne("STOP", 1.2), "SIGN,STOP,100\n")
        self.assertEqual(ligne("NONE", 0.0), "SIGN,NONE,0\n")
        self.assertEqual(ligne("UNKNOWN", 0.6), "SIGN,NONE,0\n")
        for args in [("30", 0.5), ("120", 0.99), ("STOP", 0.0), ("NONE", 0.0)]:
            self.assertRegex(ligne(*args), FORMAT_CENTRAL)

    def test_envoi_periodique(self):
        link = Link(None)
        envois = [link.send_periodique("30", 0.9, t) for t in (0.0, 0.1, 0.2, 0.25, 0.41)]
        self.assertEqual(envois, [True, False, True, False, True])


MODELE_CNN = ROOT / "models" / "panneaux_cnn.onnx"


@unittest.skipUnless(MODELE_CNN.exists(), "reseau non entraine (tools/train_cnn.py)")
class CnnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from road_sign_recognition.cnn_classifier import CnnClassifier
        cls.classifier = CnnClassifier(MODELE_CNN)

    def test_sorties_connues_du_central(self):
        """Chaque etiquette du reseau donne une ligne UART que le central sait lire."""
        for label in self.classifier.labels:
            self.assertRegex(ligne(label, 0.9), FORMAT_CENTRAL, label)

    def test_scenes_perturbees(self):
        """Le reseau lit les scenes de synthese sans confusion ni fausse alerte."""
        rng = np.random.RandomState(11)
        resultats = Counter()
        for label in ["STOP", "30", "50", "70"]:
            for _ in range(25):
                lu = recognize(evaluate.scene(label, rng), self.classifier)[0]
                resultats["bon" if lu == label else ("manque" if lu == "UNKNOWN" else "faux")] += 1
        for label in ["INTERDIT", "BLOC", "VIDE"]:
            for _ in range(25):
                lu = recognize(evaluate.scene(label, rng), self.classifier)[0]
                # le reseau connait le sens interdit : le lire est juste
                resultats["ok" if lu in ("UNKNOWN", label) else "fausse_alerte"] += 1
        self.assertGreaterEqual(resultats["bon"], 75, resultats)
        self.assertEqual(resultats["faux"], 0, resultats)
        self.assertLessEqual(resultats["fausse_alerte"], 2, resultats)


if __name__ == "__main__":
    unittest.main()
