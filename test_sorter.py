"""Checks the sorter.  Run: python -m unittest -v
The first test trains again and needs scikit-learn. The JavaScript test needs Node.js. Each is skipped if that is missing.
"""
import json, shutil, subprocess, unittest
from pathlib import Path

from sorter import load_model, sort_message

HERE = Path(__file__).resolve().parent
MODEL = load_model()
TRICKY = ["", "???", "12345", "MY CARD!!! my card, my card", "constructor toString __proto__", "caf\u00e9 card \u20b9500", "refund\nrefund\trefund"]


class SorterTest(unittest.TestCase):
    def test_same_answers_as_training(self):
        """The small model in model.json must agree with scikit-learn, and results.json must be true."""
        try:
            import train
        except ImportError:
            self.skipTest("scikit-learn is not installed")
        *_, x_test, y_test, chances = train.train()
        answers = [sort_message(MODEL, text) for text in x_test]
        gap = max(abs(a["chances"][team] - row[i]) for a, row in zip(answers, chances) for i, team in enumerate(MODEL["teams"]))
        self.assertLess(gap, 0.005)
        results = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(a["team"] == team for a, team in zip(answers, y_test)), results["right"])
        self.assertEqual(len(y_test), results["test"])

    def test_clear_messages(self):
        for text, team in [
            ("My new card still hasn't arrived", "Cards"),
            ("The cash machine gave me less money than I asked for", "Cash"),
            ("I sent money to my friend and it isn't there yet", "Transfers"),
        ]:
            answer = sort_message(MODEL, text)
            self.assertEqual((answer["team"], answer["ask_a_person"]), (team, False), text)

    def test_asks_a_person(self):
        for text in ["", "???", "qwerty zxcvb", "Why is it still pending?"]:
            self.assertTrue(sort_message(MODEL, text)["ask_a_person"], text)

    def test_page_gives_the_same_answers(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is not installed")
        texts = TRICKY + ["My new card still hasn't arrived", "Why is it still pending?", "Can I hold money in euros and dollars?"]
        code = (
            "const {sortMessage}=require('./sorter.js');const m=require('./model.json');"
            "const t=JSON.parse(require('fs').readFileSync(0,'utf8'));console.log(JSON.stringify(t.map(x=>sortMessage(m,x))))"
        )
        run = subprocess.run([node, "-e", code], input=json.dumps(texts), capture_output=True, text=True, encoding="utf-8", cwd=HERE, check=True)
        for text, page in zip(texts, json.loads(run.stdout)):
            ours = sort_message(MODEL, text)
            self.assertEqual((page["team"], page["askAPerson"], page["because"]), (ours["team"], ours["ask_a_person"], ours["because"]), text)
            self.assertAlmostEqual(page["chance"], ours["chance"], places=9)


if __name__ == "__main__":
    unittest.main()
