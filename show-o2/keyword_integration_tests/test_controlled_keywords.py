import importlib.util
import json
import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MOD = ROOT / "models/investigative_rag/controlled_keywords.py"
VOCAB = ROOT / "models/investigative_rag/data/keyword_vocabulary.json"

class TestVocabulary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("controlled_keywords_test", MOD)
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)
        # For unit tests, provide the existing normalizer and unfencing logic.
        pkg = types.ModuleType("testpkg")
        sys.modules["testpkg"] = pkg
        module = types.ModuleType("testpkg.structured_output")
        def normalize_keywords(values, limit=10):
            if not isinstance(values, list): return []
            out=[]
            for s in values:
                if isinstance(s,str) and s.strip() and s not in out:
                    out.append(s)
                if len(out)>=limit: break
            return out
        module.normalize_keywords = normalize_keywords
        module._unfence = lambda x: x.strip()
        sys.modules["testpkg.structured_output"] = module
        cls.mod.__package__ = "testpkg"

    def test_vocabulary(self):
        terms=self.mod.load_vocabulary()
        self.assertEqual(len(terms),57)
        self.assertEqual(set(v for t in terms for v in t["related_vrs"]),
                         {f"VR-{i:03d}" for i in range(1,20)})

    def test_whitelist_and_titles(self):
        findings=[{"vr_id":"VR-001","vr_title":"Portrait photographs and identity misuse",
                   "observation":"A clear solo headshot","significance":"A reusable portrait"}]
        raw=json.dumps({"visual_keywords":["person","headshot"],
                        "investigative_keywords":["IK-001","IK-001","IK-004","invented tag"]})
        visual, inv=self.mod.parse_keyword_output(raw,findings)
        self.assertEqual(visual,["person","headshot"])
        self.assertEqual(inv,[findings[0]["vr_title"],"Reusable portrait likeness"])
        self.assertIn("IK-001",self.mod.keyword_prompt("A headshot",findings))
        self.assertNotIn("IK-004",self.mod.keyword_prompt("A headshot",findings))

    def test_no_findings_or_bad_json(self):
        self.assertEqual(self.mod.parse_keyword_output('bad',[]),([],[]))
        f=[{"vr_id":"VR-001","vr_title":"Portrait photographs and identity misuse",
            "observation":"Person","significance":"Portrait"}]
        self.assertEqual(self.mod.parse_keyword_output('bad',f)[1],[f[0]["vr_title"]])

if __name__ == "__main__": unittest.main()
