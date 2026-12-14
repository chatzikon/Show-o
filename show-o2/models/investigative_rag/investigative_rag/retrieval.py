"""Semantic index and retrieval; imported by the isolated worker only for queries."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"




def load_rows(root=ROOT):
    path = Path(root) / "data" / "knowledge.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _corpus_digest(root):
    return hashlib.sha256((Path(root) / "data" / "knowledge.jsonl").read_bytes()).hexdigest()


def build_index(root=ROOT, model_name=DEFAULT_MODEL):
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    root = Path(root)
    rows = load_rows(root)
    model = SentenceTransformer(model_name)
    vectors = model.encode(
        [r["retrieval_text"] for r in rows], normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    folder = root / "index"
    folder.mkdir(exist_ok=True)
    faiss.write_index(index, str(folder / "knowledge.faiss"))
    manifest = {
        "model_name": model_name, "ids": [r["id"] for r in rows],
        "dimension": int(vectors.shape[1]), "corpus_sha256": _corpus_digest(root),
        "similarity": "cosine_using_normalized_inner_product",
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class Retriever:
    def __init__(self, root=ROOT):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.root = Path(root)
        manifest = json.loads((self.root / "index" / "manifest.json").read_text())
        if manifest["corpus_sha256"] != _corpus_digest(self.root):
            raise ValueError("Knowledge database changed: rebuild FAISS index")
        self.index = faiss.read_index(str(self.root / "index" / "knowledge.faiss"))
        self.rows = load_rows(self.root)
        self.ids = manifest["ids"]
        if len(self.ids) != self.index.ntotal or set(self.ids) != {r["id"] for r in self.rows}:
            raise ValueError("Index-to-record mismatch")
        if self.index.d != manifest["dimension"]:
            raise ValueError("Index dimension differs from manifest")
        self.by_id = {r["id"]: r for r in self.rows}
        self.model = SentenceTransformer(manifest["model_name"], device="cpu")

    def search(self, observation, top_k=5, minimum_score=None, include_review_needed=False):
        import numpy as np
        if not isinstance(observation, str) or not observation.strip():
            return []
        if not 1 <= top_k <= len(self.ids):
            raise ValueError("top_k out of range")
        vector = self.model.encode(
            [observation], normalize_embeddings=True, convert_to_numpy=True,
        ).astype("float32")
        scores, indices = self.index.search(np.ascontiguousarray(vector), len(self.ids))
        hits = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            row = self.by_id[self.ids[index]]
            if row["evidence_status"] == "analyst_extrapolation_review_needed" and not include_review_needed:
                continue
            if minimum_score is not None and float(score) < minimum_score:
                continue
            hits.append({"score": float(score), "entry": row})
            if len(hits) == top_k:
                break


        return hits


def format_context(hits, root=ROOT, max_chars=12000):
    """Evidence-first VR briefing; applicability and risk evaluation are separate.

    Retrieved entries are candidates, never automatic findings. Include each
    complete block if it fits. The same source metadata is retained on disk.
    """
    blocks = []
    length = 0
    for hit in hits:
        row = hit["entry"]
        rule = row.get("finding_rule", {})
        lines = [
            f"Knowledge ID: {row['id']} — {row['title']}",
            "APPLICABILITY — visible evidence: " + rule.get(
                "positive_visual_evidence", "; ".join(row.get("visual_evidence_required", []))),
            "REPORTABLE INFORMATION: " + rule.get(
                "information_exposure", row.get("information_exposed", "")),
            "EXCLUSIONS — do not apply if: " + rule.get("exclusions", "none"),
            "CATEGORY BOUNDARIES (comparison guidance, not automatic exclusion): " + "; ".join(
                f"{other}: {meaning}" for other, meaning in row.get("distinct_from", {}).items()
            ),
            "SOURCE-SUPPORTED BACKGROUND (not image evidence): " + row.get("source_supported_fact", ""),
            "SOURCE IDS: " + ", ".join(row.get("source_ids", [])),
            "CONDITIONAL SIGNIFICANCE (not a proven event): " + row.get("potential_misuse_hypothesis", ""),
            "UNSUPPORTED CLAIMS: " + "; ".join(row.get("not_supported_inferences", [])),
            "RISK / VERIFICATION (NOT prerequisites for reporting visible evidence): "
            + row.get("finding_rule", {}).get("risk_and_verification", "Independent confirmation may be required to assess consequences or alleged misuse."),
        ]
        block = "\n".join(lines)
        extra = len(block) + (2 if blocks else 0)
        if length + extra > max_chars:
            break
        blocks.append(block)
        length += extra
    return "\n\n".join(blocks)
