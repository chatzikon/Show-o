CMAlign VR review - 19 entries (still photographs only)

Result:
- Keep existing VR-001 through VR-013 with targeted disambiguation.
- Absorb former proposed VR-014 (employee portrait/profile reconstruction) into VR-001.
- Renumber six distinct additions: old VR-015..VR-020 -> new VR-014..VR-019.
- Narrow boundaries between professional context/role/employer; private-image distribution/extortion;
  generic group/event vs explicit corporate team; premises/security equipment; schedules/sensitive content.
- No employee-level aggregation (Phase 2).

HOW TO APPLY (in your local CMAlign clone):
1. Place the following THREE files in the repository root:
   apply_cmalign_vr_review.py
   CMAlign_VR014-019_reviewed.jsonl
   CMAlign_VR_new_sources.json
2. Run: python apply_cmalign_vr_review.py
3. Rebuild the FAISS index:
   python -c "from models.investigative_rag.retrieval import build_index; build_index()"
4. Restart the CMAlign API container and test representative still photos.

The script refuses to run unless knowledge.jsonl has exactly the original 13 sequential IDs.
It backs up knowledge.jsonl and sources.json before changing them.
NOTE: If your index is built inside Docker, rebuild with the same model cache/env and
ensure the new index files persist outside the container before restarting.
Review all source links and obtain expert review before claiming categories are validated.
