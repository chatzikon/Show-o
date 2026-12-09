# CMAlign controlled investigative keyword integration

The vocabulary contains **57 controlled terms** mapped to **19 VR IDs**. It affects **only additional investigative keywords**. Visual keywords are still generated using the third Qwen3-VL pass; validated VR findings, exact VR titles, RAG retrieval, and the public API structure remain unchanged.

## Install in CMAlign

1. Extract this ZIP at the **CMAlign repository root**, preserving the `models/investigative_rag/` directories.
2. Run `python integrate_keywords.py` in that root.
3. Run `python -m unittest discover -s keyword_integration_tests -v` to test the logic.
4. Rebuild the Docker image and restart API (`docker compose up -d --build api`). No FAISS rebuild is necessary because neither the VR knowledge corpus nor embeddings changed.

## Install in original Show-o2 repository

The script also supports a `show-o2/investigative_rag/` layout. Extract the ZIP into the **Show-o2 repository root** as well. The installer will detect `investigative_rag/` and copy the supplied files from the ZIP’s `models/investigative_rag/` payload into it. Then run `python integrate_keywords.py` from that repository root.

## Behavior

* The model receives **only candidates mapped to already validated VRs**.
* It returns the **IDs** of selected terms, and the parser validates every ID or exact allowed label.
* Unknown terms or terms from other VRs are silently discarded.
* The model is instructed to require positive observation evidence; this is an LLM judgment, not a mathematically verified detector.
* Original validated VR titles are retained even if the keyword response is malformed.
* If no VR findings were validated, `investigative_keywords` is empty.
* The API keeps a list of strings (VR titles followed by standardized terms); vocabulary IDs are internal.

**Note:** This is the first implementation and needs representative-image testing; the 57 labels are analyst-derived and not official framework taxonomy labels.
