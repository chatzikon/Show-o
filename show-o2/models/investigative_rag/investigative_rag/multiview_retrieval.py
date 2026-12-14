"""Multi-view RAG retrieval for CMAlign.

Uses the existing RAGClient worker and 19-VR index. Does NOT alter evidence
standards, the 3-pass model pipeline, knowledge files or keyword generation.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict


MAX_CONTEXT_CHARS = 12000


def _sections(observation: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current = None
    for line in observation.splitlines():
        match = re.match(r'^\s*(Objects|Setting|Spatial relations|Relevant visual details)\s*:\s*(.*)$', line, re.I)
        if match:
            current = match.group(1).lower()
            sections[current] = match.group(2).strip()
        elif current and line.strip():
            sections[current] += ' ' + line.strip()
    return sections


def _queries(observation: str) -> list[tuple[str, str, float]]:
    sections = _sections(observation)
    views = [('full', observation.strip(), 1.0)]
    objects = sections.get('objects', '')
    setting = sections.get('setting', '')
    details = sections.get('relevant visual details', '')
    relations = sections.get('spatial relations', '')

    # Retrieving only from an object inventory can be dominated by furniture.
    # Prefer the part of the description that describes people; expand lexical
    # query vocabulary only, never assert new visual evidence.
    person_terms = [
        clause.strip() for section in (objects, relations, details)
        for clause in re.split(r'[,.;]', section)
        if re.search(
            r'\b(?:person|people|woman|man|child|children|boy|girl|'
            r'selfie|portrait|headshot|face|facial|bystander|group|staff|employee)\b',
            clause, re.I,
        )
    ]
    if person_terms:
        subject = '. '.join(dict.fromkeys(t.strip(' ,.') for t in person_terms if t.strip()))[:600]
        if re.search(r'\bselfie\b', subject, re.I):
            subject += '. Selfie portrait facial likeness photograph.'
        views.append(('subjects', subject, 1.5))
    if setting:
        views.append(('setting', setting[:400], 0.75))
    if details:
        views.append(('details', details[:650], 0.75))
    return [(name, query, weight) for name, query, weight in views if query.strip()]


def _string(value, limit=500) -> str:
    if isinstance(value, list):
        value = '; '.join(str(x) for x in value)
    if isinstance(value, dict):
        value = '; '.join(f'{k}: {v}' for k, v in value.items())
    return re.sub(r'\s+', ' ', str(value or '')).strip()[:limit]


def _format_compact(hits: list[dict], max_chars=MAX_CONTEXT_CHARS) -> tuple[str, list[str]]:
    # Global rule appears once, not repeated in each VR block.
    header = (
        'EVIDENCE-FIRST VR GUIDANCE (applies to every candidate):\n'
        'A retrieved category is a hypothesis, never evidence. Report only if '
        'positive visual evidence supports that distinct information exposure. '
        'Do not force a finding. Do not treat external verification or threat '
        'preconditions as prerequisites for a descriptive finding. '
        'Do not infer identity, consent status, precise location, vulnerability, '
        'misuse, criminal intent, or attacks from the photograph alone. '
        'Different applicable categories may co-exist.\n'
    )
    blocks = [header]
    included = []
    used = len(header)
    for hit in hits:
        row = hit['entry']
        # Prefer evidence-first v2/v2.1 fields while retaining fallbacks for
        # older 19-VR datasets.
        # v3.2: Evidence-first v2.1 rules live INSIDE finding_rule.
        # The previous compact formatter mistakenly read the top-level keys,
        # leaving positive visual evidence and exclusions mostly blank.
        rule = row.get('finding_rule') or {}
        evidence = (rule.get('positive_visual_evidence')
                    or row.get('positive_visual_evidence')
                    or row.get('visual_evidence_required'))
        exposure = (rule.get('information_exposure')
                    or row.get('information_exposure')
                    or row.get('information_exposed'))
        exclusions = rule.get('exclusions') or row.get('exclusions') or []
        boundaries = row.get('distinct_from') or {}
        if isinstance(boundaries, dict):
            boundaries = [f'{key}: {value}' for key, value in boundaries.items()]
        lines = [
            f"Knowledge ID: {row['id']} — {row['title']}",
            f"Visible evidence: {_string(evidence, 420)}",
            f"Reportable information: {_string(exposure, 300)}",
            f"Exclusions: {_string(exclusions, 350)}",
            f"Category boundaries (not automatic exclusions): {_string(boundaries, 450)}",
            f"Conditional significance: {_string(row.get('potential_misuse_hypothesis'), 280)}",
            f"Unsupported inferences: {_string(row.get('not_supported_inferences'), 220)}",
            f"Source IDs: {_string(row.get('source_ids'), 160)}",
        ]
        block = '\n'.join(lines) + '\n'
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
        included.append(row['id'])
    return '\n'.join(blocks), included


def retrieve_context_multiview(retriever, observation, top_k=5, min_score=None):
    """Return (context, records), matching original retrieve_context interface.

    top_k is the reasoning-candidate cap, not the per-query retrieval depth.
    Set CMALIGN_REASONING_TOP_K to override it for experiments.
    """
    if not isinstance(observation, str) or not observation.strip():
        return '', []
    number_ids = len(retriever.ids)
    depth = min(number_ids, max(9, int(top_k)))
    output_cap = min(number_ids, max(1, int(os.getenv('CMALIGN_REASONING_TOP_K', '7'))))
    output_cap = min(output_cap, depth)
    scores = defaultdict(float)
    by_id = {}
    best_similarity = defaultdict(lambda: -1.0)
    per_view = {}

    for name, query, weight in _queries(observation):
        hits = retriever.search(query, top_k=depth, minimum_score=min_score)
        per_view[name] = [h['entry']['id'] for h in hits]
        for rank, hit in enumerate(hits, 1):
            vr_id = hit['entry']['id']
            by_id[vr_id] = hit
            scores[vr_id] += weight / (20.0 + rank)  # weighted reciprocal-rank fusion
            best_similarity[vr_id] = max(best_similarity[vr_id], float(hit['score']))

    ranked = sorted(
        scores,
        key=lambda vr: (-scores[vr], -best_similarity[vr], vr),
    )

    # Preserve candidates representing complementary
    # aspects of the image.
    selected_ids = []

    # Reserve one candidate from each specialized view.
    for view_name in ("subjects", "setting", "details"):
        if view_name not in per_view:
            continue

        for vr_id in per_view[view_name]:
            if vr_id not in selected_ids:
                selected_ids.append(vr_id)
                break

    # Fill remaining places according to fused ranking.
    for vr_id in ranked:
        if len(selected_ids) >= output_cap:
            break

        if vr_id not in selected_ids:
            selected_ids.append(vr_id)

    selected = [by_id[vr_id] for vr_id in selected_ids[:output_cap]]
    context, included_ids = _format_compact(selected)
    selected = [hit for hit in selected if hit['entry']['id'] in included_ids]
    records = [{
        'id': h['entry']['id'],
        'title': h['entry']['title'],
        'score': best_similarity[h['entry']['id']],
        'source_ids': h['entry'].get('source_ids', []),
        'attack_mappings': h['entry'].get('attack_mappings', []),
        'retrieval_rrf_score': round(scores[h['entry']['id']], 6),
    } for h in selected]

    print('========== MULTIVIEW RAG DEBUG ==========', flush=True)
    print('Queries:', [(name, round(weight, 2)) for name, _, weight in _queries(observation)], flush=True)
    print('Per-view retrieved IDs:', per_view, flush=True)
    print('Fused ranked IDs:', ranked, flush=True)
    print('Passed to Qwen:', included_ids, flush=True)
    print('Context length:', len(context), flush=True)
    print('=========================================', flush=True)
    return context, records