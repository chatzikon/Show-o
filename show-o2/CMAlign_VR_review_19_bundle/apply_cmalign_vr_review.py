#!/usr/bin/env python3
"""Apply reviewed CMAlign still-photo VR database update (13 -> 19 entries).

Usage from CMAlign repository root:
    python apply_cmalign_vr_review.py

Place CMAlign_VR014-019_reviewed.jsonl and CMAlign_VR_new_sources.json
beside this script. Backs up existing knowledge and sources before changing them.
Rebuild FAISS index separately after running this script.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
DB=Path('/home/chatziko/PycharmProjects/PythonProject/Show-o/show-o2/investigative_rag/data')
KNOWLEDGE=DB/'knowledge.jsonl'
SOURCES=DB/'sources.json'
ADDITIONS=HERE/'CMAlign_VR014-019_reviewed.jsonl'
NEW_SOURCES=HERE/'CMAlign_VR_new_sources.json'

def jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

original=jsonl(KNOWLEDGE)
assert [r['id'] for r in original]==[f'VR-{i:03d}' for i in range(1,14)], 'Expected original 13 VR entries; refusing to overwrite'
new=jsonl(ADDITIONS)
assert [r['id'] for r in new]==[f'VR-{i:03d}' for i in range(14,20)], 'Expected six reviewed additions'
rows=original+new
by={r['id']:r for r in rows}

# VR-001 absorbs former VR-014: add explicitly business/employee portrait context
# while retaining reusable-likeness exposure as its distinct visual mechanism.
r=by['VR-001']
r['observation_cues']=list(dict.fromkeys(r['observation_cues']+['employee-style headshot or organizational profile portrait']))
r['retrieval_text']='Portrait photographs and identity misuse. Clear reusable face portrait, selfie, headshot or employee-style profile photo may supply likeness material for deceptive identities. A photo alone cannot prove employment, unauthorized account creation, cloning, or impersonation. Distinct from visible role labels, employer logos and group associations.'
r['information_exposed']='A reusable facial likeness or portrait, including employee-style headshots; no identity verification.'
r['review_note']=r.get('review_note','')+' Expanded to absorb former proposed VR-014 (employee portrait/profile reconstruction), which duplicated this category.'

# Generic professional-looking photo vs explicit employer logo vs explicit role/authority.
r=by['VR-002']
r['retrieval_text']='Professional portraits and contextual impersonation. Visibly role-associated clothing or professional portrait setting may lend apparent authority in an impersonation scenario. Focus on the visual professional presentation, NOT readable job titles or rank (VR-014) and NOT mere corporate branding/affiliation (VR-012). No proof of employment or impersonation.'
r['review_note']=r.get('review_note','')+' Differentiated professional presentation from explicit role markers (VR-014) and company affiliation (VR-012).'
r=by['VR-012']
r['retrieval_text']='Professional and organizational affiliation exposure. Readable company logo, identifiable branded uniform, signposted corporate facility or employer-specific identifier visible in a photograph may disclose an apparent affiliation. NOT generic professional attire (VR-002), specific role/rank designation (VR-014), or group team context (VR-019). Employment must be independently verified.'
r['review_note']=r.get('review_note','')+' Narrowed to organizational identifiers rather than generic professional appearance or explicit job-title detail.'

# Private imagery vs coercion risk: separate by materially sensitive content.
r=by['VR-003']
r['title']='Private photograph and nonconsensual-distribution exposure'
r['retrieval_text']='Private photograph and nonconsensual-distribution exposure. Visible personal, domestic or intimate context that could be exposed through unauthorized sharing. Protect privacy without assuming sharing was nonconsensual. Coercion/extortion-specific sensitivity belongs to VR-004 only when particularly sensitive material is visibly present.'
r['not_supported_inferences']=list(dict.fromkeys(r['not_supported_inferences']+['extortion or coercion occurred']))
r['review_note']=r.get('review_note','')+' Separated general private-image sharing exposure from specifically coercion-relevant sensitive content (VR-004).'
r=by['VR-004']
r['title']='Sensitive private imagery and potential extortion leverage'
r['observation_cues']=['visibly intimate or highly sensitive personal context','private imagery showing clearly sensitive personal circumstances','image with materially sensitive private content beyond an ordinary home photograph']
r['visual_evidence_required']=['clearly visible intimate or materially sensitive personal content; a routine portrait or generic domestic scene is insufficient']
r['retrieval_text']='Sensitive private imagery and potential extortion leverage. Image itself reveals genuinely intimate or materially sensitive private content that might be used coercively if stolen; do NOT assign to ordinary selfies, generic private portraits or room interiors. Any extortion, threat, demand or coercive actor requires separate evidence.'
r['risk_preconditions']=['image visibly exposes materially sensitive private details','independent corroboration required before asserting actual threats, demands or extortion']
r['not_supported_inferences']=list(dict.fromkeys(r['not_supported_inferences']+['any extortion threat or demand exists','ordinary privacy exposure alone means coercive leverage']))
r['review_note']=r.get('review_note','')+' Tightened visible sensitivity threshold to avoid triggering on every private portrait or household image.'

# General social groups, event affiliation and explicit workplace teams.
r=by['VR-006']
r['retrieval_text']='Social relationships, group photographs, and bystander privacy. Ordinary groups, gatherings, bystanders or social photographs with no explicit corporate team markers; describe only co-presence, not personal relationships. Corporate team/department groups with clear organizational identifiers are a separate VR-019.'
r['review_note']=r.get('review_note','')+' Distinguish general social/bystander exposure from explicitly marked professional teams (VR-019).'
r=by['VR-011']
r['retrieval_text']='School, club, and event affiliation exposure. Readable school/club uniforms, banners, team jerseys or event signage disclose school, club or general event context. Explicit corporate employee-team signage belongs to VR-019; company branding without a team belongs to VR-012.'
r['review_note']=r.get('review_note','')+' Disambiguated school/club/general events from explicit organizational team context (VR-019).'

# Confirm coherent IDs and source references before replacing anything.
source_rows=json.loads(SOURCES.read_text(encoding='utf-8'))
new_source_rows=json.loads(NEW_SOURCES.read_text(encoding='utf-8'))
existing={s['source_id']:s for s in source_rows}
for s in new_source_rows:
    sid=s['source_id']
    if sid in existing and existing[sid]['url']!=s['url']:
        raise ValueError(f'Conflicting source URL for {sid}')
    existing.setdefault(sid,s)
assert len(rows)==19 and len({r['id'] for r in rows})==19
for r in rows:
    unknown=set(r.get('source_ids',[]))-existing.keys()
    if unknown: raise ValueError(f"{r['id']} references unknown sources: {unknown}")
    r['database_version']='0.6.0-draft'

stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
for src in (KNOWLEDGE,SOURCES):
    backup=src.with_name(src.name+f'.bak-{stamp}')
    backup.write_bytes(src.read_bytes())
    print('Backup:',backup)
KNOWLEDGE.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
SOURCES.write_text(json.dumps(list(existing.values()),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Updated:',KNOWLEDGE,'(19 unique VR entries)')
print('Updated:',SOURCES,'(all sources resolved)')
print('NEXT: rebuild the FAISS index; then restart the API and test retrieval.')
