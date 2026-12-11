"""MITRE ATT&CK knowledge base built from the official STIX bundles: techniques with name,
description and tactics. Deprecated and revoked techniques are left out.

By default sub-techniques are folded into their parent (parent level). With
subtechniques=True they are kept as techniques of their own ("T1059.003", named
"Command and Scripting Interpreter: Windows Command Shell"), next to their parents."""
import json
import re


def parent_id(tid):
    return tid.strip().upper().split(".")[0]


def fold_to_parents(sets):
    """{doc: techniques} -> {doc: parent techniques}, to score a sub-technique run at parent level."""
    return {doc: sorted({parent_id(t) for t in tids}) for doc, tids in sets.items()}


def clean_description(text, limit=800):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text or "")   # markdown links
    text = re.sub(r"\(Citation:[^)]+\)", "", text)
    return text.strip()[:limit]


def _external_id(obj):
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id")
    return None


def _active(obj, kind):
    return obj.get("type") == kind and not obj.get("x_mitre_deprecated") and not obj.get("revoked") \
        and _external_id(obj)


def read_stix(path, subtechniques=False):
    """(techniques, tactics) of one STIX domain; sub-techniques are folded into their parent
    unless subtechniques is set."""
    with open(path) as f:
        objects = json.load(f)["objects"]
    tactic_objects = [o for o in objects if _active(o, "x-mitre-tactic")]
    tactic_ids = {o["x_mitre_shortname"]: _external_id(o) for o in tactic_objects}
    tactics = {_external_id(o): {"id": _external_id(o), "name": o["name"],
                                 "desc": clean_description(o.get("description", ""), 500)}
               for o in tactic_objects}
    techniques, subs = {}, []
    for o in objects:
        if not _active(o, "attack-pattern"):
            continue
        raw_id = _external_id(o).strip().upper()
        tid = parent_id(raw_id)
        entry = {
            "id": tid,
            "name": o.get("name", ""),
            "desc": clean_description(o.get("description", "")),
            "tactic_ids": sorted({tactic_ids[p["phase_name"]] for p in o.get("kill_chain_phases", [])
                                  if p.get("phase_name") in tactic_ids}),
        }
        if raw_id != tid:
            subs.append((raw_id, entry))
            # Parent level: a sub-technique stands in for a parent without an entry of its own.
            if subtechniques or tid in techniques:
                continue
        techniques[tid] = entry
    if subtechniques:
        for raw_id, entry in subs:
            parent = techniques.get(parent_id(raw_id))
            name = f"{parent['name']}: {entry['name']}" if parent else entry["name"]
            techniques[raw_id] = {**entry, "id": raw_id, "name": name}
    return techniques, tactics


def load_kb(cfg, label_space=None):
    """Enterprise techniques, plus Mobile and ICS if enabled.

    label_space restricts the techniques to a fixed vocabulary (closed-set mode).
    """
    subtechniques = getattr(cfg, "subtechniques", False)
    techniques, tactics = read_stix(cfg.enterprise_stix_path, subtechniques)
    for enabled, path in ((cfg.include_mobile, cfg.mobile_stix_path),
                          (cfg.include_ics, cfg.ics_stix_path)):
        if enabled:
            extra_techniques, extra_tactics = read_stix(path, subtechniques)
            for tid, entry in extra_techniques.items():
                techniques.setdefault(tid, entry)
            for ta, entry in extra_tactics.items():
                tactics.setdefault(ta, entry)
    if label_space is not None:
        techniques = {tid: v for tid, v in techniques.items() if tid in label_space}
    return {"techniques": techniques, "tactics": tactics}
