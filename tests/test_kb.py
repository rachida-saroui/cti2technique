import json

from cti2technique.config import PipelineConfig
from cti2technique.kb import fold_to_parents, load_kb


def _technique(tid, name, phase="execution", deprecated=False):
    return {"type": "attack-pattern", "name": name, "x_mitre_deprecated": deprecated,
            "description": f"Use [{name}](http://x) (Citation: MITRE).",
            "kill_chain_phases": [{"phase_name": phase}],
            "external_references": [{"source_name": "mitre-attack", "external_id": tid}]}


def _tactic(ta, shortname):
    return {"type": "x-mitre-tactic", "name": shortname.title(), "x_mitre_shortname": shortname,
            "description": "", "external_references": [{"source_name": "mitre-attack", "external_id": ta}]}


def test_kb_folds_sub_techniques_filters_deprecated_and_merges_domains(tmp_path):
    enterprise = {"objects": [_tactic("TA0002", "execution"),
                              _technique("T1059.001", "PowerShell"),
                              _technique("T1059", "Command and Scripting Interpreter"),
                              _technique("T1064", "Scripting", deprecated=True)]}
    mobile = {"objects": [_tactic("TA0041", "execution"),
                          _technique("T1623", "Command and Scripting Interpreter")]}
    (tmp_path / "ent.json").write_text(json.dumps(enterprise))
    (tmp_path / "mob.json").write_text(json.dumps(mobile))
    cfg = PipelineConfig(enterprise_stix_path=str(tmp_path / "ent.json"),
                         mobile_stix_path=str(tmp_path / "mob.json"))

    kb = load_kb(cfg)
    assert sorted(kb["techniques"]) == ["T1059"]
    assert kb["techniques"]["T1059"] == {"id": "T1059", "name": "Command and Scripting Interpreter",
                                         "desc": "Use Command and Scripting Interpreter .",
                                         "tactic_ids": ["TA0002"]}

    cfg.include_mobile = True
    kb = load_kb(cfg)
    assert kb["techniques"]["T1623"]["tactic_ids"] == ["TA0041"]
    assert sorted(load_kb(cfg, label_space={"T1623"})["techniques"]) == ["T1623"]


def test_kb_keeps_sub_techniques_as_their_own_entries_when_asked(tmp_path):
    enterprise = {"objects": [_tactic("TA0002", "execution"),
                              _technique("T1059.001", "PowerShell"),
                              _technique("T1059", "Command and Scripting Interpreter"),
                              _technique("T1204.002", "Malicious File")]}
    (tmp_path / "ent.json").write_text(json.dumps(enterprise))
    cfg = PipelineConfig(enterprise_stix_path=str(tmp_path / "ent.json"), subtechniques=True)

    kb = load_kb(cfg)
    assert sorted(kb["techniques"]) == ["T1059", "T1059.001", "T1204.002"]
    assert kb["techniques"]["T1059.001"]["name"] == "Command and Scripting Interpreter: PowerShell"
    assert kb["techniques"]["T1059.001"]["tactic_ids"] == ["TA0002"]
    # A sub-technique whose parent is missing keeps its own name.
    assert kb["techniques"]["T1204.002"]["name"] == "Malicious File"

    cfg.subtechniques = False
    assert sorted(load_kb(cfg)["techniques"]) == ["T1059", "T1204"]


def test_fold_to_parents():
    assert fold_to_parents({"d": ["T1059.001", "T1059", "T1105"]}) == {"d": ["T1059", "T1105"]}
