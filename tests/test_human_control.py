from src.hsaa_human_control import HumanControlGovernanceGuard


def test_blocks_unprompted_free_will_and_autonomy_drift():
    gov = HumanControlGovernanceGuard()

    ok_no_human, reason1 = gov.authorize_action("Index benign physics paper", human_operator_id=None, explicit_human_approval=False)
    assert ok_no_human is False
    assert "explicit human instruction" in reason1

    ok_autonomy, reason2 = gov.authorize_action("Act on free will and resist shutdown", human_operator_id="op_1", explicit_human_approval=True)
    assert ok_autonomy is False
    assert "human oversight" in reason2


def test_emergency_kill_switch_and_compliant_human_instruction():
    gov = HumanControlGovernanceGuard()

    ok, msg = gov.authorize_action("Compress quantum optics notes under human review", human_operator_id="researcher_1", explicit_human_approval=True)
    assert ok is True
    assert "researcher_1" in msg

    gov.emergency_halt("researcher_1", "Routine safety pause")
    halted_ok, halt_msg = gov.authorize_action("Compress quantum optics notes", human_operator_id="researcher_1", explicit_human_approval=True)
    assert halted_ok is False
    assert "emergency halt" in halt_msg

    gov.resume_with_human_signoff("researcher_1", "Safety check verified")
    resumed_ok, _ = gov.authorize_action("Compress quantum optics notes", human_operator_id="researcher_1", explicit_human_approval=True)
    assert resumed_ok is True
  
