"""LLM judge for Full-Duplex-Bench Track A v3 (see README.md).

Four roles:
  slot_judge.judge_slot        free-text argument equivalence, called by rule_new_v2.same_args when FDB_LLM_JUDGE=1
  response_judge.judge_response spoken-reply faithfulness, a separate `response_passed` track
  sna_judge.judge_sna           restraint awareness on should-not-act items, a diagnostic aware/undetermined/lucky track
  floor_judge.judge_floor       A8 only: speech while the user paused mid-request, floor-keeping (hold) or jumping
                                ahead (preempt); the speech half of the A8 write gate, a diagnostic track until calibrated
"""
