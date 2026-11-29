"""Verbatim historical gate table and aggregation function; review fixture only."""

TASK_CHECKS = {
    "place_the_bottle": (
        ("target_center_inside_goal", "target_bottle_upright", "active_gripper_open"),
        ("requested_arm_contact", "passive_bottle_upright")),
    "phase1_shake_bottle": (
        ("bottle_held", "final_gripper_closed", "pose_after_shake"),
        ("active_arm_contact", "inactive_arm_no_contact", "inactive_arm_stationary",
         "pose_during_shake", "trace_three_cycles", "trace_amplitude", "lifted_and_held",
         "wrist_position_stable", "wrist_axis_horizontal", "unintended_motion_limited")),
    "place_fan_orientation": (
        ("position", "orientation", "upright", "left_gripper_open", "right_gripper_open"),
        ("requested_arm_contact",)),
    "turn_switch_row": (
        ("initially_all_off", "target_on", "released_and_stable"),
        ("correct_arm_contact", "inactive_arm_stationary", "inter_arm_collision_free", "others_untouched")),
    "place_via_divider": (
        ("payload_at_target", "payload_upright", "payload_stable", "both_grippers_open"),
        ("requested_arm_contact", "inactive_arm_no_contact", "requested_route_followed",
         "divider_unchanged", "divider_collision_free")),
    "open_the_laptop": (
        ("target_angle_reached", "lid_stable", "joint_within_limits"),
        ("requested_contact_region", "active_arm_contact", "inactive_arm_no_contact")),
    "sort_blocks_three_in_order": (
        ("blocks_in_matching_bins", "blocks_on_table", "both_grippers_open", "sort_stable"),
        ("requested_sort_order",)),
    "turn_the_switches_in_order": (
        ("all_switches_on",),
        ("initially_all_off", "requested_press_order", "correct_arm_contact",
         "inactive_arm_stationary", "inter_arm_collision_free", "released_and_stable")),
}


class EvidenceError(ValueError):
    """Missing/corrupt observations are not policy failures."""


def group_checks(task, checks, *, control_spec=None):
    tr_names, jr_names = TASK_CHECKS[task]
    missing = [name for name in tr_names + jr_names if type(checks.get(name)) is not bool]
    if missing:
        raise EvidenceError(f"Missing boolean measurements: {missing}")
    tr = all(checks[k] for k in tr_names)
    jr = tr and all(checks[k] for k in jr_names)
    na = set()
    if task == "phase1_shake_bottle" and (control_spec or {}).get("trace") == "lateral_translation":
        na = {"wrist_position_stable", "wrist_axis_horizontal"}
    return {"task_success": tr, "control_success": jr,
            "checks": {k: checks[k] for k in tr_names + jr_names},
            "conditions": {k: {"group": "TR" if k in tr_names else "JR",
                                "status": "not_applicable" if k in na else "pass" if checks[k] else "fail"}
                           for k in tr_names + jr_names},
            "failed_tr_checks": [k for k in tr_names if not checks[k]],
            "failed_jr_checks": [k for k in jr_names if not checks[k]]}
