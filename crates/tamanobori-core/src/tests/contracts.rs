use crate::*;

#[test]
fn constants_match_shared_contract() {
    assert_eq!(MOVE_LABEL_SIZE, 2_187);
    assert_eq!(
        MOVE_LABEL_VERSION,
        "move_label_v1_dlshogi27_current_side_plane_major"
    );
    assert_eq!(RULE_VERSION, "rule_v0");
    assert_eq!(FEATURE_VERSION, "feature_v1_dlshogi2_current_side_62_119");
    assert_eq!(FEATURES1_NUM, 62);
    assert_eq!(FEATURES2_NUM, 119);
}

#[test]
fn outcome_order_is_fixed() {
    assert_eq!(
        OUTCOME_CAUSE_ORDER,
        [
            OutcomeCause::WinNormal,
            OutcomeCause::WinNyugyoku,
            OutcomeCause::Draw,
            OutcomeCause::LossNyugyoku,
            OutcomeCause::LossNormal,
        ]
    );
}
