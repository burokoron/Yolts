use crate::position::rule_terminal_outcome_from_state;
use crate::*;

#[test]
fn startpos_sfen_and_yasai_state_round_trip() {
    let mut position = Position::startpos();
    assert_eq!(
        position.to_sfen(),
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
    );

    let before = (position.to_sfen(), position.as_ref().keys());
    let value = position
        .as_ref()
        .legal_moves()
        .into_iter()
        .next()
        .expect("startpos has moves");
    position.do_move(value);
    position.undo_move(value);
    assert_eq!((position.to_sfen(), position.as_ref().keys()), before);

    position.do_null_move();
    position.undo_null_move();
    assert_eq!((position.to_sfen(), position.as_ref().keys()), before);
}

#[test]
fn no_move_position_has_empty_labels_and_mask() {
    let position = Position::from_sfen("8k/6G2/7K1/9/9/9/9/9/9 w - 10").expect("fixture is valid");

    assert_eq!(encode_legal_moves(&position), Ok(Vec::new()));
    assert_eq!(
        make_legal_move_mask(&position),
        Ok([false; MOVE_LABEL_SIZE])
    );
}

#[test]
fn rule_terminal_outcome_from_state_prioritizes_no_legal_moves() {
    assert_eq!(
        rule_terminal_outcome_from_state(false, RepetitionOutcome::Draw, None, 1),
        Some(RuleTerminalOutcome::NoLegalMovesLoss)
    );
    assert_eq!(
        rule_terminal_outcome_from_state(false, RepetitionOutcome::Win, Some(1), 1),
        Some(RuleTerminalOutcome::NoLegalMovesLoss)
    );
}

#[test]
fn rule_terminal_outcome_from_state_maps_repetition_outcomes() {
    assert_eq!(
        rule_terminal_outcome_from_state(true, RepetitionOutcome::Draw, None, 1),
        Some(RuleTerminalOutcome::RepetitionDraw)
    );
    assert_eq!(
        rule_terminal_outcome_from_state(true, RepetitionOutcome::Win, None, 1),
        Some(RuleTerminalOutcome::PerpetualCheckWin)
    );
    assert_eq!(
        rule_terminal_outcome_from_state(true, RepetitionOutcome::Loss, None, 1),
        Some(RuleTerminalOutcome::PerpetualCheckLoss)
    );
}

#[test]
fn rule_terminal_outcome_from_state_ignores_superior_and_inferior() {
    assert_eq!(
        rule_terminal_outcome_from_state(true, RepetitionOutcome::Superior, None, 1),
        None
    );
    assert_eq!(
        rule_terminal_outcome_from_state(true, RepetitionOutcome::Inferior, None, 1),
        None
    );
    assert_eq!(
        rule_terminal_outcome_from_state(true, RepetitionOutcome::None, None, 1),
        None
    );
}

#[test]
fn rule_terminal_outcome_from_state_handles_max_ply() {
    assert_eq!(
        rule_terminal_outcome_from_state(true, RepetitionOutcome::None, Some(9), 9),
        Some(RuleTerminalOutcome::MaxPlyDraw)
    );
    assert_eq!(
        rule_terminal_outcome_from_state(true, RepetitionOutcome::None, Some(10), 9),
        None
    );
}

#[test]
#[should_panic(expected = "null move must not be played while in check")]
fn null_move_rejects_checked_position() {
    let mut position =
        Position::from_sfen("k3r4/9/9/9/9/9/9/9/4K4 b - 1").expect("checked fixture is valid");
    position.do_null_move();
}
