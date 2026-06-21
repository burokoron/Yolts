use crate::*;

fn assert_contiguous_feature_regions(total: usize, regions: &[(usize, usize)]) {
    let mut expected_offset = 0;
    for &(offset, size) in regions {
        assert_eq!(
            offset, expected_offset,
            "feature region gap or overlap at offset {offset}"
        );
        expected_offset += size;
    }
    assert_eq!(expected_offset, total);
}

#[test]
fn input_feature_plane_counts_match_dlshogi_split() {
    assert_eq!(PIECE_FEATURE_PLANES, 28);
    assert_eq!(ATTACK_FEATURE_PLANES, 34);
    assert_eq!(FEATURES1_NUM, PIECE_FEATURE_PLANES + ATTACK_FEATURE_PLANES);
    assert_eq!(FEATURES1_NUM, 62);

    assert_eq!(HAND_FEATURE_PLANES, 56);
    assert_eq!(CHECK_FEATURE_PLANES, 1);
    assert_eq!(NYUGYOKU_FEATURE_PLANES, 62);
    assert_eq!(
        FEATURES2_NUM,
        HAND_FEATURE_PLANES + CHECK_FEATURE_PLANES + NYUGYOKU_FEATURE_PLANES
    );
    assert_eq!(FEATURES2_NUM, 119);
}

#[test]
fn features1_contract_matches_dlshogi_side_major_order() {
    // 二入力構造と side-major 配置は dlshogi に合わせるが、駒種順は shogi_core を正本とする。
    // 駒配置と駒種別利きで同じ PieceKind 順を使うことを固定する。
    assert_eq!(FEATURES1_PLANES_PER_SIDE, 31);
    assert_eq!(
        FEATURES1_PLANES_PER_SIDE,
        PieceKind::NUM + PieceKind::NUM + 3
    );
    assert_eq!(FEATURES1_NUM, FEATURES1_PLANES_PER_SIDE * 2);

    for (index, kind) in PieceKind::all().into_iter().enumerate() {
        assert_eq!(features1_piece_plane(PieceFeatureSide::Own, kind), index);
        assert_eq!(
            features1_attack_piece_plane(PieceFeatureSide::Own, kind),
            PieceKind::NUM + index
        );
        assert_eq!(
            features1_piece_plane(PieceFeatureSide::Opponent, kind),
            FEATURES1_OPPONENT_OFFSET + index
        );
        assert_eq!(
            features1_attack_piece_plane(PieceFeatureSide::Opponent, kind),
            FEATURES1_OPPONENT_OFFSET + PieceKind::NUM + index
        );
    }
    assert_eq!(
        features1_attack_count_plane(PieceFeatureSide::Own, 1),
        Some(28)
    );
    assert_eq!(
        features1_attack_count_plane(PieceFeatureSide::Own, 3),
        Some(30)
    );
    assert_eq!(
        features1_attack_count_plane(PieceFeatureSide::Opponent, 3),
        Some(FEATURES1_NUM - 1)
    );
}

#[test]
fn input_feature_offsets_are_contiguous_without_gaps() {
    assert_contiguous_feature_regions(
        FEATURES1_NUM,
        &[
            (FEATURES1_OWN_OFFSET, FEATURES1_PLANES_PER_SIDE),
            (FEATURES1_OPPONENT_OFFSET, FEATURES1_PLANES_PER_SIDE),
        ],
    );
    assert_contiguous_feature_regions(
        FEATURES2_NUM,
        &[
            (FEATURES2_HAND_OFFSET, HAND_FEATURE_PLANES),
            (FEATURES2_CHECK_OFFSET, CHECK_FEATURE_PLANES),
            (FEATURES2_NYUGYOKU_OFFSET, NYUGYOKU_FEATURE_PLANES),
        ],
    );
}

fn assert_input_features1_matches_individual_encoders(position: &Position) {
    let input = encode_input_features(position);
    let piece = encode_piece_placement_features(position);
    let attack = encode_attack_features(position);

    for side in [PieceFeatureSide::Own, PieceFeatureSide::Opponent] {
        for kind in PieceKind::all() {
            assert_eq!(
                input.features1[features1_piece_plane(side, kind)],
                piece[piece_feature_plane(side, kind)]
            );
            assert_eq!(
                input.features1[features1_attack_piece_plane(side, kind)],
                attack[attack_feature_plane(side, kind)]
            );
        }
        for threshold in 1..=3 {
            let dst = features1_attack_count_plane(side, threshold).expect("threshold is valid");
            let src = attack_count_feature_plane(side, threshold).expect("threshold is valid");
            assert_eq!(input.features1[dst], attack[src]);
        }
    }
}

fn assert_input_features2_matches_individual_encoders(position: &Position) {
    let input = encode_input_features(position);
    assert_eq!(
        input.features2[FEATURES2_HAND_OFFSET..FEATURES2_CHECK_OFFSET],
        encode_hand_features(position)[..]
    );
    assert_eq!(
        input.features2[FEATURES2_CHECK_OFFSET..FEATURES2_NYUGYOKU_OFFSET],
        encode_check_features(position)[..]
    );
    assert_eq!(
        input.features2[FEATURES2_NYUGYOKU_OFFSET..FEATURES2_NUM],
        encode_nyugyoku_features(position)[..]
    );
}

#[test]
fn input_features_match_individual_encoders() {
    let check_position =
        Position::from_sfen("k3r4/9/9/9/9/9/9/9/4K4 b - 1").expect("check fixture is valid");
    assert_input_features1_matches_individual_encoders(&check_position);
    assert_input_features2_matches_individual_encoders(&check_position);

    let hand_position = Position::from_sfen("4k4/9/9/9/9/9/9/9/4K4 b 3P4N5G1B8p1n4s2b3r 1")
        .expect("hand fixture is valid");
    assert_input_features1_matches_individual_encoders(&hand_position);
    assert_input_features2_matches_individual_encoders(&hand_position);
}

#[test]
fn input_features_preserve_current_side_view_for_white_to_move() {
    let black = Position::startpos();
    let white =
        Position::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 2")
            .expect("white startpos is valid");

    assert_eq!(encode_input_features(&black), encode_input_features(&white));
}
