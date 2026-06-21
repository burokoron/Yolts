use crate::*;

#[test]
fn piece_feature_contract_has_fixed_plane_order() {
    assert_eq!(PIECE_FEATURE_PLANES, 28);

    for (index, kind) in PieceKind::all().into_iter().enumerate() {
        assert_eq!(piece_feature_plane(PieceFeatureSide::Own, kind), index);
        assert_eq!(
            piece_feature_plane(PieceFeatureSide::Opponent, kind),
            PieceKind::NUM + index
        );
    }
}

#[test]
fn startpos_piece_features_are_one_hot_and_side_symmetric() {
    let black = Position::startpos();
    let white =
        Position::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 2")
            .expect("white startpos is valid");
    let black_features = encode_piece_placement_features(&black);
    let white_features = encode_piece_placement_features(&white);

    assert_eq!(black_features, white_features);
    assert_eq!(
        black_features
            .iter()
            .flatten()
            .filter(|&&occupied| occupied)
            .count(),
        40
    );
    for square_index in 0..BOARD_SQUARES {
        assert!(
            black_features
                .iter()
                .filter(|plane| plane[square_index])
                .count()
                <= 1
        );
    }

    let own_pawn = piece_feature_plane(PieceFeatureSide::Own, PieceKind::Pawn);
    let opponent_pawn = piece_feature_plane(PieceFeatureSide::Opponent, PieceKind::Pawn);
    assert!(black_features[own_pawn][6 * 9 + 6]);
    assert!(black_features[opponent_pawn][2 * 9 + 2]);
    assert!(!black_features[own_pawn][2 * 9 + 2]);
}

#[test]
fn promoted_pieces_use_dedicated_feature_planes() {
    let position = Position::from_sfen("4k4/9/9/5+r3/4+P4/9/9/9/4K4 b - 1")
        .expect("promoted-piece fixture is valid");
    let features = encode_piece_placement_features(&position);
    let center = 4 * 9 + 4;
    let opponent_rook_square = 3 * 9 + 3;

    assert!(features[piece_feature_plane(PieceFeatureSide::Own, PieceKind::ProPawn)][center]);
    assert!(!features[piece_feature_plane(PieceFeatureSide::Own, PieceKind::Pawn)][center]);
    assert!(
        features[piece_feature_plane(PieceFeatureSide::Opponent, PieceKind::ProRook)]
            [opponent_rook_square]
    );
    assert!(
        !features[piece_feature_plane(PieceFeatureSide::Opponent, PieceKind::Rook)]
            [opponent_rook_square]
    );
}
