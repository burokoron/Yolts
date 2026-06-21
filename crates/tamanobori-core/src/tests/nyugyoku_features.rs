use crate::*;

fn assert_nyugyoku_side_matches_stats(
    features: &NyugyokuFeatures,
    feature_side: PieceFeatureSide,
    stats: &NyugyokuStats,
) {
    let base = nyugyoku_feature_side_offset(feature_side);

    assert_eq!(
        features[nyugyoku_king_plane(feature_side)]
            .iter()
            .all(|&val| val),
        stats.king_in_enemy_camp
    );

    let pieces_short =
        NYUGYOKU_PIECES_THRESHOLD.saturating_sub(usize::from(stats.pieces_in_enemy_camp));
    for shortage in 0..NYUGYOKU_PIECES_SHORT_BINS {
        let plane = base + 1 + shortage;
        let expected = pieces_short == shortage;
        assert_eq!(
            features[plane].iter().all(|&val| val),
            expected,
            "pieces_short={pieces_short}, bin={shortage}"
        );
    }

    let points_short = usize::from(stats.points_short);
    for shortage in 0..NYUGYOKU_POINTS_SHORT_BINS {
        let plane = base + 1 + NYUGYOKU_PIECES_SHORT_BINS + shortage;
        let expected = points_short == shortage;
        assert_eq!(
            features[plane].iter().all(|&val| val),
            expected,
            "points_short={points_short}, bin={shortage}"
        );
    }
}

#[test]
fn nyugyoku_feature_contract_has_fixed_plane_layout() {
    assert_eq!(NYUGYOKU_PIECES_SHORT_BINS, 10);
    assert_eq!(NYUGYOKU_POINTS_SHORT_BINS, 20);
    assert_eq!(NYUGYOKU_FEATURE_PLANES_PER_SIDE, 31);
    assert_eq!(NYUGYOKU_FEATURE_PLANES, 62);

    assert_eq!(nyugyoku_king_plane(PieceFeatureSide::Own), 0);
    assert_eq!(
        nyugyoku_pieces_short_plane(PieceFeatureSide::Own, 0),
        Some(1)
    );
    assert_eq!(
        nyugyoku_pieces_short_plane(PieceFeatureSide::Own, 9),
        Some(10)
    );
    assert_eq!(nyugyoku_pieces_short_plane(PieceFeatureSide::Own, 10), None);
    assert_eq!(
        nyugyoku_points_short_plane(PieceFeatureSide::Own, 0),
        Some(11)
    );
    assert_eq!(
        nyugyoku_points_short_plane(PieceFeatureSide::Own, 19),
        Some(30)
    );
    assert_eq!(nyugyoku_points_short_plane(PieceFeatureSide::Own, 20), None);
    assert_eq!(nyugyoku_king_plane(PieceFeatureSide::Opponent), 31);
    assert_eq!(
        nyugyoku_points_short_plane(PieceFeatureSide::Opponent, 0),
        Some(42)
    );
}

#[test]
fn nyugyoku_feature_startpos_is_all_false() {
    let startpos = Position::startpos();
    let features = encode_nyugyoku_features(&startpos);

    assert!(features.iter().all(|plane| plane.iter().all(|&val| !val)));
}

#[test]
fn nyugyoku_feature_matches_stats_for_each_side() {
    let position = Position::from_sfen("4K4/1PPPPPPPP/3BG4/9/9/9/9/9/4k4 b 2R4P 1")
        .expect("black-declaration fixture is valid");
    let features = encode_nyugyoku_features(&position);
    let side_to_move = position.as_ref().side_to_move();

    assert_nyugyoku_side_matches_stats(
        &features,
        PieceFeatureSide::Own,
        &position.nyugyoku_stats(DeclarationRule::Point27, side_to_move),
    );
    assert_nyugyoku_side_matches_stats(
        &features,
        PieceFeatureSide::Opponent,
        &position.nyugyoku_stats(DeclarationRule::Point27, side_to_move.flip()),
    );
}

#[test]
fn nyugyoku_feature_uses_current_side_as_own_when_white_to_move() {
    let white = Position::from_sfen(
        "4+P1K2/6P+L+P/9/r+L3G2+b/ls3P3/5g3/3kn2br/1+l1+np2p+p/1s6s w P2gs2n10p 258",
    )
    .expect("white-declaration fixture is valid");
    let features = encode_nyugyoku_features(&white);

    assert_eq!(white.as_ref().side_to_move(), Color::White);
    assert_nyugyoku_side_matches_stats(
        &features,
        PieceFeatureSide::Own,
        &white.nyugyoku_stats(DeclarationRule::Point27, Color::White),
    );
    assert_nyugyoku_side_matches_stats(
        &features,
        PieceFeatureSide::Opponent,
        &white.nyugyoku_stats(DeclarationRule::Point27, Color::Black),
    );
}

#[test]
fn nyugyoku_feature_sets_shortage_bins_without_king_in_enemy_camp() {
    // 先手玉は自陣だが、敵陣三段に歩9枚が侵入している。
    let position = Position::from_sfen("PPPPPPPPP/9/9/9/9/9/9/9/4K4 b - 1")
        .expect("king-home-pieces-advanced fixture is valid");
    let stats = position.nyugyoku_stats(DeclarationRule::Point27, Color::Black);
    let features = encode_nyugyoku_features(&position);

    assert!(!stats.king_in_enemy_camp);
    assert_eq!(stats.pieces_in_enemy_camp, 9);
    assert!(features[0].iter().all(|&val| !val));
    assert!(features[2].iter().all(|&val| val));

    let points_short = usize::from(stats.points_short);
    assert!(points_short < NYUGYOKU_POINTS_SHORT_BINS);
    assert!(features[11 + points_short].iter().all(|&val| val));
}

#[test]
fn nyugyoku_feature_piece_shortage_boundaries() {
    let shortage_zero = Position::from_sfen("4K4/1PPPPPPPP/3BG4/9/9/9/9/9/4k4 b 2R4P 1")
        .expect("piece-shortage-zero fixture is valid");
    let shortage_zero_stats = shortage_zero.nyugyoku_stats(DeclarationRule::Point27, Color::Black);
    assert_eq!(shortage_zero_stats.pieces_in_enemy_camp, 10);
    let shortage_zero_features = encode_nyugyoku_features(&shortage_zero);
    assert!(shortage_zero_features[1].iter().all(|&val| val));
    for plane in &shortage_zero_features[2..=10] {
        assert!(plane.iter().all(|&val| !val));
    }

    let shortage_one = Position::from_sfen("4K4/1PPPPPPPP/3B5/9/9/9/9/9/4k4 b 2R5P 1")
        .expect("piece-shortage-one fixture is valid");
    let shortage_one_stats = shortage_one.nyugyoku_stats(DeclarationRule::Point27, Color::Black);
    assert_eq!(shortage_one_stats.pieces_in_enemy_camp, 9);
    let shortage_one_features = encode_nyugyoku_features(&shortage_one);
    assert!(shortage_one_features[2].iter().all(|&val| val));
    assert!(shortage_one_features[1].iter().all(|&val| !val));

    let shortage_at_limit = Position::from_sfen("4K4/9/9/9/9/9/9/9/4k4 b - 1")
        .expect("piece-shortage-at-limit fixture is valid");
    let shortage_at_limit_stats =
        shortage_at_limit.nyugyoku_stats(DeclarationRule::Point27, Color::Black);
    assert!(shortage_at_limit_stats.king_in_enemy_camp);
    assert_eq!(shortage_at_limit_stats.pieces_in_enemy_camp, 0);
    let shortage_at_limit_features = encode_nyugyoku_features(&shortage_at_limit);
    assert!(shortage_at_limit_features[0].iter().all(|&val| val));
    for plane in &shortage_at_limit_features[1..=10] {
        assert!(plane.iter().all(|&val| !val));
    }
}

#[test]
fn nyugyoku_feature_points_shortage_boundaries() {
    let points_zero = Position::from_sfen("4K4/1PPPPPPPP/3BG4/9/9/9/9/9/4k4 b 2R4P 1")
        .expect("points-shortage-zero fixture is valid");
    let points_zero_stats = points_zero.nyugyoku_stats(DeclarationRule::Point27, Color::Black);
    assert_eq!(points_zero_stats.points_short, 0);
    let points_zero_features = encode_nyugyoku_features(&points_zero);
    assert!(points_zero_features[11].iter().all(|&val| val));

    let points_one = Position::from_sfen("4K4/1PPPPPPPP/3BG4/9/9/9/9/9/4k4 b 2R2P 1")
        .expect("points-shortage-one fixture is valid");
    let points_one_stats = points_one.nyugyoku_stats(DeclarationRule::Point27, Color::Black);
    assert_eq!(points_one_stats.points_short, 2);
    let points_one_features = encode_nyugyoku_features(&points_one);
    assert!(points_one_features[13].iter().all(|&val| val));
    assert!(points_one_features[11].iter().all(|&val| !val));

    let points_at_limit = Position::from_sfen("4K4/9/9/9/9/9/9/9/4k4 b - 1")
        .expect("points-shortage-at-limit fixture is valid");
    let points_at_limit_stats =
        points_at_limit.nyugyoku_stats(DeclarationRule::Point27, Color::Black);
    assert!(usize::from(points_at_limit_stats.points_short) >= NYUGYOKU_POINTS_SHORT_BINS);
    let points_at_limit_features = encode_nyugyoku_features(&points_at_limit);
    for plane in &points_at_limit_features[11..=30] {
        assert!(plane.iter().all(|&val| !val));
    }
}

#[test]
fn nyugyoku_feature_reflects_csa27_side_specific_point_thresholds() {
    let black = Position::from_sfen("4K4/1PPPPPPPP/3BG4/9/9/9/9/9/4k4 b 2R2P 1")
        .expect("black-26-points fixture is valid");
    let white = Position::from_sfen(
        "4+P1K2/6P+L+P/9/r+L3G2+b/ls3P3/5g3/3kn2br/1+l1+np2p+p/1s6s w P2gs2n10p 258",
    )
    .expect("white-declaration fixture is valid");

    let black_stats = black.nyugyoku_stats(DeclarationRule::Point27, Color::Black);
    let white_stats = white.nyugyoku_stats(DeclarationRule::Point27, Color::White);

    assert_eq!(black_stats.point_threshold, 28);
    assert_eq!(white_stats.point_threshold, 27);
    assert_eq!(black_stats.declaration_points, 26);
    assert!(white_stats.declaration_points >= 27);
    assert_eq!(black_stats.points_short, 2);
    assert_eq!(white_stats.points_short, 0);

    // 同じ 27 点でも先手は不足 1、後手は不足 0 になる。
    assert_eq!(
        28_u16.saturating_sub(27),
        black_stats.point_threshold.saturating_sub(27)
    );
    assert_eq!(
        27_u16.saturating_sub(27),
        white_stats.point_threshold.saturating_sub(27)
    );

    let black_features = encode_nyugyoku_features(&black);
    assert!(black_features[13].iter().all(|&val| val));
    assert!(black_features[11].iter().all(|&val| !val));

    let white_features = encode_nyugyoku_features(&white);
    assert!(white_features[11].iter().all(|&val| val));
}
