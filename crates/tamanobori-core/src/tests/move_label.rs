use std::collections::HashSet;

use crate::*;

fn square(file: u8, rank: u8) -> Square {
    Square::new(file, rank).expect("test square is valid")
}

#[test]
fn move_label_parts_use_plane_major_order() {
    let label =
        move_label_from_parts(MoveLabelPlane::DropRook.index(), 80).expect("fixed parts are valid");
    let parts = move_label_parts(label).expect("fixed label is valid");
    assert_eq!(parts.plane, MoveLabelPlane::DropRook);
    assert_eq!(parts.to_square_current_view, square(9, 9));
    assert_eq!(label, MoveLabelPlane::DropRook.index() * 81 + 80);
}

#[test]
fn plane_square_index_is_rank_major() {
    let square = square(1, 2);

    assert_eq!(square.array_index(), 1);
    assert_eq!(crate::view::plane_square_index(square), 9);
}

#[test]
fn fixed_planes_cover_knight_promotion_and_drop_contracts() {
    for index in 0..MOVE_LABEL_PLANES {
        assert_eq!(
            MoveLabelPlane::from_index(index)
                .expect("fixed plane index is valid")
                .index(),
            index
        );
    }
    assert_eq!(
        MoveLabelPlane::from_index(MOVE_LABEL_PLANES),
        Err(MoveLabelError::PlaneOutOfRange {
            plane: MOVE_LABEL_PLANES
        })
    );

    let knight = Move::Normal {
        from: square(3, 3),
        to: square(4, 1),
        promote: true,
    };
    let knight_label = encode_move_label(knight, Color::Black).expect("knight move is encodable");
    assert_eq!(
        move_label_parts(knight_label)
            .expect("knight label is valid")
            .plane,
        MoveLabelPlane::PromoteUp2Left
    );

    let drop = Move::Drop {
        piece: Piece::new(PieceKind::Rook, Color::White),
        to: square(5, 5),
    };
    let drop_label = encode_move_label(drop, Color::White).expect("rook drop is encodable");
    assert_eq!(
        move_label_parts(drop_label)
            .expect("drop label is valid")
            .plane,
        MoveLabelPlane::DropRook
    );
}

#[test]
fn current_side_move_labels_are_symmetric() {
    let black = Move::Normal {
        from: square(7, 7),
        to: square(7, 6),
        promote: false,
    };
    let white = Move::Normal {
        from: square(3, 3),
        to: square(3, 4),
        promote: false,
    };
    assert_eq!(
        encode_move_label(black, Color::Black),
        encode_move_label(white, Color::White)
    );
}

#[test]
fn legal_moves_have_unique_round_trip_labels() {
    for position in [
        Position::startpos(),
        Position::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 2")
            .expect("white startpos is valid"),
        Position::from_sfen(
            "4+P1K2/6P+L+P/9/r+L3G2+b/ls3P3/5g3/3kn2br/1+l1+np2p+p/1s6s w P2gs2n10p 258",
        )
        .expect("complex middle-game fixture is valid"),
    ] {
        let moves = position.as_ref().legal_moves();
        let encoded = encode_legal_moves(&position).expect("Yasai legal moves are encodable");
        assert_eq!(moves.len(), encoded.len());

        let mut labels = HashSet::new();
        for (value, label) in moves.into_iter().zip(encoded) {
            assert!(labels.insert(label));
            assert_eq!(decode_move_label(label, &position), Ok(value));
        }
    }
}
#[test]
fn legal_move_mask_matches_encoded_legal_moves() {
    for position in [
        Position::startpos(),
        Position::from_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 2")
            .expect("white startpos is valid"),
        Position::from_sfen(
            "ln1g1g1nl/1ks3r2/1pp1ppbpp/p2p2p2/9/P1PP2P2/1P2PP1PP/1B1K2R2/LNSG1GSNL b Pp 31",
        )
        .expect("complex middle-game fixture is valid"),
    ] {
        let labels = encode_legal_moves(&position).expect("Yasai legal moves are encodable");
        let mask = make_legal_move_mask(&position).expect("legal mask is constructible");

        assert_eq!(
            mask.iter().filter(|&&is_legal| is_legal).count(),
            labels.len()
        );
        for label in labels {
            assert!(mask[label]);
        }
        assert!(mask.iter().any(|&is_legal| !is_legal));
    }
}
