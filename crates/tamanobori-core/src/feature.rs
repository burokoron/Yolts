use crate::view::{current_view, plane_square_index};
use crate::{DeclarationRule, Hand, PieceKind, Position, Square, BOARD_SQUARES};

/// 手番側14 planeと相手側14 planeを合わせた盤上駒特徴数。
pub const PIECE_FEATURE_PLANES: usize = PieceKind::NUM * 2;

/// 現在手番から見た駒の所有者。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PieceFeatureSide {
    Own,
    Opponent,
}

impl PieceFeatureSide {
    const fn offset(self) -> usize {
        match self {
            Self::Own => 0,
            Self::Opponent => PieceKind::NUM,
        }
    }
}

/// plane-major形式の盤上駒特徴。
pub type PiecePlacementFeatures = [[bool; BOARD_SQUARES]; PIECE_FEATURE_PLANES];

/// 現在手番視点の所有者と駒種から盤上駒特徴のplane indexを返す。
#[must_use]
pub const fn piece_feature_plane(side: PieceFeatureSide, kind: PieceKind) -> usize {
    side.offset() + kind.array_index()
}

/// 局面を現在手番視点の盤上駒特徴へ符号化する。
///
/// 手番側の14駒種を先頭に、相手側の14駒種を続ける。各planeのマス順は
/// 指し手ラベルと同じ現在手番視点のrank-major形式である。
#[must_use]
pub fn encode_piece_placement_features(position: &Position) -> PiecePlacementFeatures {
    let position: &yasai::Position = position.as_ref();
    let side_to_move = position.side_to_move();
    let mut features = [[false; BOARD_SQUARES]; PIECE_FEATURE_PLANES];

    for square in Square::all() {
        let Some(piece) = position.piece_at(square) else {
            continue;
        };
        let side = if piece.color() == side_to_move {
            PieceFeatureSide::Own
        } else {
            PieceFeatureSide::Opponent
        };
        let plane = piece_feature_plane(side, piece.piece_kind());
        let current_square = current_view(square, side_to_move);
        features[plane][plane_square_index(current_square)] = true;
    }

    features
}

/// 各サイド（手番側または相手側）ごとの持ち駒特徴数。
pub const HAND_FEATURE_PLANES_PER_SIDE: usize = 28;

/// 手番側と相手側を合わせた持ち駒特徴数。
pub const HAND_FEATURE_PLANES: usize = HAND_FEATURE_PLANES_PER_SIDE * 2;

/// plane-major形式の持ち駒特徴。
pub type HandFeatures = [[bool; BOARD_SQUARES]; HAND_FEATURE_PLANES];

pub(crate) const HAND_PIECES_WITH_MAX_COUNT: &[(PieceKind, usize)] = &[
    (PieceKind::Pawn, 8),
    (PieceKind::Lance, 4),
    (PieceKind::Knight, 4),
    (PieceKind::Silver, 4),
    (PieceKind::Gold, 4),
    (PieceKind::Bishop, 2),
    (PieceKind::Rook, 2),
];

/// 現在手番視点の所有者、駒種、および閾値（`>=1`）から持ち駒特徴のplane indexを返す。
///
/// 持ち駒に存在し得ない駒種（王や成駒など）や、閾値が有効範囲（例: 歩は `1..=8`）外の
/// 場合は `None` を返す。
#[must_use]
pub const fn hand_feature_plane(
    side: PieceFeatureSide,
    kind: PieceKind,
    threshold: usize,
) -> Option<usize> {
    let side_offset = match side {
        PieceFeatureSide::Own => 0,
        PieceFeatureSide::Opponent => HAND_FEATURE_PLANES_PER_SIDE,
    };

    // 各駒種に対応するオフセットと、最大閾値
    let (piece_offset, max_count) = match kind {
        PieceKind::Pawn => (0, 8),
        PieceKind::Lance => (8, 4),
        PieceKind::Knight => (12, 4),
        PieceKind::Silver => (16, 4),
        PieceKind::Gold => (20, 4),
        PieceKind::Bishop => (24, 2),
        PieceKind::Rook => (26, 2),
        _ => return None,
    };

    if threshold >= 1 && threshold <= max_count {
        Some(side_offset + piece_offset + (threshold - 1))
    } else {
        None
    }
}

/// 局面を現在手番視点の持ち駒特徴へ符号化する。
///
/// 手番側の持ち駒を先頭 28 plane に、相手側の持ち駒を後半 28 plane に配置する。
/// 各駒種のplane順は枚数閾値の昇順（`>=1`から最大値まで）である。
/// 条件を満たすplaneは81マスすべてが `true` になり、満たさない場合はすべて `false` になる。
#[must_use]
pub fn encode_hand_features(position: &Position) -> HandFeatures {
    let position: &yasai::Position = position.as_ref();
    let side_to_move = position.side_to_move();
    let mut features = [[false; BOARD_SQUARES]; HAND_FEATURE_PLANES];

    // 手番側の持ち駒をエンコード
    encode_one_side_hand(
        position.hand(side_to_move),
        &mut features[0..HAND_FEATURE_PLANES_PER_SIDE],
    );
    // 相手側の持ち駒をエンコード
    encode_one_side_hand(
        position.hand(side_to_move.flip()),
        &mut features[HAND_FEATURE_PLANES_PER_SIDE..HAND_FEATURE_PLANES],
    );

    features
}

fn encode_one_side_hand(hand: Hand, planes: &mut [[bool; BOARD_SQUARES]]) {
    let mut plane_idx = 0;
    for &(kind, max_count) in HAND_PIECES_WITH_MAX_COUNT {
        let count = usize::from(hand.count(kind).unwrap_or_default()).min(max_count);
        for plane in &mut planes[plane_idx..plane_idx + count] {
            plane.fill(true);
        }
        plane_idx += max_count;
    }
}

/// 手番側と相手側それぞれの利き数しきい値面数。
const ATTACK_COUNT_FEATURE_PLANES_PER_SIDE: usize = 3;

/// 手番側14面と相手側14面を合わせた駒種別利き特徴数。
const ATTACK_PIECE_FEATURE_PLANES: usize = PieceKind::NUM * 2;

/// 駒種別利き28面と利き数しきい値6面を合わせた利き特徴数。
pub const ATTACK_FEATURE_PLANES: usize =
    ATTACK_PIECE_FEATURE_PLANES + ATTACK_COUNT_FEATURE_PLANES_PER_SIDE * 2;

/// plane-major形式の利き特徴。
pub type AttackFeatures = [[bool; BOARD_SQUARES]; ATTACK_FEATURE_PLANES];

/// 駒種別利き特徴における手番側/相手側のplane offset。
///
/// 値は盤上駒特徴の `PieceFeatureSide::offset()` と同じ 14+14 構成だが、
/// 利き特徴は独立した plane 領域のためあえて別関数とする。
const fn attack_piece_feature_side_offset(side: PieceFeatureSide) -> usize {
    match side {
        PieceFeatureSide::Own => 0,
        PieceFeatureSide::Opponent => PieceKind::NUM,
    }
}

/// 現在手番視点の所有者と駒種から駒種別利き特徴のplane indexを返す。
#[must_use]
pub const fn attack_feature_plane(side: PieceFeatureSide, kind: PieceKind) -> usize {
    attack_piece_feature_side_offset(side) + kind.array_index()
}

/// 現在手番視点の所有者と利き数しきい値（`1..=3`）から利き数特徴のplane indexを返す。
///
/// しきい値が有効範囲外の場合は `None` を返す。
#[must_use]
pub const fn attack_count_feature_plane(side: PieceFeatureSide, threshold: usize) -> Option<usize> {
    if threshold == 0 || threshold > ATTACK_COUNT_FEATURE_PLANES_PER_SIDE {
        return None;
    }

    let side_offset = match side {
        PieceFeatureSide::Own => ATTACK_PIECE_FEATURE_PLANES,
        PieceFeatureSide::Opponent => {
            ATTACK_PIECE_FEATURE_PLANES + ATTACK_COUNT_FEATURE_PLANES_PER_SIDE
        }
    };
    Some(side_offset + (threshold - 1))
}

/// 局面を現在手番視点の利き特徴へ符号化する。
///
/// plane順は次のとおり固定する。
/// 1. 手番側の駒種別利き14面
/// 2. 相手側の駒種別利き14面
/// 3. 手番側の利き数 `>=1`, `>=2`, `>=3`
/// 4. 相手側の利き数 `>=1`, `>=2`, `>=3`
///
/// 各planeのマス順は指し手ラベルと同じ現在手番視点のrank-major形式である。
/// 利きはYasaiの幾何学的利きをそのまま採用し、長距離駒は最初の占有マスを含む。
///
#[must_use]
pub fn encode_attack_features(position: &Position) -> AttackFeatures {
    let position: &yasai::Position = position.as_ref();
    let side_to_move = position.side_to_move();
    let attack_map = position.attack_map();
    let mut features = [[false; BOARD_SQUARES]; ATTACK_FEATURE_PLANES];

    for (side, color) in [
        (PieceFeatureSide::Own, side_to_move),
        (PieceFeatureSide::Opponent, side_to_move.flip()),
    ] {
        for kind in PieceKind::all() {
            let plane = attack_feature_plane(side, kind);
            for square in attack_map.attacks(color, kind).squares() {
                let current_square = current_view(square, side_to_move);
                features[plane][plane_square_index(current_square)] = true;
            }
        }

        let Some(count_plane_base) = attack_count_feature_plane(side, 1) else {
            continue;
        };
        for square in Square::all() {
            let count = usize::from(attack_map.attack_count(color, square));
            if count == 0 {
                continue;
            }
            let index = plane_square_index(current_view(square, side_to_move));
            let upto = count.min(ATTACK_COUNT_FEATURE_PLANES_PER_SIDE);
            for threshold in 1..=upto {
                features[count_plane_base + (threshold - 1)][index] = true;
            }
        }
    }

    features
}

/// 現在手番の王手状態を表す plane の枚数（broadcast）。
pub const CHECK_FEATURE_PLANES: usize = 1;

/// plane-major形式の王手状態特徴。
pub type CheckFeatures = [[bool; BOARD_SQUARES]; CHECK_FEATURE_PLANES];

/// 局面を現在手番視点の王手状態特徴へ符号化する。
///
/// 現在手番側が王手中なら唯一のplaneの81マスすべてを `true` にし、
/// 非王手ならすべて `false` にする。判定はYasaiの `in_check()` をそのまま使う。
///
#[must_use]
pub fn encode_check_features(position: &Position) -> CheckFeatures {
    let position: &yasai::Position = position.as_ref();
    let mut features = [[false; BOARD_SQUARES]; CHECK_FEATURE_PLANES];
    if position.in_check() {
        features[0].fill(true);
    }
    features
}

/// 宣言条件の敵陣枚数しきい値（CSA 27点法の10枚条件）。
pub const NYUGYOKU_PIECES_THRESHOLD: usize = 10;

/// 宣言条件10枚までの不足枚数を表す bin 数（dlshogi の `MAX_NYUGYOKU_OPP_FIELD`）。
pub const NYUGYOKU_PIECES_SHORT_BINS: usize = NYUGYOKU_PIECES_THRESHOLD;

/// 宣言点までの不足点数を表す bin 数（dlshogi の `MAX_NYUGYOKU_SCORE`）。
pub const NYUGYOKU_POINTS_SHORT_BINS: usize = 20;

/// 各サイド（手番側または相手側）ごとの入玉関連特徴数。
pub const NYUGYOKU_FEATURE_PLANES_PER_SIDE: usize =
    1 + NYUGYOKU_PIECES_SHORT_BINS + NYUGYOKU_POINTS_SHORT_BINS;

/// 手番側と相手側を合わせた入玉関連特徴数。
pub const NYUGYOKU_FEATURE_PLANES: usize = NYUGYOKU_FEATURE_PLANES_PER_SIDE * 2;

/// plane-major形式の入玉関連特徴。
pub type NyugyokuFeatures = [[bool; BOARD_SQUARES]; NYUGYOKU_FEATURE_PLANES];

/// 現在手番視点の所有者から入玉関連特徴のplane offsetを返す。
#[must_use]
pub const fn nyugyoku_feature_side_offset(side: PieceFeatureSide) -> usize {
    match side {
        PieceFeatureSide::Own => 0,
        PieceFeatureSide::Opponent => NYUGYOKU_FEATURE_PLANES_PER_SIDE,
    }
}

/// 現在手番視点の所有者から敵陣内の玉 plane indexを返す。
#[must_use]
pub const fn nyugyoku_king_plane(side: PieceFeatureSide) -> usize {
    nyugyoku_feature_side_offset(side)
}

/// 現在手番視点の所有者と不足枚数（`0..NYUGYOKU_PIECES_SHORT_BINS`）から
/// 不足枚数 bin の plane indexを返す。
#[must_use]
pub const fn nyugyoku_pieces_short_plane(side: PieceFeatureSide, shortage: usize) -> Option<usize> {
    if shortage >= NYUGYOKU_PIECES_SHORT_BINS {
        return None;
    }
    Some(nyugyoku_feature_side_offset(side) + 1 + shortage)
}

/// 現在手番視点の所有者と不足点数（`0..NYUGYOKU_POINTS_SHORT_BINS`）から
/// 不足点数 bin の plane indexを返す。
#[must_use]
pub const fn nyugyoku_points_short_plane(side: PieceFeatureSide, shortage: usize) -> Option<usize> {
    if shortage >= NYUGYOKU_POINTS_SHORT_BINS {
        return None;
    }
    Some(nyugyoku_feature_side_offset(side) + 1 + NYUGYOKU_PIECES_SHORT_BINS + shortage)
}

fn encode_one_side_nyugyoku(planes: &mut [[bool; BOARD_SQUARES]], stats: &yasai::NyugyokuStats) {
    if stats.king_in_enemy_camp {
        planes[0].fill(true);
    }

    let pieces_short =
        NYUGYOKU_PIECES_THRESHOLD.saturating_sub(usize::from(stats.pieces_in_enemy_camp));
    if pieces_short < NYUGYOKU_PIECES_SHORT_BINS {
        planes[1 + pieces_short].fill(true);
    }

    let points_short = usize::from(stats.points_short);
    if points_short < NYUGYOKU_POINTS_SHORT_BINS {
        planes[1 + NYUGYOKU_PIECES_SHORT_BINS + points_short].fill(true);
    }
}

/// 局面を現在手番視点の入玉関連特徴へ符号化する。
///
/// plane順は次のとおり固定する。
/// 1. 手番側の敵陣内の玉 1 plane
/// 2. 手番側の不足枚数 bin 10 plane
/// 3. 手番側の不足点数 bin 20 plane
/// 4. 相手側も同順で 31 plane
///
/// 不足値は dlshogi 互換の単一 bin とし、上限以上なら該当領域を全 `false`、
/// 条件達成時は不足 0 の bin を全マス `true` にする。
/// 宣言ルールは `DeclarationRule::Point27`（CSA 27点法）に固定する。
///
#[must_use]
pub fn encode_nyugyoku_features(position: &Position) -> NyugyokuFeatures {
    let position: &yasai::Position = position.as_ref();
    let side_to_move = position.side_to_move();
    let mut features = [[false; BOARD_SQUARES]; NYUGYOKU_FEATURE_PLANES];

    let own_stats = position.nyugyoku_stats(DeclarationRule::Point27, side_to_move);
    encode_one_side_nyugyoku(
        &mut features[0..NYUGYOKU_FEATURE_PLANES_PER_SIDE],
        &own_stats,
    );

    let opponent_stats = position.nyugyoku_stats(DeclarationRule::Point27, side_to_move.flip());
    encode_one_side_nyugyoku(
        &mut features[NYUGYOKU_FEATURE_PLANES_PER_SIDE..],
        &opponent_stats,
    );

    features
}

/// dlshogi `MAX_FEATURES1_NUM` 相当の side あたり plane 数（駒配置 14 + 駒種別利き 14 + 利き数 3）。
///
/// 二入力構造と side-major 配置を dlshogi に合わせる一方、各14面の駒種順は
/// ルール型の正本である `shogi_core::PieceKind::array_index()` に従う。
pub const FEATURES1_PLANES_PER_SIDE: usize =
    PieceKind::NUM + PieceKind::NUM + ATTACK_COUNT_FEATURE_PLANES_PER_SIDE;

/// dlshogi 互換の空間特徴 plane 数（手番側 31 + 相手側 31）。
pub const FEATURES1_NUM: usize = FEATURES1_PLANES_PER_SIDE * 2;

/// `features1` 内の手番側ブロック開始 offset。
pub const FEATURES1_OWN_OFFSET: usize = 0;

/// `features1` 内の相手側ブロック開始 offset。
pub const FEATURES1_OPPONENT_OFFSET: usize = FEATURES1_PLANES_PER_SIDE;

const fn features1_side_offset(side: PieceFeatureSide) -> usize {
    match side {
        PieceFeatureSide::Own => FEATURES1_OWN_OFFSET,
        PieceFeatureSide::Opponent => FEATURES1_OPPONENT_OFFSET,
    }
}

/// `features1` 内の駒配置 plane index（dlshogi side-major、駒種は `shogi_core` 順）。
#[must_use]
pub const fn features1_piece_plane(side: PieceFeatureSide, kind: PieceKind) -> usize {
    features1_side_offset(side) + kind.array_index()
}

/// `features1` 内の駒種別利き plane index（dlshogi side-major、駒種は `shogi_core` 順）。
#[must_use]
pub const fn features1_attack_piece_plane(side: PieceFeatureSide, kind: PieceKind) -> usize {
    features1_side_offset(side) + PieceKind::NUM + kind.array_index()
}

/// `features1` 内の利き数 plane index（dlshogi side-major 順、しきい値 `1..=3`）。
#[must_use]
pub const fn features1_attack_count_plane(
    side: PieceFeatureSide,
    threshold: usize,
) -> Option<usize> {
    if threshold == 0 || threshold > ATTACK_COUNT_FEATURE_PLANES_PER_SIDE {
        return None;
    }
    Some(features1_side_offset(side) + PieceKind::NUM * 2 + (threshold - 1))
}

/// dlshogi 互換の broadcast 特徴 plane 数（持ち駒 56 + 王手 1 + 入玉 62）。
pub const FEATURES2_NUM: usize =
    HAND_FEATURE_PLANES + CHECK_FEATURE_PLANES + NYUGYOKU_FEATURE_PLANES;

/// `features2` 内の持ち駒特徴の plane offset。
pub const FEATURES2_HAND_OFFSET: usize = 0;

/// `features2` 内の王手状態特徴の plane offset。
pub const FEATURES2_CHECK_OFFSET: usize = HAND_FEATURE_PLANES;

/// `features2` 内の入玉関連特徴の plane offset。
pub const FEATURES2_NYUGYOKU_OFFSET: usize = HAND_FEATURE_PLANES + CHECK_FEATURE_PLANES;

const _: () = assert!(FEATURES1_PLANES_PER_SIDE == 31);
const _: () = assert!(FEATURES1_NUM == 62);
const _: () = assert!(FEATURES2_NUM == 119);
const _: () = assert!(PIECE_FEATURE_PLANES == 28);
const _: () = assert!(ATTACK_FEATURE_PLANES == 34);
const _: () =
    assert!(FEATURES1_OWN_OFFSET + FEATURES1_PLANES_PER_SIDE == FEATURES1_OPPONENT_OFFSET);
const _: () = assert!(FEATURES1_OPPONENT_OFFSET + FEATURES1_PLANES_PER_SIDE == FEATURES1_NUM);
const _: () = assert!(HAND_FEATURE_PLANES == 56);
const _: () = assert!(CHECK_FEATURE_PLANES == 1);
const _: () = assert!(NYUGYOKU_FEATURE_PLANES == 62);

/// plane-major形式の空間特徴（`features1`）。
pub type Features1 = [[bool; BOARD_SQUARES]; FEATURES1_NUM];

/// plane-major形式の broadcast 特徴（`features2`）。
pub type Features2 = [[bool; BOARD_SQUARES]; FEATURES2_NUM];

/// dlshogi 形式の二入力特徴。
///
/// `Copy` は意図的に付けない。約 15KB のスタック配列を暗黙コピーさせず、
/// 将来の bit-pack / tensor 化では `&InputFeatures` 渡しを基本にする。
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputFeatures {
    pub features1: Features1,
    pub features2: Features2,
}

fn copy_features1_side(
    features1: &mut Features1,
    side: PieceFeatureSide,
    piece: &PiecePlacementFeatures,
    attack: &AttackFeatures,
) {
    for kind in PieceKind::all() {
        features1[features1_piece_plane(side, kind)] = piece[piece_feature_plane(side, kind)];
        features1[features1_attack_piece_plane(side, kind)] =
            attack[attack_feature_plane(side, kind)];
    }

    for threshold in 1..=ATTACK_COUNT_FEATURE_PLANES_PER_SIDE {
        let dst = features1_attack_count_plane(side, threshold)
            .expect("features1 attack count threshold is valid");
        let src =
            attack_count_feature_plane(side, threshold).expect("attack count threshold is valid");
        features1[dst] = attack[src];
    }
}

/// 局面を dlshogi 形式の二入力特徴へ符号化する。
///
/// `features1` は side-major 順（手番側 31 plane → 相手側 31 plane）で、
/// 各 side 内は駒配置 14、駒種別利き 14、利き数 3 の順である。
/// 駒配置と駒種別利きの14面は、どちらも `shogi_core::PieceKind::array_index()` 順とする。
/// `features2` は持ち駒・王手・入玉関連特徴を現在手番視点で格納する。
#[must_use]
pub fn encode_input_features(position: &Position) -> InputFeatures {
    let piece = encode_piece_placement_features(position);
    let attack = encode_attack_features(position);
    let hand = encode_hand_features(position);
    let check = encode_check_features(position);
    let nyugyoku = encode_nyugyoku_features(position);

    let mut features1 = [[false; BOARD_SQUARES]; FEATURES1_NUM];
    copy_features1_side(&mut features1, PieceFeatureSide::Own, &piece, &attack);
    copy_features1_side(&mut features1, PieceFeatureSide::Opponent, &piece, &attack);

    let mut features2 = [[false; BOARD_SQUARES]; FEATURES2_NUM];
    features2[FEATURES2_HAND_OFFSET..FEATURES2_CHECK_OFFSET].copy_from_slice(&hand);
    features2[FEATURES2_CHECK_OFFSET..FEATURES2_NYUGYOKU_OFFSET].copy_from_slice(&check);
    features2[FEATURES2_NYUGYOKU_OFFSET..FEATURES2_NUM].copy_from_slice(&nyugyoku);

    InputFeatures {
        features1,
        features2,
    }
}
