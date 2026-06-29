"""Rust 側の特徴エンコードを公開する PyO3 extension 連携層。"""

__all__ = ["encode_input_features"]

def encode_input_features(
    sfen: str,
) -> tuple[str, bytes, bytes]:
    """SFEN を dlshogi 形式の入力特徴へ符号化する。

    戻り値は ``(feature_version, features1, features2)`` で、一次元化済み
    byte buffer の長さは plane-major 順で ``62 * 81`` と ``119 * 81`` になる。
    各 byte は ``0`` または ``1`` のみを取る。
    """
