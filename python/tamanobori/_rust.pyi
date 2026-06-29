"""Rust 側の特徴エンコードを公開する PyO3 extension 連携層。"""

__all__ = ["encode_input_features"]

def encode_input_features(
    sfen: str,
) -> tuple[str, list[bool], list[bool]]:
    """SFEN を dlshogi 形式の入力特徴へ符号化する。

    戻り値は ``(feature_version, features1, features2)`` で、一次元化済み
    真偽値リストの長さは plane-major 順で ``62 * 81`` と ``119 * 81`` になる。
    """
