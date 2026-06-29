//! `tamanobori-core` の特徴エンコードを Python へ公開する `PyO3` 連携層。

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tamanobori_core::{
    encode_input_features, Position, BOARD_SQUARES, FEATURES1_NUM, FEATURES2_NUM, FEATURE_VERSION,
};

fn flatten_features<const PLANES: usize>(features: &[[bool; BOARD_SQUARES]; PLANES]) -> Vec<u8> {
    features
        .iter()
        .flat_map(|plane| plane.iter().map(|&value| u8::from(value)))
        .collect()
}

/// SFEN から dlshogi 形式の入力特徴を符号化する。
///
/// 戻り値は `(feature_version, features1, features2)` で、
/// `features1` / `features2` は plane-major 順に一次元化した 0/1 byte buffer である。
#[pyfunction]
#[pyo3(name = "encode_input_features")]
fn encode_input_features_binding(sfen: &str) -> PyResult<(String, Vec<u8>, Vec<u8>)> {
    let position = Position::from_sfen(sfen)
        .map_err(|error| PyValueError::new_err(format!("invalid SFEN: {error}")))?;
    let encoded = encode_input_features(&position);
    let features1_len = FEATURES1_NUM * BOARD_SQUARES;
    let features2_len = FEATURES2_NUM * BOARD_SQUARES;
    let features1 = flatten_features(&encoded.features1);
    let features2 = flatten_features(&encoded.features2);
    // リリースビルドでは消える。長さの本番検査は Python 側 `_bytes_flat_to_tensor` が担う。
    debug_assert_eq!(features1.len(), features1_len);
    debug_assert_eq!(features2.len(), features2_len);
    debug_assert!(features1.iter().all(|&byte| byte <= 1));
    debug_assert!(features2.iter().all(|&byte| byte <= 1));
    Ok((FEATURE_VERSION.to_string(), features1, features2))
}

/// Python モジュール `tamanobori._rust`。
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_input_features_binding, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const STARTPOS_SFEN: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

    #[test]
    fn startpos_encode_returns_expected_lengths_and_byte_values() {
        let position = Position::from_sfen(STARTPOS_SFEN).expect("startpos sfen is valid");
        let encoded = encode_input_features(&position);
        let features1 = flatten_features(&encoded.features1);
        let features2 = flatten_features(&encoded.features2);
        assert_eq!(features1.len(), FEATURES1_NUM * BOARD_SQUARES);
        assert_eq!(features2.len(), FEATURES2_NUM * BOARD_SQUARES);
        assert!(features1.iter().all(|&byte| byte <= 1));
        assert!(features2.iter().all(|&byte| byte <= 1));
    }
}
