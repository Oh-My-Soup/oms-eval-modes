//! Constant-time Subresource Integrity (SRI) SHA-512 verification (`R22`).
//!
//! [`SriSha512Verifier`] computes and verifies strict `sha512-<base64>` digests over compressed
//! tarball bytes BEFORE any decompression or filesystem writes occur.

use base64::{Engine as _, engine::general_purpose::STANDARD};
use sha2::{Digest, Sha512};
use subtle::ConstantTimeEq;

use crate::error::EvalModesError;

/// Canonical SRI algorithm prefix required for all Skillshare packages.
pub const SRI_SHA512_PREFIX: &str = "sha512-";

/// Strict constant-time Subresource Integrity (`sha512-<base64>`) verifier (`R22`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SriSha512Verifier;

impl SriSha512Verifier {
    /// Compute the canonical `sha512-<base64>` SRI digest of `bytes`.
    pub fn compute(bytes: &[u8]) -> String {
        let digest = Sha512::digest(bytes);
        format!("{SRI_SHA512_PREFIX}{}", STANDARD.encode(digest))
    }

    /// Parse and validate a strict `sha512-<base64>` SRI string into its 64-byte raw digest.
    ///
    /// Fails closed on any non-SHA-512 prefix, surrounding whitespace, invalid Base64 padding, or
    /// unexpected byte length (`CS-34`).
    pub fn parse_expected(sri: &str) -> Result<[u8; 64], EvalModesError> {
        let Some(encoded) = sri.strip_prefix(SRI_SHA512_PREFIX) else {
            return Err(EvalModesError::InvalidSriFormat(format!(
                "integrity digest must start with `{SRI_SHA512_PREFIX}`"
            )));
        };
        if encoded.is_empty()
            || encoded
                .bytes()
                .any(|byte| byte.is_ascii_whitespace() || byte == 0)
        {
            return Err(EvalModesError::InvalidSriFormat(
                "integrity digest payload must be non-empty Base64 without whitespace".to_owned(),
            ));
        }
        let decoded = STANDARD.decode(encoded).map_err(|err| {
            EvalModesError::InvalidSriFormat(format!("invalid Base64 payload: {err}"))
        })?;
        let digest: [u8; 64] = decoded.try_into().map_err(|bad: Vec<u8>| {
            EvalModesError::InvalidSriFormat(format!(
                "expected 64-byte SHA-512 digest, got {} bytes",
                bad.len()
            ))
        })?;
        Ok(digest)
    }

    /// Verify `bytes` against `expected_sri` in constant time, returning the canonical verified
    /// SRI string on success or [`EvalModesError::SriIntegrityMismatch`] on tampering.
    pub fn verify(bytes: &[u8], expected_sri: &str) -> Result<String, EvalModesError> {
        let expected_digest = Self::parse_expected(expected_sri)?;
        let actual_raw = Sha512::digest(bytes);
        let actual_slice: &[u8] = actual_raw.as_ref();
        let actual_sri = format!("{SRI_SHA512_PREFIX}{}", STANDARD.encode(actual_slice));

        if bool::from(expected_digest.as_slice().ct_eq(actual_slice)) {
            Ok(actual_sri)
        } else {
            Err(EvalModesError::SriIntegrityMismatch {
                expected: expected_sri.to_owned(),
                actual: actual_sri,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sri_sha512_verifier_accepts_valid_digest_and_rejects_tampered_or_wrong_algorithm() {
        let payload = b"skillshare-tarball-payload";
        let valid = SriSha512Verifier::compute(payload);
        assert!(valid.starts_with(SRI_SHA512_PREFIX));
        assert_eq!(SriSha512Verifier::verify(payload, &valid).unwrap(), valid);

        let tampered = SriSha512Verifier::verify(b"tampered-payload", &valid).unwrap_err();
        assert!(matches!(
            tampered,
            EvalModesError::SriIntegrityMismatch { .. }
        ));

        for bad in [
            "sha256-deadbeef",
            "sha512-",
            "sha512-not-valid-base64!!!",
            "sha512-AAAA",
            &format!(" {valid}"),
        ] {
            assert!(matches!(
                SriSha512Verifier::verify(payload, bad),
                Err(EvalModesError::InvalidSriFormat(_))
            ));
        }
    }
}
