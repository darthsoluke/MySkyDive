use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use hkdf::Hkdf;
use rand::rngs::OsRng;
use rand::RngCore;
use sha2::Sha256;
use std::fmt;
use thiserror::Error;

/// Domain-separation info string for local WebRTC SDP reservation encryption.
pub const DOMAIN_WEBRTC_RESERVATION: &[u8] = b"Skydive WebRTC reservation v1";

/// Domain-separation info string for Server-Sealed opaque storage blobs.
pub const DOMAIN_SERVER_SEALED: &[u8] = b"Skydive Server-Sealed v1";

/// Derived AES-256 key length in bytes.
pub const KEY_LEN: usize = 32;

/// Random AES-256-GCM nonce length in bytes (96 bits).
pub const NONCE_LEN: usize = 12;

/// AES-256-GCM authentication tag length in bytes (128 bits).
pub const TAG_LEN: usize = 16;

#[derive(Debug, Error)]
pub enum CryptoError {
    #[error("master key must be non-empty")]
    EmptyMasterKey,
    #[error("invalid key length: expected {KEY_LEN} bytes, got {actual}")]
    InvalidKeyLength { actual: usize },
    #[error("sealed blob too short: got {actual} bytes, minimum is {min}")]
    CiphertextTooShort { actual: usize, min: usize },
    #[error("HKDF-SHA256 key expansion failed")]
    HkdfExpandFailed,
    #[error("AES-256-GCM encryption failed")]
    EncryptFailed,
    #[error("AES-256-GCM decryption failed (wrong key, wrong domain, or corrupted ciphertext)")]
    DecryptFailed,
    #[error("Windows DPAPI {operation} failed with Win32 error 0x{code:08X}")]
    DpapiFailed { operation: &'static str, code: u32 },
    #[error("Windows DPAPI is unavailable on this platform")]
    DpapiUnavailable,
}

/// Domain-separated HKDF-SHA256 + AES-256-GCM sealer.
///
/// Sealed wire layout: `nonce (12 bytes) || ciphertext || gcm_tag (16 bytes)`.
pub struct HkdfAesGcmSeal {
    key: [u8; KEY_LEN],
    domain: Vec<u8>,
}

impl fmt::Debug for HkdfAesGcmSeal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HkdfAesGcmSeal")
            .field("domain", &String::from_utf8_lossy(&self.domain))
            .field("key", &"[REDACTED]")
            .finish()
    }
}

impl HkdfAesGcmSeal {
    /// Derives a 256-bit AES-GCM key using HKDF-SHA256 with the supplied domain-separation `info`.
    pub fn derive(master_key: &[u8], salt: Option<&[u8]>, info: &[u8]) -> Result<Self, CryptoError> {
        if master_key.is_empty() {
            return Err(CryptoError::EmptyMasterKey);
        }
        let hk = Hkdf::<Sha256>::new(salt, master_key);
        let mut key = [0u8; KEY_LEN];
        hk.expand(info, &mut key)
            .map_err(|_| CryptoError::HkdfExpandFailed)?;
        Ok(Self {
            key,
            domain: info.to_vec(),
        })
    }

    /// Convenience constructor for Domain 1 (`"Skydive Server-Sealed v1"`).
    pub fn for_server_sealed(master_key: &[u8], salt: Option<&[u8]>) -> Result<Self, CryptoError> {
        Self::derive(master_key, salt, DOMAIN_SERVER_SEALED)
    }

    /// Convenience constructor for Domain 2 (`"Skydive WebRTC reservation v1"`).
    pub fn for_webrtc_reservation(
        master_key: &[u8],
        salt: Option<&[u8]>,
    ) -> Result<Self, CryptoError> {
        Self::derive(master_key, salt, DOMAIN_WEBRTC_RESERVATION)
    }

    /// Returns the domain-separation info bytes used to derive this key.
    pub fn domain(&self) -> &[u8] {
        &self.domain
    }

    /// Encrypts `plaintext` with a fresh random 96-bit nonce, returning `nonce || ciphertext`.
    pub fn seal(&self, plaintext: &[u8]) -> Result<Vec<u8>, CryptoError> {
        self.seal_with_aad(plaintext, &[])
    }

    /// Encrypts `plaintext` bound to `aad` with a fresh random 96-bit nonce.
    pub fn seal_with_aad(&self, plaintext: &[u8], aad: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let cipher = Aes256Gcm::new_from_slice(&self.key)
            .map_err(|_| CryptoError::InvalidKeyLength { actual: self.key.len() })?;
        let mut nonce_bytes = [0u8; NONCE_LEN];
        OsRng.fill_bytes(&mut nonce_bytes);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let payload = Payload {
            msg: plaintext,
            aad,
        };
        let ciphertext = cipher
            .encrypt(nonce, payload)
            .map_err(|_| CryptoError::EncryptFailed)?;

        let mut out = Vec::with_capacity(NONCE_LEN + ciphertext.len());
        out.extend_from_slice(&nonce_bytes);
        out.extend_from_slice(&ciphertext);
        Ok(out)
    }

    /// Decrypts a `nonce || ciphertext` blob produced by [`Self::seal`].
    pub fn unseal(&self, sealed: &[u8]) -> Result<Vec<u8>, CryptoError> {
        self.unseal_with_aad(sealed, &[])
    }

    /// Decrypts a `nonce || ciphertext` blob bound to `aad` produced by [`Self::seal_with_aad`].
    pub fn unseal_with_aad(&self, sealed: &[u8], aad: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let min_len = NONCE_LEN + TAG_LEN;
        if sealed.len() < min_len {
            return Err(CryptoError::CiphertextTooShort {
                actual: sealed.len(),
                min: min_len,
            });
        }
        let cipher = Aes256Gcm::new_from_slice(&self.key)
            .map_err(|_| CryptoError::InvalidKeyLength { actual: self.key.len() })?;
        let nonce = Nonce::from_slice(&sealed[..NONCE_LEN]);
        let payload = Payload {
            msg: &sealed[NONCE_LEN..],
            aad,
        };
        cipher
            .decrypt(nonce, payload)
            .map_err(|_| CryptoError::DecryptFailed)
    }
}

/// Generates a fresh 256-bit cryptographically random master key.
pub fn generate_master_key() -> [u8; KEY_LEN] {
    let mut key = [0u8; KEY_LEN];
    OsRng.fill_bytes(&mut key);
    key
}

/// Protects a local secret (such as the client master key) using Windows DPAPI.
///
/// On non-Windows platforms returns [`CryptoError::DpapiUnavailable`].
#[cfg(windows)]
#[allow(non_snake_case)]
pub fn ProtectLocalSecret(plaintext: &[u8], entropy: Option<&[u8]>) -> Result<Vec<u8>, CryptoError> {
    protect_local_secret(plaintext, entropy)
}

/// Unprotects a secret previously sealed with [`ProtectLocalSecret`] using Windows DPAPI.
///
/// On non-Windows platforms returns [`CryptoError::DpapiUnavailable`].
#[cfg(windows)]
#[allow(non_snake_case)]
pub fn UnprotectLocalSecret(
    protected: &[u8],
    entropy: Option<&[u8]>,
) -> Result<Vec<u8>, CryptoError> {
    unprotect_local_secret(protected, entropy)
}

/// Idiomatic Rust wrapper around Windows DPAPI `CryptProtectData`.
#[cfg(windows)]
pub fn protect_local_secret(
    plaintext: &[u8],
    entropy: Option<&[u8]>,
) -> Result<Vec<u8>, CryptoError> {
    use windows::Win32::Foundation::{GetLastError, LocalFree, HLOCAL};
    use windows::Win32::Security::Cryptography::{
        CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    let mut empty_sentinel = [0u8; 1];
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: plaintext.len() as u32,
        pbData: if plaintext.is_empty() {
            empty_sentinel.as_mut_ptr()
        } else {
            plaintext.as_ptr() as *mut u8
        },
    };

    let entropy_blob = entropy.map(|bytes| CRYPT_INTEGER_BLOB {
        cbData: bytes.len() as u32,
        pbData: if bytes.is_empty() {
            empty_sentinel.as_mut_ptr()
        } else {
            bytes.as_ptr() as *mut u8
        },
    });
    let entropy_ptr = entropy_blob.as_ref().map(|b| b as *const CRYPT_INTEGER_BLOB);

    let mut out_blob = CRYPT_INTEGER_BLOB::default();
    // SAFETY: All input blobs live for the duration of the call; `out_blob.pbData`
    // is allocated by DPAPI and freed with `LocalFree` before returning.
    unsafe {
        if let Err(_err) = CryptProtectData(
            &in_blob,
            None,
            entropy_ptr,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        ) {
            let code = GetLastError().0;
            return Err(CryptoError::DpapiFailed {
                operation: "CryptProtectData",
                code,
            });
        }
        let protected = if out_blob.pbData.is_null() || out_blob.cbData == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec()
        };
        if !out_blob.pbData.is_null() {
            let _ = LocalFree(HLOCAL(out_blob.pbData as *mut core::ffi::c_void));
        }
        Ok(protected)
    }
}

/// Idiomatic Rust wrapper around Windows DPAPI `CryptUnprotectData`.
#[cfg(windows)]
pub fn unprotect_local_secret(
    protected: &[u8],
    entropy: Option<&[u8]>,
) -> Result<Vec<u8>, CryptoError> {
    use windows::Win32::Foundation::{GetLastError, LocalFree, HLOCAL};
    use windows::Win32::Security::Cryptography::{
        CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    if protected.is_empty() {
        return Err(CryptoError::CiphertextTooShort { actual: 0, min: 1 });
    }

    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: protected.len() as u32,
        pbData: protected.as_ptr() as *mut u8,
    };

    let mut empty_sentinel = [0u8; 1];
    let entropy_blob = entropy.map(|bytes| CRYPT_INTEGER_BLOB {
        cbData: bytes.len() as u32,
        pbData: if bytes.is_empty() {
            empty_sentinel.as_mut_ptr()
        } else {
            bytes.as_ptr() as *mut u8
        },
    });
    let entropy_ptr = entropy_blob.as_ref().map(|b| b as *const CRYPT_INTEGER_BLOB);

    let mut out_blob = CRYPT_INTEGER_BLOB::default();
    // SAFETY: All input blobs live for the duration of the call; `out_blob.pbData`
    // is allocated by DPAPI and freed with `LocalFree` before returning.
    unsafe {
        if let Err(_err) = CryptUnprotectData(
            &in_blob,
            None,
            entropy_ptr,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        ) {
            let code = GetLastError().0;
            return Err(CryptoError::DpapiFailed {
                operation: "CryptUnprotectData",
                code,
            });
        }
        let plaintext = if out_blob.pbData.is_null() || out_blob.cbData == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec()
        };
        if !out_blob.pbData.is_null() {
            let _ = LocalFree(HLOCAL(out_blob.pbData as *mut core::ffi::c_void));
        }
        Ok(plaintext)
    }
}

#[cfg(not(windows))]
pub fn protect_local_secret(
    _plaintext: &[u8],
    _entropy: Option<&[u8]>,
) -> Result<Vec<u8>, CryptoError> {
    Err(CryptoError::DpapiUnavailable)
}

#[cfg(not(windows))]
pub fn unprotect_local_secret(
    _protected: &[u8],
    _entropy: Option<&[u8]>,
) -> Result<Vec<u8>, CryptoError> {
    Err(CryptoError::DpapiUnavailable)
}

#[cfg(not(windows))]
#[allow(non_snake_case)]
pub fn ProtectLocalSecret(
    plaintext: &[u8],
    entropy: Option<&[u8]>,
) -> Result<Vec<u8>, CryptoError> {
    protect_local_secret(plaintext, entropy)
}

#[cfg(not(windows))]
#[allow(non_snake_case)]
pub fn UnprotectLocalSecret(
    protected: &[u8],
    entropy: Option<&[u8]>,
) -> Result<Vec<u8>, CryptoError> {
    unprotect_local_secret(protected, entropy)
}

/// Tag prefix distinguishing DPAPI-protected blobs from software fallback blobs.
const ENVELOPE_DPAPI_TAG: u8 = 0x01;
const ENVELOPE_FALLBACK_TAG: u8 = 0x02;

/// Protects a local secret with DPAPI when available, falling back to an HKDF-AES-GCM
/// wrapper key only when explicitly supplied (intended for headless tests or non-Windows hosts).
pub fn protect_local_secret_with_fallback(
    plaintext: &[u8],
    entropy: Option<&[u8]>,
    fallback_seal: Option<&HkdfAesGcmSeal>,
) -> Result<Vec<u8>, CryptoError> {
    match protect_local_secret(plaintext, entropy) {
        Ok(protected) => {
            let mut out = Vec::with_capacity(1 + protected.len());
            out.push(ENVELOPE_DPAPI_TAG);
            out.extend_from_slice(&protected);
            Ok(out)
        }
        Err(dpapi_err) => {
            let Some(seal) = fallback_seal else {
                return Err(dpapi_err);
            };
            let sealed = seal.seal_with_aad(plaintext, entropy.unwrap_or(&[]))?;
            let mut out = Vec::with_capacity(1 + sealed.len());
            out.push(ENVELOPE_FALLBACK_TAG);
            out.extend_from_slice(&sealed);
            Ok(out)
        }
    }
}

/// Unprotects a secret produced by [`protect_local_secret_with_fallback`].
pub fn unprotect_local_secret_with_fallback(
    envelope: &[u8],
    entropy: Option<&[u8]>,
    fallback_seal: Option<&HkdfAesGcmSeal>,
) -> Result<Vec<u8>, CryptoError> {
    let Some((&tag, body)) = envelope.split_first() else {
        return Err(CryptoError::CiphertextTooShort { actual: 0, min: 1 });
    };
    match tag {
        ENVELOPE_DPAPI_TAG => unprotect_local_secret(body, entropy),
        ENVELOPE_FALLBACK_TAG => {
            let seal = fallback_seal.ok_or(CryptoError::DecryptFailed)?;
            seal.unseal_with_aad(body, entropy.unwrap_or(&[]))
        }
        _ => Err(CryptoError::DecryptFailed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hkdf_aes_gcm_seal_roundtrip_and_nonce_randomness() {
        let master = generate_master_key();
        let seal = HkdfAesGcmSeal::for_server_sealed(&master, Some(b"salt-1")).unwrap();
        let pt = b"opaque server-sealed task payload";
        let ct1 = seal.seal(pt).unwrap();
        let ct2 = seal.seal(pt).unwrap();

        assert_ne!(ct1, ct2, "each seal must generate a fresh random nonce");
        assert_eq!(ct1.len(), NONCE_LEN + pt.len() + TAG_LEN);
        assert_eq!(seal.unseal(&ct1).unwrap(), pt);
        assert_eq!(seal.unseal(&ct2).unwrap(), pt);
    }

    #[test]
    fn hkdf_aes_gcm_rejects_wrong_key_wrong_domain_and_tampering() {
        let master_a = generate_master_key();
        let master_b = generate_master_key();

        let server_a = HkdfAesGcmSeal::for_server_sealed(&master_a, None).unwrap();
        let rtc_a = HkdfAesGcmSeal::for_webrtc_reservation(&master_a, None).unwrap();
        let server_b = HkdfAesGcmSeal::for_server_sealed(&master_b, None).unwrap();

        let sealed = server_a.seal(b"secret state").unwrap();

        assert!(matches!(
            rtc_a.unseal(&sealed),
            Err(CryptoError::DecryptFailed)
        ));
        assert!(matches!(
            server_b.unseal(&sealed),
            Err(CryptoError::DecryptFailed)
        ));

        let mut tampered = sealed.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(matches!(
            server_a.unseal(&tampered),
            Err(CryptoError::DecryptFailed)
        ));

        assert!(matches!(
            server_a.unseal(&[0u8; 5]),
            Err(CryptoError::CiphertextTooShort { .. })
        ));
    }

    #[test]
    fn dpapi_roundtrip_or_graceful_fallback() {
        let master = generate_master_key();
        let entropy = b"skydive-test-entropy-v1";
        let fallback_key = generate_master_key();
        let fallback = HkdfAesGcmSeal::derive(&fallback_key, None, b"test-fallback-v1").unwrap();

        match protect_local_secret(&master, Some(entropy)) {
            Ok(protected) => {
                assert_ne!(protected.as_slice(), master.as_slice());
                let recovered = unprotect_local_secret(&protected, Some(entropy)).unwrap();
                assert_eq!(recovered, master);
                assert!(unprotect_local_secret(&protected, Some(b"wrong-entropy")).is_err());

                let p2 = ProtectLocalSecret(&master, Some(entropy)).unwrap();
                assert_eq!(UnprotectLocalSecret(&p2, Some(entropy)).unwrap(), master);
            }
            Err(_) => {
                let envelope =
                    protect_local_secret_with_fallback(&master, Some(entropy), Some(&fallback))
                        .unwrap();
                let recovered =
                    unprotect_local_secret_with_fallback(&envelope, Some(entropy), Some(&fallback))
                        .unwrap();
                assert_eq!(recovered, master);
            }
        }
    }

    #[test]
    fn debug_redacts_key_material() {
        let seal = HkdfAesGcmSeal::for_server_sealed(&[0xAB; 32], None).unwrap();
        let dbg = format!("{seal:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains("171"));
    }
}
