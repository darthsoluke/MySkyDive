pub mod crypto;
pub mod safety;
pub mod storage;
pub mod vfs;

use thiserror::Error;

pub use crypto::{
    generate_master_key, protect_local_secret, protect_local_secret_with_fallback,
    unprotect_local_secret, unprotect_local_secret_with_fallback, CryptoError, HkdfAesGcmSeal,
    ProtectLocalSecret, UnprotectLocalSecret, DOMAIN_SERVER_SEALED, DOMAIN_WEBRTC_RESERVATION,
    KEY_LEN, NONCE_LEN, TAG_LEN,
};
pub use safety::{
    is_sensitive_field_hint, redact_command, redact_secret, redact_text_if_sensitive,
    ConfirmPrompt, IrreversibleActionGate, SafetyAuditStats, SafetyCheckResult, SafetyConfig,
    SafetyCoordinator, Tier1Probe, Tier1Verdict, Tier2Decision, Tier2Evaluator,
    Tier2ReasoningReview, Tier2Request, DEFAULT_CONFIRM_MS, DEFAULT_SAFETY_MODE,
    GUARDIAN_DENY_THRESHOLD,
};
pub use storage::{
    DeferredEntry, FileRecord, HistoryBlobRecord, HistoryItemRecord, HistoryPage, RtcReservation,
    SkydiveStore, SnapshotExport, SnapshotFileEntry, SnapshotTaskEntry, StorageError, TaskRecord,
    WalCheckpointMode, WalCheckpointStatus,
};
pub use vfs::{
    apply_hunks_to_text, normalize_vfs_path, parse_patch, HunkLine, InMemoryVfs, ParsedPatch,
    PatchHunk, PatchOp, PatchReport, SealedStoreVfs, VfsError, VirtualFileSystem,
};

/// Unified error type spanning safety, cryptography, virtual file patching, and SQLite storage.
#[derive(Debug, Error)]
pub enum SafetyStorageError {
    #[error(transparent)]
    Crypto(#[from] CryptoError),
    #[error(transparent)]
    Storage(#[from] StorageError),
    #[error(transparent)]
    Vfs(#[from] VfsError),
}

pub fn crate_name() -> &'static str {
    "skydive-safety-storage"
}
