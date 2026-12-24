use crate::crypto::{CryptoError, HkdfAesGcmSeal};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use parking_lot::Mutex;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use skydive_protocol::{
    encode_event, ServerEvent, MAX_ATTACHMENT_BLOB_BYTES, MAX_DATA_CHANNEL_EVENT_BYTES,
    MAX_STATE_SNAPSHOT_BYTES,
};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("crypto error: {0}")]
    Crypto(#[from] CryptoError),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("revision conflict on {table}['{key}']: expected {expected:?}, actual {actual:?}")]
    RevisionConflict {
        table: &'static str,
        key: String,
        expected: Option<u64>,
        actual: Option<u64>,
    },
    #[error("attachment blob exceeds limit: {actual} bytes > {limit} bytes")]
    BlobTooLarge { actual: usize, limit: usize },
    #[error("record not found in {table}['{key}']")]
    NotFound { table: &'static str, key: String },
    #[error("invalid storage argument: {0}")]
    InvalidArgument(String),
}

/// Opaque server-sealed task row (Domain 1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRecord {
    pub task_id: String,
    pub status: String,
    pub revision: u64,
    pub sealed_payload: Vec<u8>,
}

/// Opaque server-sealed virtual file row (Domain 1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRecord {
    pub path: String,
    pub revision: u64,
    pub sealed_content: Vec<u8>,
}

/// Opaque server-sealed history item row (Domain 1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryItemRecord {
    pub item_id: String,
    pub revision: u64,
    pub stream: String,
    pub sealed_payload: Vec<u8>,
}

/// Opaque server-sealed attachment blob row (Domain 1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryBlobRecord {
    pub attachment_id: String,
    pub revision: u64,
    pub mime: String,
    pub sealed_blob: Vec<u8>,
}

/// Client-encrypted WebRTC SDP reservation (Domain 2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtcReservation {
    pub slot: String,
    pub expires_at_ms: i64,
    pub sdp_answer: Vec<u8>,
}

/// Base64-encoded task entry included in a wire `state_snapshot`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotTaskEntry {
    pub task_id: String,
    pub status: String,
    pub revision: u64,
    pub sealed_payload_b64: String,
}

/// Base64-encoded file entry included in a wire `state_snapshot`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotFileEntry {
    pub path: String,
    pub revision: u64,
    pub sealed_content_b64: String,
}

/// Metadata pointer for items deferred out of a `state_snapshot` due to budget cap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeferredEntry {
    pub id: String,
    pub revision: u64,
    pub size_bytes: usize,
}

/// Budget-capped reconnect snapshot emitted by [`SkydiveStore::export_snapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotExport {
    pub state_revision: u64,
    pub budget_bytes: usize,
    pub estimated_bytes: usize,
    pub tasks: Vec<SnapshotTaskEntry>,
    pub files: Vec<SnapshotFileEntry>,
    pub deferred_tasks: Vec<DeferredEntry>,
    pub deferred_files: Vec<DeferredEntry>,
}

/// Paginated history response for reconnect lazy loading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryPage {
    pub origin_revision: u64,
    pub page_index: u32,
    pub stream: Option<String>,
    pub items: Vec<HistoryItemRecord>,
    pub has_more: bool,
}

/// SQLite WAL checkpoint mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalCheckpointMode {
    Passive,
    Full,
    Restart,
    Truncate,
}

impl WalCheckpointMode {
    fn as_sql(self) -> &'static str {
        match self {
            WalCheckpointMode::Passive => "PASSIVE",
            WalCheckpointMode::Full => "FULL",
            WalCheckpointMode::Restart => "RESTART",
            WalCheckpointMode::Truncate => "TRUNCATE",
        }
    }
}

/// Outcome metrics reported by `PRAGMA wal_checkpoint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalCheckpointStatus {
    pub busy: i64,
    pub log_frames: i64,
    pub checkpointed_frames: i64,
}

/// Dual-domain SQLite WAL store mirroring Skydive's persistence architecture:
/// - Domain 1 (Server-Sealed opaque storage): `tasks`, `files`, `history_items`, `history_blobs`
/// - Domain 2 (Client Local Encrypted domain): `rtc_reservation`
pub struct SkydiveStore {
    conn: Mutex<Connection>,
}

impl SkydiveStore {
    /// Opens or creates a file-backed SQLite store configured in WAL mode.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StorageError> {
        let conn = Connection::open(path)?;
        Self::init_connection(conn)
    }

    /// Creates an in-memory SQLite store (useful for fast isolated unit tests).
    pub fn open_in_memory() -> Result<Self, StorageError> {
        let conn = Connection::open_in_memory()?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self, StorageError> {
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                revision INTEGER NOT NULL,
                sealed_payload BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                sealed_content BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS history_items (
                item_id TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                stream TEXT NOT NULL,
                sealed_payload BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_history_items_stream_rev
                ON history_items (stream, revision, item_id);

            CREATE TABLE IF NOT EXISTS history_blobs (
                attachment_id TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                mime TEXT NOT NULL,
                sealed_blob BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS rtc_reservation (
                slot TEXT PRIMARY KEY,
                expires_at_ms INTEGER NOT NULL,
                sealed_sdp_answer BLOB NOT NULL
            );
            ",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Returns the active SQLite journal mode (e.g. `"wal"` for file-backed DBs, `"memory"` for in-memory).
    pub fn journal_mode(&self) -> Result<String, StorageError> {
        let conn = self.conn.lock();
        let mode: String = conn.query_row("PRAGMA journal_mode;", [], |r| r.get(0))?;
        Ok(mode)
    }

    /// Executes a SQLite WAL checkpoint and returns frame counts.
    pub fn checkpoint_wal(
        &self,
        mode: WalCheckpointMode,
    ) -> Result<WalCheckpointStatus, StorageError> {
        let conn = self.conn.lock();
        let sql = format!("PRAGMA wal_checkpoint({});", mode.as_sql());
        let status = conn.query_row(&sql, [], |r| {
            Ok(WalCheckpointStatus {
                busy: r.get(0)?,
                log_frames: r.get(1)?,
                checkpointed_frames: r.get(2)?,
            })
        })?;
        Ok(status)
    }

    // -----------------------------------------------------------------------
    // Domain 1: Server-Sealed Opaque Storage
    // -----------------------------------------------------------------------

    /// Persists an opaque server-sealed task with optimistic `revision` locking.
    pub fn put_task(
        &self,
        task_id: &str,
        status: &str,
        expected_revision: Option<u64>,
        new_revision: u64,
        sealed_payload: &[u8],
    ) -> Result<(), StorageError> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        check_revision(&tx, "tasks", "task_id", task_id, expected_revision, new_revision)?;
        tx.execute(
            "INSERT INTO tasks (task_id, status, revision, sealed_payload)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(task_id) DO UPDATE SET
                status = excluded.status,
                revision = excluded.revision,
                sealed_payload = excluded.sealed_payload",
            params![task_id, status, new_revision as i64, sealed_payload],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_task(&self, task_id: &str) -> Result<Option<TaskRecord>, StorageError> {
        let conn = self.conn.lock();
        let row = conn
            .query_row(
                "SELECT task_id, status, revision, sealed_payload FROM tasks WHERE task_id = ?1",
                params![task_id],
                |r| {
                    Ok(TaskRecord {
                        task_id: r.get(0)?,
                        status: r.get(1)?,
                        revision: r.get::<_, i64>(2)? as u64,
                        sealed_payload: r.get(3)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Persists an opaque server-sealed virtual file with optimistic `revision` locking.
    pub fn put_file(
        &self,
        path: &str,
        expected_revision: Option<u64>,
        new_revision: u64,
        sealed_content: &[u8],
    ) -> Result<(), StorageError> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        check_revision(&tx, "files", "path", path, expected_revision, new_revision)?;
        tx.execute(
            "INSERT INTO files (path, revision, sealed_content)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(path) DO UPDATE SET
                revision = excluded.revision,
                sealed_content = excluded.sealed_content",
            params![path, new_revision as i64, sealed_content],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_file(&self, path: &str) -> Result<Option<FileRecord>, StorageError> {
        let conn = self.conn.lock();
        let row = conn
            .query_row(
                "SELECT path, revision, sealed_content FROM files WHERE path = ?1",
                params![path],
                |r| {
                    Ok(FileRecord {
                        path: r.get(0)?,
                        revision: r.get::<_, i64>(1)? as u64,
                        sealed_content: r.get(2)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    pub fn delete_file(
        &self,
        path: &str,
        expected_revision: Option<u64>,
    ) -> Result<bool, StorageError> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        let actual: Option<u64> = tx
            .query_row(
                "SELECT revision FROM files WHERE path = ?1",
                params![path],
                |r| Ok(r.get::<_, i64>(0)? as u64),
            )
            .optional()?;
        if let Some(expected) = expected_revision {
            if actual != Some(expected) {
                return Err(StorageError::RevisionConflict {
                    table: "files",
                    key: path.to_string(),
                    expected: Some(expected),
                    actual,
                });
            }
        }
        let changed = tx.execute("DELETE FROM files WHERE path = ?1", params![path])?;
        tx.commit()?;
        Ok(changed > 0)
    }

    /// Persists an opaque server-sealed history item with optimistic `revision` locking.
    pub fn put_history_item(
        &self,
        item_id: &str,
        stream: &str,
        expected_revision: Option<u64>,
        new_revision: u64,
        sealed_payload: &[u8],
    ) -> Result<(), StorageError> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        check_revision(
            &tx,
            "history_items",
            "item_id",
            item_id,
            expected_revision,
            new_revision,
        )?;
        tx.execute(
            "INSERT INTO history_items (item_id, revision, stream, sealed_payload)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(item_id) DO UPDATE SET
                revision = excluded.revision,
                stream = excluded.stream,
                sealed_payload = excluded.sealed_payload",
            params![item_id, new_revision as i64, stream, sealed_payload],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Persists an opaque server-sealed attachment blob, enforcing `MAX_ATTACHMENT_BLOB_BYTES` (8 MiB).
    pub fn put_history_blob(
        &self,
        attachment_id: &str,
        mime: &str,
        expected_revision: Option<u64>,
        new_revision: u64,
        sealed_blob: &[u8],
    ) -> Result<(), StorageError> {
        if sealed_blob.len() > MAX_ATTACHMENT_BLOB_BYTES {
            return Err(StorageError::BlobTooLarge {
                actual: sealed_blob.len(),
                limit: MAX_ATTACHMENT_BLOB_BYTES,
            });
        }
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        check_revision(
            &tx,
            "history_blobs",
            "attachment_id",
            attachment_id,
            expected_revision,
            new_revision,
        )?;
        tx.execute(
            "INSERT INTO history_blobs (attachment_id, revision, mime, sealed_blob)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(attachment_id) DO UPDATE SET
                revision = excluded.revision,
                mime = excluded.mime,
                sealed_blob = excluded.sealed_blob",
            params![attachment_id, new_revision as i64, mime, sealed_blob],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_history_blob(
        &self,
        attachment_id: &str,
    ) -> Result<Option<HistoryBlobRecord>, StorageError> {
        let conn = self.conn.lock();
        let row = conn
            .query_row(
                "SELECT attachment_id, revision, mime, sealed_blob
                 FROM history_blobs WHERE attachment_id = ?1",
                params![attachment_id],
                |r| {
                    Ok(HistoryBlobRecord {
                        attachment_id: r.get(0)?,
                        revision: r.get::<_, i64>(1)? as u64,
                        mime: r.get(2)?,
                        sealed_blob: r.get(3)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Exports a `state_snapshot` capped at `min(budget_bytes, MAX_STATE_SNAPSHOT_BYTES)`.
    /// Entries that do not fit in the remaining byte budget are placed into
    /// `deferred_tasks` / `deferred_files` for lazy reconnect pagination.
    pub fn export_snapshot(&self, budget_bytes: usize) -> Result<SnapshotExport, StorageError> {
        let effective_budget = budget_bytes.min(MAX_STATE_SNAPSHOT_BYTES);
        let conn = self.conn.lock();

        let state_revision: u64 = conn.query_row(
            "SELECT COALESCE(MAX(rev), 0) FROM (
                SELECT COALESCE(MAX(revision), 0) AS rev FROM tasks
                UNION ALL
                SELECT COALESCE(MAX(revision), 0) AS rev FROM files
                UNION ALL
                SELECT COALESCE(MAX(revision), 0) AS rev FROM history_items
                UNION ALL
                SELECT COALESCE(MAX(revision), 0) AS rev FROM history_blobs
            )",
            [],
            |r| Ok(r.get::<_, i64>(0)? as u64),
        )?;

        let mut task_stmt = conn.prepare(
            "SELECT task_id, status, revision, sealed_payload
             FROM tasks ORDER BY revision DESC, task_id ASC",
        )?;
        let raw_tasks: Vec<TaskRecord> = task_stmt
            .query_map([], |r| {
                Ok(TaskRecord {
                    task_id: r.get(0)?,
                    status: r.get(1)?,
                    revision: r.get::<_, i64>(2)? as u64,
                    sealed_payload: r.get(3)?,
                })
            })?
            .collect::<Result<_, _>>()?;

        let mut file_stmt = conn.prepare(
            "SELECT path, revision, sealed_content
             FROM files ORDER BY revision DESC, path ASC",
        )?;
        let raw_files: Vec<FileRecord> = file_stmt
            .query_map([], |r| {
                Ok(FileRecord {
                    path: r.get(0)?,
                    revision: r.get::<_, i64>(1)? as u64,
                    sealed_content: r.get(2)?,
                })
            })?
            .collect::<Result<_, _>>()?;

        let mut export = SnapshotExport {
            state_revision,
            budget_bytes: effective_budget,
            estimated_bytes: 0,
            tasks: Vec::new(),
            files: Vec::new(),
            deferred_tasks: Vec::new(),
            deferred_files: Vec::new(),
        };

        // Account for base JSON envelope overhead.
        let mut used = serde_json::to_vec(&export)?.len();

        for task in raw_tasks {
            let entry = SnapshotTaskEntry {
                task_id: task.task_id.clone(),
                status: task.status,
                revision: task.revision,
                sealed_payload_b64: BASE64.encode(&task.sealed_payload),
            };
            let entry_bytes = serde_json::to_vec(&entry)?.len() + 1; // +1 for comma separator
            if used.saturating_add(entry_bytes) <= effective_budget {
                used += entry_bytes;
                export.tasks.push(entry);
            } else {
                let deferred = DeferredEntry {
                    id: task.task_id,
                    revision: task.revision,
                    size_bytes: task.sealed_payload.len(),
                };
                used = used.saturating_add(serde_json::to_vec(&deferred)?.len() + 1);
                export.deferred_tasks.push(deferred);
            }
        }

        for file in raw_files {
            let entry = SnapshotFileEntry {
                path: file.path.clone(),
                revision: file.revision,
                sealed_content_b64: BASE64.encode(&file.sealed_content),
            };
            let entry_bytes = serde_json::to_vec(&entry)?.len() + 1;
            if used.saturating_add(entry_bytes) <= effective_budget {
                used += entry_bytes;
                export.files.push(entry);
            } else {
                let deferred = DeferredEntry {
                    id: file.path,
                    revision: file.revision,
                    size_bytes: file.sealed_content.len(),
                };
                used = used.saturating_add(serde_json::to_vec(&deferred)?.len() + 1);
                export.deferred_files.push(deferred);
            }
        }

        export.estimated_bytes = used;
        Ok(export)
    }

    /// Returns a deterministic page of sealed history items at or before `origin_revision`.
    pub fn get_history_page(
        &self,
        stream: Option<&str>,
        origin_revision: u64,
        page_index: u32,
        page_size: usize,
    ) -> Result<HistoryPage, StorageError> {
        if page_size == 0 {
            return Err(StorageError::InvalidArgument(
                "page_size must be at least 1".to_string(),
            ));
        }
        let offset = (page_index as usize).saturating_mul(page_size) as i64;
        let limit = (page_size + 1) as i64;
        let conn = self.conn.lock();

        let mut rows: Vec<HistoryItemRecord> = if let Some(stream_name) = stream {
            let mut stmt = conn.prepare(
                "SELECT item_id, revision, stream, sealed_payload
                 FROM history_items
                 WHERE stream = ?1 AND revision <= ?2
                 ORDER BY revision ASC, item_id ASC
                 LIMIT ?3 OFFSET ?4",
            )?;
            let mapped = stmt.query_map(
                params![stream_name, origin_revision as i64, limit, offset],
                |r| {
                    Ok(HistoryItemRecord {
                        item_id: r.get(0)?,
                        revision: r.get::<_, i64>(1)? as u64,
                        stream: r.get(2)?,
                        sealed_payload: r.get(3)?,
                    })
                },
            )?;
            mapped.collect::<Result<_, _>>()?
        } else {
            let mut stmt = conn.prepare(
                "SELECT item_id, revision, stream, sealed_payload
                 FROM history_items
                 WHERE revision <= ?1
                 ORDER BY revision ASC, item_id ASC
                 LIMIT ?2 OFFSET ?3",
            )?;
            let mapped = stmt.query_map(params![origin_revision as i64, limit, offset], |r| {
                Ok(HistoryItemRecord {
                    item_id: r.get(0)?,
                    revision: r.get::<_, i64>(1)? as u64,
                    stream: r.get(2)?,
                    sealed_payload: r.get(3)?,
                })
            })?;
            mapped.collect::<Result<_, _>>()?
        };

        let has_more = rows.len() > page_size;
        if has_more {
            rows.truncate(page_size);
        }

        Ok(HistoryPage {
            origin_revision,
            page_index,
            stream: stream.map(str::to_string),
            items: rows,
            has_more,
        })
    }

    /// Splits a stored attachment blob into `ServerEvent::MemoryAttachmentChunk` events
    /// strictly respecting `min(max_event_bytes, MAX_DATA_CHANNEL_EVENT_BYTES)`.
    ///
    /// Raw chunk lengths are rounded down to multiples of 3 bytes so base64 chunks have no
    /// internal padding: concatenating decoded chunks or decoding concatenated base64 both
    /// reconstruct the exact sealed blob.
    pub fn get_attachment_chunks(
        &self,
        attachment_id: &str,
        transfer_id: &str,
        max_event_bytes: usize,
    ) -> Result<Vec<ServerEvent>, StorageError> {
        let limit = max_event_bytes.min(MAX_DATA_CHANNEL_EVENT_BYTES);
        let blob = self
            .get_history_blob(attachment_id)?
            .ok_or_else(|| StorageError::NotFound {
                table: "history_blobs",
                key: attachment_id.to_string(),
            })?
            .sealed_blob;

        // Reserve worst-case JSON envelope overhead for u32::MAX index/count digits.
        let probe_event = ServerEvent::MemoryAttachmentChunk {
            transfer_id: transfer_id.to_string(),
            attachment_id: attachment_id.to_string(),
            index: u32::MAX,
            count: u32::MAX,
            data: String::new(),
        };
        let overhead = serde_json::to_vec(&probe_event)?.len();
        if limit <= overhead + 4 {
            return Err(StorageError::InvalidArgument(format!(
                "max_event_bytes ({limit}) too small for attachment chunk envelope ({overhead} bytes)"
            )));
        }

        let max_b64_chars = limit - overhead;
        // Each 3 raw bytes encode to 4 base64 characters with no trailing '=' padding.
        let raw_chunk_len = (max_b64_chars / 4) * 3;
        if raw_chunk_len == 0 {
            return Err(StorageError::InvalidArgument(
                "max_event_bytes leaves no room for chunk payload".to_string(),
            ));
        }

        let slices: Vec<&[u8]> = if blob.is_empty() {
            vec![&[]]
        } else {
            blob.chunks(raw_chunk_len).collect()
        };
        let count = slices.len() as u32;
        let mut events = Vec::with_capacity(slices.len());

        for (idx, chunk) in slices.into_iter().enumerate() {
            let ev = ServerEvent::MemoryAttachmentChunk {
                transfer_id: transfer_id.to_string(),
                attachment_id: attachment_id.to_string(),
                index: idx as u32,
                count,
                data: BASE64.encode(chunk),
            };
            // Verify against Skydive's wire encoder limit invariant.
            let encoded = encode_event(&ev).map_err(|e| {
                StorageError::InvalidArgument(format!("encoded chunk exceeded wire limit: {e}"))
            })?;
            if encoded.len() > limit {
                return Err(StorageError::InvalidArgument(format!(
                    "encoded chunk length {} exceeded requested limit {}",
                    encoded.len(),
                    limit
                )));
            }
            events.push(ev);
        }

        Ok(events)
    }

    // -----------------------------------------------------------------------
    // Domain 2: Client Local Encrypted Domain (`rtc_reservation`)
    // -----------------------------------------------------------------------

    /// Encrypts and persists a WebRTC SDP answer in Domain 2 using the client-local seal.
    /// The ciphertext is AAD-bound to `slot` so entries cannot be swapped across slots.
    pub fn save_rtc_reservation(
        &self,
        slot: &str,
        expires_at_ms: i64,
        sdp_answer: &[u8],
        client_seal: &HkdfAesGcmSeal,
    ) -> Result<(), StorageError> {
        let sealed = client_seal.seal_with_aad(sdp_answer, slot.as_bytes())?;
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO rtc_reservation (slot, expires_at_ms, sealed_sdp_answer)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(slot) DO UPDATE SET
                expires_at_ms = excluded.expires_at_ms,
                sealed_sdp_answer = excluded.sealed_sdp_answer",
            params![slot, expires_at_ms, sealed],
        )?;
        Ok(())
    }

    /// Loads and decrypts an unexpired WebRTC SDP reservation from Domain 2.
    /// Returns `Ok(None)` if absent or expired at `now_ms`.
    pub fn load_rtc_reservation(
        &self,
        slot: &str,
        now_ms: i64,
        client_seal: &HkdfAesGcmSeal,
    ) -> Result<Option<RtcReservation>, StorageError> {
        let conn = self.conn.lock();
        let row: Option<(i64, Vec<u8>)> = conn
            .query_row(
                "SELECT expires_at_ms, sealed_sdp_answer FROM rtc_reservation WHERE slot = ?1",
                params![slot],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        drop(conn);

        let Some((expires_at_ms, sealed_sdp)) = row else {
            return Ok(None);
        };
        if expires_at_ms <= now_ms {
            return Ok(None);
        }
        let sdp_answer = client_seal.unseal_with_aad(&sealed_sdp, slot.as_bytes())?;
        Ok(Some(RtcReservation {
            slot: slot.to_string(),
            expires_at_ms,
            sdp_answer,
        }))
    }

    pub fn delete_rtc_reservation(&self, slot: &str) -> Result<bool, StorageError> {
        let conn = self.conn.lock();
        let changed = conn.execute("DELETE FROM rtc_reservation WHERE slot = ?1", params![slot])?;
        Ok(changed > 0)
    }

    pub fn purge_expired_rtc_reservations(&self, now_ms: i64) -> Result<usize, StorageError> {
        let conn = self.conn.lock();
        let changed = conn.execute(
            "DELETE FROM rtc_reservation WHERE expires_at_ms <= ?1",
            params![now_ms],
        )?;
        Ok(changed)
    }
}

fn check_revision(
    tx: &rusqlite::Transaction<'_>,
    table: &'static str,
    pk_col: &'static str,
    key: &str,
    expected_revision: Option<u64>,
    new_revision: u64,
) -> Result<(), StorageError> {
    if new_revision == 0 {
        return Err(StorageError::InvalidArgument(
            "new_revision must be >= 1".to_string(),
        ));
    }
    let sql = format!("SELECT revision FROM {table} WHERE {pk_col} = ?1");
    let actual: Option<u64> = tx
        .query_row(&sql, params![key], |r| Ok(r.get::<_, i64>(0)? as u64))
        .optional()?;

    if actual != expected_revision {
        return Err(StorageError::RevisionConflict {
            table,
            key: key.to_string(),
            expected: expected_revision,
            actual,
        });
    }
    if let Some(current) = actual {
        if new_revision <= current {
            return Err(StorageError::RevisionConflict {
                table,
                key: key.to_string(),
                expected: expected_revision,
                actual,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::generate_master_key;

    #[test]
    fn wal_mode_persistence_and_checkpoint_on_temp_file() {
        let dir = std::env::temp_dir().join(format!("skydive_store_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("state.sqlite");

        {
            let store = SkydiveStore::open(&db_path).unwrap();
            assert_eq!(store.journal_mode().unwrap().to_ascii_lowercase(), "wal");
            store.put_task("t1", "active", None, 1, b"sealed-task").unwrap();
            store.put_file("notes/todo.md", None, 2, b"sealed-file").unwrap();
            let ck = store.checkpoint_wal(WalCheckpointMode::Truncate).unwrap();
            assert_eq!(ck.busy, 0);
        }

        // Reopen and confirm durability across restarts.
        {
            let store = SkydiveStore::open(&db_path).unwrap();
            let task = store.get_task("t1").unwrap().unwrap();
            assert_eq!(task.revision, 1);
            assert_eq!(task.sealed_payload, b"sealed-task");
            let file = store.get_file("notes/todo.md").unwrap().unwrap();
            assert_eq!(file.revision, 2);
            assert_eq!(file.sealed_content, b"sealed-file");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn optimistic_revision_conflict_is_enforced() {
        let store = SkydiveStore::open_in_memory().unwrap();
        store.put_task("t1", "pending", None, 1, b"v1").unwrap();

        // Duplicate insert must fail.
        let err = store.put_task("t1", "active", None, 2, b"v2").unwrap_err();
        assert!(matches!(
            err,
            StorageError::RevisionConflict {
                table: "tasks",
                expected: None,
                actual: Some(1),
                ..
            }
        ));

        // Stale expected revision must fail.
        let err2 = store.put_task("t1", "active", Some(99), 100, b"v2").unwrap_err();
        assert!(matches!(
            err2,
            StorageError::RevisionConflict {
                expected: Some(99),
                actual: Some(1),
                ..
            }
        ));

        // Non-increasing new revision must fail.
        let err3 = store.put_task("t1", "active", Some(1), 1, b"v2").unwrap_err();
        assert!(matches!(err3, StorageError::RevisionConflict { .. }));

        // Matching revision with higher new revision succeeds.
        store.put_task("t1", "done", Some(1), 2, b"v2").unwrap();
        let saved = store.get_task("t1").unwrap().unwrap();
        assert_eq!(saved.status, "done");
        assert_eq!(saved.revision, 2);
        assert_eq!(saved.sealed_payload, b"v2");
    }

    #[test]
    fn attachment_blob_limit_8mib_enforced() {
        let store = SkydiveStore::open_in_memory().unwrap();
        let oversized = vec![0xAAu8; MAX_ATTACHMENT_BLOB_BYTES + 1];
        let err = store
            .put_history_blob("att_big", "application/octet-stream", None, 1, &oversized)
            .unwrap_err();
        assert!(matches!(
            err,
            StorageError::BlobTooLarge {
                actual,
                limit: MAX_ATTACHMENT_BLOB_BYTES
            } if actual == MAX_ATTACHMENT_BLOB_BYTES + 1
        ));

        // Exact 8 MiB boundary succeeds.
        let exact = vec![0x55u8; MAX_ATTACHMENT_BLOB_BYTES];
        store
            .put_history_blob("att_exact", "application/octet-stream", None, 1, &exact)
            .unwrap();
        assert_eq!(
            store.get_history_blob("att_exact").unwrap().unwrap().sealed_blob.len(),
            MAX_ATTACHMENT_BLOB_BYTES
        );
    }

    #[test]
    fn snapshot_budget_caps_and_defers_overflow_items() {
        let store = SkydiveStore::open_in_memory().unwrap();
        let payload = vec![0x42u8; 4_000];
        for i in 0..5u64 {
            store
                .put_task(&format!("t{i}"), "active", None, i + 1, &payload)
                .unwrap();
            store
                .put_file(&format!("f{i}.bin"), None, i + 10, &payload)
                .unwrap();
        }

        let snap = store.export_snapshot(12_000).unwrap();
        assert!(snap.budget_bytes <= MAX_STATE_SNAPSHOT_BYTES);
        assert_eq!(snap.budget_bytes, 12_000);
        assert!(snap.estimated_bytes <= 12_000);
        assert!(!snap.tasks.is_empty());
        assert!(!snap.deferred_tasks.is_empty() || !snap.deferred_files.is_empty());
        assert_eq!(snap.tasks.len() + snap.deferred_tasks.len(), 5);
        assert_eq!(snap.files.len() + snap.deferred_files.len(), 5);
        assert_eq!(snap.state_revision, 14);
    }

    #[test]
    fn snapshot_budget_never_exceeds_7mib_constant() {
        let store = SkydiveStore::open_in_memory().unwrap();
        let snap = store.export_snapshot(MAX_STATE_SNAPSHOT_BYTES * 2).unwrap();
        assert_eq!(snap.budget_bytes, MAX_STATE_SNAPSHOT_BYTES);
    }

    #[test]
    fn history_pagination_filters_stream_and_origin_revision() {
        let store = SkydiveStore::open_in_memory().unwrap();
        for rev in 1..=7u64 {
            let stream = if rev % 2 == 0 { "events" } else { "chat" };
            store
                .put_history_item(
                    &format!("item_{rev}"),
                    stream,
                    None,
                    rev,
                    format!("payload-{rev}").as_bytes(),
                )
                .unwrap();
        }

        let p0 = store.get_history_page(Some("chat"), 6, 0, 2).unwrap();
        assert_eq!(p0.items.len(), 2);
        assert_eq!(p0.items[0].item_id, "item_1");
        assert_eq!(p0.items[1].item_id, "item_3");
        assert!(p0.has_more);

        let p1 = store.get_history_page(Some("chat"), 6, 1, 2).unwrap();
        assert_eq!(p1.items.len(), 1);
        assert_eq!(p1.items[0].item_id, "item_5");
        assert!(!p1.has_more);

        // Origin revision 6 excludes item_7.
        let all_p0 = store.get_history_page(None, 6, 0, 10).unwrap();
        assert_eq!(all_p0.items.len(), 6);
        assert!(!all_p0.has_more);
    }

    #[test]
    fn attachment_chunking_respects_64kib_wire_limit_and_reassembles() {
        let store = SkydiveStore::open_in_memory().unwrap();
        let raw: Vec<u8> = (0..150_000usize).map(|i| (i % 251) as u8).collect();
        store
            .put_history_blob("att_1", "image/png", None, 1, &raw)
            .unwrap();

        let chunks = store
            .get_attachment_chunks("att_1", "tx_1", MAX_DATA_CHANNEL_EVENT_BYTES)
            .unwrap();
        assert!(chunks.len() >= 3);

        let mut reassembled = Vec::new();
        let mut concat_b64 = String::new();
        for (i, ev) in chunks.iter().enumerate() {
            let encoded = encode_event(ev).unwrap();
            assert!(encoded.len() <= MAX_DATA_CHANNEL_EVENT_BYTES);
            match ev {
                ServerEvent::MemoryAttachmentChunk {
                    transfer_id,
                    attachment_id,
                    index,
                    count,
                    data,
                } => {
                    assert_eq!(transfer_id, "tx_1");
                    assert_eq!(attachment_id, "att_1");
                    assert_eq!(*index, i as u32);
                    assert_eq!(*count, chunks.len() as u32);
                    reassembled.extend_from_slice(&BASE64.decode(data).unwrap());
                    concat_b64.push_str(data);
                }
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert_eq!(reassembled, raw);
        assert_eq!(BASE64.decode(&concat_b64).unwrap(), raw);
    }

    #[test]
    fn domain2_rtc_reservation_encrypts_expires_and_binds_slot() {
        let store = SkydiveStore::open_in_memory().unwrap();
        let master = generate_master_key();
        let rtc_seal = HkdfAesGcmSeal::for_webrtc_reservation(&master, None).unwrap();
        let wrong_domain = HkdfAesGcmSeal::for_server_sealed(&master, None).unwrap();

        store
            .save_rtc_reservation("primary", 5_000, b"v=0\r\no=skydive", &rtc_seal)
            .unwrap();

        let loaded = store
            .load_rtc_reservation("primary", 4_999, &rtc_seal)
            .unwrap()
            .unwrap();
        assert_eq!(loaded.sdp_answer, b"v=0\r\no=skydive");

        // Expired at timestamp == expires_at_ms.
        assert!(store
            .load_rtc_reservation("primary", 5_000, &rtc_seal)
            .unwrap()
            .is_none());

        // Wrong HKDF domain cannot decrypt Domain 2 blob.
        assert!(store
            .load_rtc_reservation("primary", 1_000, &wrong_domain)
            .is_err());

        assert_eq!(store.purge_expired_rtc_reservations(5_000).unwrap(), 1);
        assert!(!store.delete_rtc_reservation("primary").unwrap());
    }
}
