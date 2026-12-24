use crate::crypto::HkdfAesGcmSeal;
use crate::storage::{SkydiveStore, StorageError};
use std::collections::BTreeMap;
use thiserror::Error;

const BEGIN_PATCH: &str = "*** Begin Patch";
const END_PATCH: &str = "*** End Patch";
const ADD_FILE_PREFIX: &str = "*** Add File: ";
const UPDATE_FILE_PREFIX: &str = "*** Update File: ";
const DELETE_FILE_PREFIX: &str = "*** Delete File: ";
const END_OF_FILE_MARKER: &str = "*** End of File";

#[derive(Debug, Error)]
pub enum VfsError {
    #[error("patch is missing '{BEGIN_PATCH}' header")]
    MissingBeginMarker,
    #[error("patch is missing '{END_PATCH}' footer")]
    MissingEndMarker,
    #[error("invalid patch format: {0}")]
    InvalidPatchFormat(String),
    #[error("invalid virtual file path '{0}'")]
    InvalidPath(String),
    #[error("file already exists: '{0}'")]
    FileAlreadyExists(String),
    #[error("file not found: '{0}'")]
    FileNotFound(String),
    #[error("hunk in '{path}' failed to match expected context near line {near_line}")]
    HunkContextMismatch { path: String, near_line: usize },
    #[error("empty hunk in '{0}'")]
    EmptyHunk(String),
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),
    #[error("crypto error: {0}")]
    Crypto(#[from] crate::crypto::CryptoError),
    #[error("virtual file is not valid UTF-8: '{0}'")]
    InvalidUtf8(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HunkLine {
    Context(String),
    Add(String),
    Remove(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchHunk {
    pub header: Option<String>,
    pub lines: Vec<HunkLine>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchOp {
    AddFile { path: String, content: String },
    UpdateFile { path: String, hunks: Vec<PatchHunk> },
    DeleteFile { path: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedPatch {
    pub ops: Vec<PatchOp>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PatchReport {
    pub added: Vec<String>,
    pub updated: Vec<String>,
    pub deleted: Vec<String>,
}

/// Validates and normalizes a virtual file system path.
/// Rejects empty paths, absolute paths, drive letters, NUL bytes, and `..` traversal.
pub fn normalize_vfs_path(raw: &str) -> Result<String, VfsError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(VfsError::InvalidPath(raw.to_string()));
    }
    let normalized = trimmed.replace('\\', "/");
    if normalized.starts_with('/') || normalized.as_bytes().get(1) == Some(&b':') {
        return Err(VfsError::InvalidPath(raw.to_string()));
    }

    let mut parts = Vec::new();
    for seg in normalized.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(VfsError::InvalidPath(raw.to_string()));
        }
        parts.push(seg);
    }

    if parts.is_empty() {
        return Err(VfsError::InvalidPath(raw.to_string()));
    }
    Ok(parts.join("/"))
}

/// Parses a standard `*** Begin Patch` document into structured operations.
pub fn parse_patch(patch: &str) -> Result<ParsedPatch, VfsError> {
    let lines: Vec<&str> = patch.lines().collect();
    let Some(begin_idx) = lines.iter().position(|l| l.trim() == BEGIN_PATCH) else {
        return Err(VfsError::MissingBeginMarker);
    };

    let mut idx = begin_idx + 1;
    let mut ops = Vec::new();
    let mut saw_end = false;

    while idx < lines.len() {
        let line = lines[idx];
        if line.trim() == END_PATCH {
            saw_end = true;
            break;
        }
        if line.trim().is_empty() {
            idx += 1;
            continue;
        }

        if let Some(raw_path) = line.strip_prefix(ADD_FILE_PREFIX) {
            let path = normalize_vfs_path(raw_path)?;
            idx += 1;
            let mut added_lines = Vec::new();
            while idx < lines.len() {
                let l = lines[idx];
                if l.starts_with("*** ") {
                    break;
                }
                let Some(body) = l.strip_prefix('+') else {
                    return Err(VfsError::InvalidPatchFormat(format!(
                        "Add File line for '{path}' must start with '+': {l}"
                    )));
                };
                added_lines.push(body);
                idx += 1;
            }
            let content = if added_lines.is_empty() {
                String::new()
            } else {
                let mut s = added_lines.join("\n");
                s.push('\n');
                s
            };
            ops.push(PatchOp::AddFile { path, content });
        } else if let Some(raw_path) = line.strip_prefix(UPDATE_FILE_PREFIX) {
            let path = normalize_vfs_path(raw_path)?;
            idx += 1;
            let mut hunks = Vec::new();
            let mut current_hunk: Option<PatchHunk> = None;

            while idx < lines.len() {
                let l = lines[idx];
                if l == END_OF_FILE_MARKER {
                    idx += 1;
                    continue;
                }
                if l.starts_with("*** ") {
                    break;
                }
                if let Some(rest) = l.strip_prefix("@@") {
                    if let Some(h) = current_hunk.take() {
                        hunks.push(h);
                    }
                    let header = rest.trim();
                    current_hunk = Some(PatchHunk {
                        header: if header.is_empty() {
                            None
                        } else {
                            Some(header.to_string())
                        },
                        lines: Vec::new(),
                    });
                    idx += 1;
                    continue;
                }

                let hunk_line = if let Some(body) = l.strip_prefix(' ') {
                    HunkLine::Context(body.to_string())
                } else if let Some(body) = l.strip_prefix('+') {
                    HunkLine::Add(body.to_string())
                } else if let Some(body) = l.strip_prefix('-') {
                    HunkLine::Remove(body.to_string())
                } else if l.is_empty() {
                    HunkLine::Context(String::new())
                } else {
                    return Err(VfsError::InvalidPatchFormat(format!(
                        "unexpected Update File line for '{path}': {l}"
                    )));
                };

                if let Some(ref mut h) = current_hunk {
                    h.lines.push(hunk_line);
                } else {
                    current_hunk = Some(PatchHunk {
                        header: None,
                        lines: vec![hunk_line],
                    });
                }
                idx += 1;
            }

            if let Some(h) = current_hunk.take() {
                hunks.push(h);
            }
            if hunks.is_empty() {
                return Err(VfsError::EmptyHunk(path));
            }
            ops.push(PatchOp::UpdateFile { path, hunks });
        } else if let Some(raw_path) = line.strip_prefix(DELETE_FILE_PREFIX) {
            let path = normalize_vfs_path(raw_path)?;
            ops.push(PatchOp::DeleteFile { path });
            idx += 1;
        } else {
            return Err(VfsError::InvalidPatchFormat(format!(
                "unexpected patch directive: {line}"
            )));
        }
    }

    if !saw_end {
        return Err(VfsError::MissingEndMarker);
    }
    Ok(ParsedPatch { ops })
}

/// Applies parsed `Update File` hunks to `original` text using exact context matching.
pub fn apply_hunks_to_text(
    original: &str,
    path: &str,
    hunks: &[PatchHunk],
) -> Result<String, VfsError> {
    let had_trailing_newline = original.ends_with('\n');
    let mut file_lines: Vec<String> = original.lines().map(str::to_string).collect();
    let mut search_cursor = 0usize;

    for hunk in hunks {
        if hunk.lines.is_empty() {
            return Err(VfsError::EmptyHunk(path.to_string()));
        }

        let old_pattern: Vec<&str> = hunk
            .lines
            .iter()
            .filter_map(|hl| match hl {
                HunkLine::Context(s) | HunkLine::Remove(s) => Some(s.as_str()),
                HunkLine::Add(_) => None,
            })
            .collect();

        let new_replacement: Vec<String> = hunk
            .lines
            .iter()
            .filter_map(|hl| match hl {
                HunkLine::Context(s) | HunkLine::Add(s) => Some(s.clone()),
                HunkLine::Remove(_) => None,
            })
            .collect();

        let match_pos = if old_pattern.is_empty() {
            Some(search_cursor.min(file_lines.len()))
        } else {
            find_subslice(&file_lines, &old_pattern, search_cursor)
                .or_else(|| find_subslice(&file_lines, &old_pattern, 0))
        };

        let Some(pos) = match_pos else {
            return Err(VfsError::HunkContextMismatch {
                path: path.to_string(),
                near_line: search_cursor + 1,
            });
        };

        let end = pos + old_pattern.len();
        file_lines.splice(pos..end, new_replacement.iter().cloned());
        search_cursor = pos + new_replacement.len();
    }

    if file_lines.is_empty() {
        return Ok(String::new());
    }
    let mut result = file_lines.join("\n");
    if had_trailing_newline || !original.is_empty() {
        result.push('\n');
    }
    Ok(result)
}

fn find_subslice(haystack: &[String], needle: &[&str], start: usize) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() || start > haystack.len() - needle.len() {
        return None;
    }
    for pos in start..=haystack.len() - needle.len() {
        if haystack[pos..pos + needle.len()]
            .iter()
            .map(String::as_str)
            .eq(needle.iter().copied())
        {
            return Some(pos);
        }
    }
    None
}

/// Abstract virtual filesystem backing the `*** Begin Patch` engine.
pub trait VirtualFileSystem {
    fn read_file(&self, path: &str) -> Result<Option<String>, VfsError>;
    fn write_file(&mut self, path: &str, content: &str) -> Result<(), VfsError>;
    fn delete_file(&mut self, path: &str) -> Result<bool, VfsError>;

    fn apply_patch(&mut self, patch: &str) -> Result<PatchReport, VfsError> {
        let parsed = parse_patch(patch)?;
        let mut report = PatchReport::default();

        for op in parsed.ops {
            match op {
                PatchOp::AddFile { path, content } => {
                    if self.read_file(&path)?.is_some() {
                        return Err(VfsError::FileAlreadyExists(path));
                    }
                    self.write_file(&path, &content)?;
                    report.added.push(path);
                }
                PatchOp::UpdateFile { path, hunks } => {
                    let Some(original) = self.read_file(&path)? else {
                        return Err(VfsError::FileNotFound(path));
                    };
                    let updated = apply_hunks_to_text(&original, &path, &hunks)?;
                    self.write_file(&path, &updated)?;
                    report.updated.push(path);
                }
                PatchOp::DeleteFile { path } => {
                    if !self.delete_file(&path)? {
                        return Err(VfsError::FileNotFound(path));
                    }
                    report.deleted.push(path);
                }
            }
        }

        Ok(report)
    }
}

/// Simple deterministic in-memory virtual filesystem.
#[derive(Debug, Clone, Default)]
pub struct InMemoryVfs {
    files: BTreeMap<String, String>,
}

impl InMemoryVfs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn list_files(&self) -> Vec<&str> {
        self.files.keys().map(String::as_str).collect()
    }
}

impl VirtualFileSystem for InMemoryVfs {
    fn read_file(&self, path: &str) -> Result<Option<String>, VfsError> {
        let key = normalize_vfs_path(path)?;
        Ok(self.files.get(&key).cloned())
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), VfsError> {
        let key = normalize_vfs_path(path)?;
        self.files.insert(key, content.to_string());
        Ok(())
    }

    fn delete_file(&mut self, path: &str) -> Result<bool, VfsError> {
        let key = normalize_vfs_path(path)?;
        Ok(self.files.remove(&key).is_some())
    }
}

/// SQLite-backed Server-Sealed virtual filesystem operating directly on `SkydiveStore::files`.
pub struct SealedStoreVfs<'a> {
    store: &'a SkydiveStore,
    seal: &'a HkdfAesGcmSeal,
}

impl<'a> SealedStoreVfs<'a> {
    pub fn new(store: &'a SkydiveStore, seal: &'a HkdfAesGcmSeal) -> Self {
        Self { store, seal }
    }
}

impl VirtualFileSystem for SealedStoreVfs<'_> {
    fn read_file(&self, path: &str) -> Result<Option<String>, VfsError> {
        let key = normalize_vfs_path(path)?;
        let Some(rec) = self.store.get_file(&key)? else {
            return Ok(None);
        };
        let plain = self.seal.unseal_with_aad(&rec.sealed_content, key.as_bytes())?;
        let text = String::from_utf8(plain).map_err(|_| VfsError::InvalidUtf8(key))?;
        Ok(Some(text))
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), VfsError> {
        let key = normalize_vfs_path(path)?;
        let current_rev = self.store.get_file(&key)?.map(|r| r.revision);
        let next_rev = current_rev.unwrap_or(0) + 1;
        let sealed = self.seal.seal_with_aad(content.as_bytes(), key.as_bytes())?;
        self.store
            .put_file(&key, current_rev, next_rev, &sealed)?;
        Ok(())
    }

    fn delete_file(&mut self, path: &str) -> Result<bool, VfsError> {
        let key = normalize_vfs_path(path)?;
        let current_rev = self.store.get_file(&key)?.map(|r| r.revision);
        if current_rev.is_none() {
            return Ok(false);
        }
        Ok(self.store.delete_file(&key, current_rev)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::generate_master_key;

    #[test]
    fn patch_add_update_and_delete_in_memory() {
        let mut vfs = InMemoryVfs::new();
        let patch = "\
*** Begin Patch
*** Add File: notes/hello.txt
+line 1
+line 2
+line 3
*** Update File: notes/hello.txt
@@ section
 line 1
-line 2
+line TWO
+line TWO.5
 line 3
*** Add File: notes/temp.txt
+remove me
*** Delete File: notes/temp.txt
*** End Patch";

        let report = vfs.apply_patch(patch).unwrap();
        assert_eq!(report.added, vec!["notes/hello.txt", "notes/temp.txt"]);
        assert_eq!(report.updated, vec!["notes/hello.txt"]);
        assert_eq!(report.deleted, vec!["notes/temp.txt"]);
        assert_eq!(
            vfs.read_file("notes/hello.txt").unwrap().as_deref(),
            Some("line 1\nline TWO\nline TWO.5\nline 3\n")
        );
        assert!(vfs.read_file("notes/temp.txt").unwrap().is_none());
    }

    #[test]
    fn patch_hunk_context_mismatch_errors_cleanly() {
        let mut vfs = InMemoryVfs::new();
        vfs.write_file("a.txt", "alpha\nbeta\ngamma\n").unwrap();

        let bad_patch = "\
*** Begin Patch
*** Update File: a.txt
@@ hunk
 alpha
-DOES_NOT_EXIST
+delta
 gamma
*** End Patch";

        let err = vfs.apply_patch(bad_patch).unwrap_err();
        assert!(matches!(err, VfsError::HunkContextMismatch { .. }));
        // File must remain unchanged on failure.
        assert_eq!(vfs.read_file("a.txt").unwrap().as_deref(), Some("alpha\nbeta\ngamma\n"));
    }

    #[test]
    fn patch_rejects_traversal_and_missing_markers() {
        assert!(matches!(
            normalize_vfs_path("../etc/passwd"),
            Err(VfsError::InvalidPath(_))
        ));
        assert!(matches!(
            parse_patch("*** Add File: a.txt\n+hi\n*** End Patch"),
            Err(VfsError::MissingBeginMarker)
        ));
        assert!(matches!(
            parse_patch("*** Begin Patch\n*** Add File: a.txt\n+hi"),
            Err(VfsError::MissingEndMarker)
        ));
    }

    #[test]
    fn sealed_store_vfs_roundtrips_encrypted_files() {
        let store = SkydiveStore::open_in_memory().unwrap();
        let master = generate_master_key();
        let seal = HkdfAesGcmSeal::for_server_sealed(&master, None).unwrap();
        let mut vfs = SealedStoreVfs::new(&store, &seal);

        let patch = "\
*** Begin Patch
*** Add File: workspace/plan.md
+# Plan
+- Step 1
*** End Patch";
        vfs.apply_patch(patch).unwrap();

        // Confirm SQLite contains ciphertext, not plaintext.
        let raw = store.get_file("workspace/plan.md").unwrap().unwrap();
        assert_eq!(raw.revision, 1);
        assert!(!String::from_utf8_lossy(&raw.sealed_content).contains("# Plan"));

        let update = "\
*** Begin Patch
*** Update File: workspace/plan.md
@@
 # Plan
 - Step 1
+- Step 2
*** End Patch";
        vfs.apply_patch(update).unwrap();

        let updated_raw = store.get_file("workspace/plan.md").unwrap().unwrap();
        assert_eq!(updated_raw.revision, 2);
        assert_eq!(
            vfs.read_file("workspace/plan.md").unwrap().as_deref(),
            Some("# Plan\n- Step 1\n- Step 2\n")
        );

        let del = "\
*** Begin Patch
*** Delete File: workspace/plan.md
*** End Patch";
        vfs.apply_patch(del).unwrap();
        assert!(vfs.read_file("workspace/plan.md").unwrap().is_none());
    }
}
