use crate::MediaError;
use serde::{Deserialize, Serialize};

/// H.264 NAL unit type for Supplemental Enhancement Information (SEI).
pub const NAL_TYPE_SEI: u8 = 6;
/// H.264 NAL unit type for Sequence Parameter Set (SPS).
pub const NAL_TYPE_SPS: u8 = 7;
/// H.264 NAL unit type for Picture Parameter Set (PPS).
pub const NAL_TYPE_PPS: u8 = 8;
/// H.264 NAL unit type for Access Unit Delimiter (AUD).
pub const NAL_TYPE_AUD: u8 = 9;

/// SEI `payloadType` for User Data Unregistered (ISO/IEC 14496-10 Annex D).
pub const SEI_PAYLOAD_TYPE_USER_DATA_UNREGISTERED: u32 = 5;

/// Sentinel value stored in `TimingSei::display_time_us` when display presentation time is absent.
pub const DISPLAY_TIME_MISSING_SENTINEL: i64 = i64::MIN;

/// Clean-room 16-byte UUID identifying `TimingSei` user data unregistered payloads.
pub const TIMING_SEI_UUID: [u8; 16] = [
    0x53, 0x4B, 0x59, 0x44, 0x54, 0x49, 0x4D, 0x45, 0x8A, 0x11, 0x4D, 0x59, 0x53, 0x4B, 0x59, 0x01,
];

/// Clean-room 16-byte UUID identifying `ViewSei` user data unregistered payloads.
pub const VIEW_SEI_UUID: [u8; 16] = [
    0x53, 0x4B, 0x59, 0x44, 0x56, 0x49, 0x45, 0x57, 0x8A, 0x11, 0x4D, 0x59, 0x53, 0x4B, 0x59, 0x02,
];

/// Serialized byte length of `TimingSei` payload after the 16-byte UUID.
pub const TIMING_SEI_BODY_LEN: usize = 24;
/// Serialized byte length of `ViewSei` payload after the 16-byte UUID.
pub const VIEW_SEI_BODY_LEN: usize = 10;

/// Frame timing metadata carried inside an independent H.264 User Data Unregistered SEI NALU.
///
/// Big-endian layout after 16-byte UUID (`24` bytes):
/// - `ntp_pts: u64` (offset 0)
/// - `submit_mono_us: u64` (offset 8)
/// - `display_time_us: i64` (offset 16, `i64::MIN` sentinel when missing)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimingSei {
    pub ntp_pts: u64,
    pub submit_mono_us: u64,
    pub display_time_us: i64,
}

impl TimingSei {
    pub fn new(ntp_pts: u64, submit_mono_us: u64, display_time_us: Option<i64>) -> Self {
        Self {
            ntp_pts,
            submit_mono_us,
            display_time_us: display_time_us.unwrap_or(DISPLAY_TIME_MISSING_SENTINEL),
        }
    }

    pub fn display_time_opt(&self) -> Option<i64> {
        if self.display_time_us == DISPLAY_TIME_MISSING_SENTINEL {
            None
        } else {
            Some(self.display_time_us)
        }
    }

    pub fn encode_body(&self) -> [u8; TIMING_SEI_BODY_LEN] {
        let mut buf = [0u8; TIMING_SEI_BODY_LEN];
        buf[0..8].copy_from_slice(&self.ntp_pts.to_be_bytes());
        buf[8..16].copy_from_slice(&self.submit_mono_us.to_be_bytes());
        buf[16..24].copy_from_slice(&self.display_time_us.to_be_bytes());
        buf
    }

    pub fn decode_body(bytes: &[u8]) -> Result<Self, MediaError> {
        if bytes.len() != TIMING_SEI_BODY_LEN {
            return Err(MediaError::Sei(format!(
                "invalid TimingSei body length: expected {TIMING_SEI_BODY_LEN}, got {}",
                bytes.len()
            )));
        }
        let ntp_pts = u64::from_be_bytes(bytes[0..8].try_into().unwrap());
        let submit_mono_us = u64::from_be_bytes(bytes[8..16].try_into().unwrap());
        let display_time_us = i64::from_be_bytes(bytes[16..24].try_into().unwrap());
        Ok(Self {
            ntp_pts,
            submit_mono_us,
            display_time_us,
        })
    }

    /// Encodes this timing payload into a complete Annex-B SEI NALU (with 4-byte start code).
    pub fn to_annex_b_nalu(&self) -> Vec<u8> {
        encode_user_data_sei_nalu(&TIMING_SEI_UUID, &self.encode_body())
    }
}

/// Active display view and cursor metadata carried inside an independent SEI NALU.
///
/// Big-endian layout after 16-byte UUID (`10` bytes):
/// - `view: u8` (`1..=255`)
/// - `cursor_display: u8` (`0..=255`)
/// - `cursor_x: i32` (offset 2)
/// - `cursor_y: i32` (offset 6)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewSei {
    pub view: u8,
    pub cursor_display: u8,
    pub cursor_x: i32,
    pub cursor_y: i32,
}

impl ViewSei {
    pub fn new(view: u8, cursor_display: u8, cursor_x: i32, cursor_y: i32) -> Result<Self, MediaError> {
        if view == 0 {
            return Err(MediaError::Sei("ViewSei view index must be in 1..=255".into()));
        }
        Ok(Self {
            view,
            cursor_display,
            cursor_x,
            cursor_y,
        })
    }

    pub fn encode_body(&self) -> [u8; VIEW_SEI_BODY_LEN] {
        let mut buf = [0u8; VIEW_SEI_BODY_LEN];
        buf[0] = self.view;
        buf[1] = self.cursor_display;
        buf[2..6].copy_from_slice(&self.cursor_x.to_be_bytes());
        buf[6..10].copy_from_slice(&self.cursor_y.to_be_bytes());
        buf
    }

    pub fn decode_body(bytes: &[u8]) -> Result<Self, MediaError> {
        if bytes.len() != VIEW_SEI_BODY_LEN {
            return Err(MediaError::Sei(format!(
                "invalid ViewSei body length: expected {VIEW_SEI_BODY_LEN}, got {}",
                bytes.len()
            )));
        }
        let view = bytes[0];
        if view == 0 {
            return Err(MediaError::Sei("decoded ViewSei has invalid view index 0".into()));
        }
        let cursor_display = bytes[1];
        let cursor_x = i32::from_be_bytes(bytes[2..6].try_into().unwrap());
        let cursor_y = i32::from_be_bytes(bytes[6..10].try_into().unwrap());
        Ok(Self {
            view,
            cursor_display,
            cursor_x,
            cursor_y,
        })
    }

    /// Encodes this view payload into a complete Annex-B SEI NALU (with 4-byte start code).
    pub fn to_annex_b_nalu(&self) -> Vec<u8> {
        encode_user_data_sei_nalu(&VIEW_SEI_UUID, &self.encode_body())
    }
}

/// An unrecognized H.264 User Data Unregistered SEI payload encountered during scanning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserDataUnregisteredSei {
    pub uuid: [u8; 16],
    pub payload: Vec<u8>,
}

/// All SEI metadata extracted from scanning every NALU in an Annex-B Access Unit.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedSeis {
    pub timing: Option<TimingSei>,
    pub view: Option<ViewSei>,
    pub all_timing: Vec<TimingSei>,
    pub all_views: Vec<ViewSei>,
    pub unknown_user_data: Vec<UserDataUnregisteredSei>,
    pub other_sei_types: Vec<u32>,
    pub sei_nalu_count: usize,
}

/// View over a single NALU inside an H.264 Annex-B byte stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnnexBNalu<'a> {
    /// Byte offset where this NALU's start code (`00 00 01` or `00 00 00 01`) begins.
    pub start_code_offset: usize,
    /// Length of the start code (`3` or `4`).
    pub start_code_len: usize,
    /// Byte offset immediately following this NALU (start of the next NALU or end of buffer).
    pub end_offset: usize,
    /// NALU bytes beginning with the 1-byte NAL header (excluding start code).
    pub data: &'a [u8],
}

impl<'a> AnnexBNalu<'a> {
    pub fn header(&self) -> Option<u8> {
        self.data.first().copied()
    }

    pub fn nal_type(&self) -> Option<u8> {
        self.data.first().map(|b| b & 0x1F)
    }

    pub fn nal_ref_idc(&self) -> Option<u8> {
        self.data.first().map(|b| (b >> 5) & 0x03)
    }
}

/// Finds the next Annex-B start code (`00 00 00 01` or `00 00 01`) at or after `from`.
/// Returns `(offset, start_code_len)`.
pub fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    let len = data.len();
    while i + 3 <= len {
        if data[i] == 0x00 && data[i + 1] == 0x00 {
            if i + 4 <= len && data[i + 2] == 0x00 && data[i + 3] == 0x01 {
                return Some((i, 4));
            }
            if data[i + 2] == 0x01 {
                return Some((i, 3));
            }
        }
        i += 1;
    }
    None
}

/// Iterator over all NALUs in an H.264 Annex-B Access Unit.
/// Handles both 3-byte (`00 00 01`) and 4-byte (`00 00 00 01`) start codes.
pub struct AnnexBNaluIter<'a> {
    buf: &'a [u8],
    cursor: usize,
}

impl<'a> Iterator for AnnexBNaluIter<'a> {
    type Item = AnnexBNalu<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let (sc_off, sc_len) = find_start_code(self.buf, self.cursor)?;
        let payload_start = sc_off + sc_len;
        let next_sc = find_start_code(self.buf, payload_start);
        let end_offset = match next_sc {
            Some((next_off, _)) => next_off,
            None => self.buf.len(),
        };
        self.cursor = end_offset;
        Some(AnnexBNalu {
            start_code_offset: sc_off,
            start_code_len: sc_len,
            end_offset,
            data: &self.buf[payload_start..end_offset],
        })
    }
}

/// Returns an iterator over every NALU in an Annex-B Access Unit.
pub fn iter_annex_b_nalus(au: &[u8]) -> AnnexBNaluIter<'_> {
    AnnexBNaluIter { buf: au, cursor: 0 }
}

/// Applies H.264 RBSP-to-EBSP emulation prevention escaping:
/// inserts `0x03` before any `0x00`, `0x01`, `0x02`, or `0x03` preceded by two `0x00` bytes.
pub fn escape_rbsp_to_ebsp(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 32 + 4);
    let mut zeros = 0usize;
    for &b in rbsp {
        if zeros >= 2 && b <= 0x03 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        if b == 0x00 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

/// Removes H.264 EBSP emulation prevention bytes (`00 00 03 -> 00 00`).
pub fn unescape_ebsp_to_rbsp(ebsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ebsp.len());
    let mut zeros = 0usize;
    for &b in ebsp {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(b);
        if b == 0x00 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

fn push_sei_varint(out: &mut Vec<u8>, mut value: usize) {
    while value >= 0xFF {
        out.push(0xFF);
        value -= 0xFF;
    }
    out.push(value as u8);
}

fn read_sei_varint(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let mut sum = 0u32;
    loop {
        let &b = buf.get(*pos)?;
        *pos += 1;
        sum = sum.checked_add(b as u32)?;
        if b != 0xFF {
            return Some(sum);
        }
    }
}

/// Encodes a single independent User Data Unregistered SEI NALU with 4-byte Annex-B start code.
pub fn encode_user_data_sei_nalu(uuid: &[u8; 16], body: &[u8]) -> Vec<u8> {
    let mut rbsp = Vec::with_capacity(2 + 16 + body.len() + 2);
    push_sei_varint(&mut rbsp, SEI_PAYLOAD_TYPE_USER_DATA_UNREGISTERED as usize);
    push_sei_varint(&mut rbsp, 16 + body.len());
    rbsp.extend_from_slice(uuid);
    rbsp.extend_from_slice(body);
    rbsp.push(0x80); // rbsp_trailing_bits

    let ebsp = escape_rbsp_to_ebsp(&rbsp);
    let mut nalu = Vec::with_capacity(5 + ebsp.len());
    nalu.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, NAL_TYPE_SEI]);
    nalu.extend_from_slice(&ebsp);
    nalu
}

/// Injects one independent `TimingSei` NALU and an optional independent `ViewSei` NALU
/// into an H.264 Annex-B Access Unit.
///
/// The SEI NALUs are placed after any leading AUD/SPS/PPS NALUs and before the first slice
/// (or other) NALU, matching H.264 Access Unit ordering.
pub fn inject_dual_sei(au: &[u8], timing: &TimingSei, view: Option<&ViewSei>) -> Vec<u8> {
    let timing_nalu = timing.to_annex_b_nalu();
    let view_nalu = view.map(ViewSei::to_annex_b_nalu);

    let mut insert_at = 0usize;
    for nalu in iter_annex_b_nalus(au) {
        match nalu.nal_type() {
            Some(NAL_TYPE_AUD) | Some(NAL_TYPE_SPS) | Some(NAL_TYPE_PPS) => {
                insert_at = nalu.end_offset;
            }
            _ => {
                insert_at = nalu.start_code_offset;
                break;
            }
        }
    }

    let extra_len = timing_nalu.len() + view_nalu.as_ref().map_or(0, Vec::len);
    let mut out = Vec::with_capacity(au.len() + extra_len);
    out.extend_from_slice(&au[..insert_at]);
    out.extend_from_slice(&timing_nalu);
    if let Some(ref vn) = view_nalu {
        out.extend_from_slice(vn);
    }
    out.extend_from_slice(&au[insert_at..]);
    out
}

/// Scans every NALU in an H.264 Annex-B Access Unit and extracts all SEI payloads.
///
/// Unlike naive parsers, this never stops after the first SEI NALU.
pub fn extract_all_seis(au: &[u8]) -> ParsedSeis {
    let mut parsed = ParsedSeis::default();

    for nalu in iter_annex_b_nalus(au) {
        if nalu.nal_type() != Some(NAL_TYPE_SEI) || nalu.data.len() <= 1 {
            continue;
        }
        parsed.sei_nalu_count += 1;
        let rbsp = unescape_ebsp_to_rbsp(&nalu.data[1..]);
        let mut pos = 0usize;

        while pos < rbsp.len() {
            // Stop at rbsp_trailing_bits (0x80) or trailing zero alignment padding.
            if rbsp[pos] == 0x80 {
                break;
            }
            if rbsp[pos..].iter().all(|&b| b == 0x00) {
                break;
            }

            let Some(payload_type) = read_sei_varint(&rbsp, &mut pos) else {
                break;
            };
            let Some(payload_size) = read_sei_varint(&rbsp, &mut pos) else {
                break;
            };
            let size = payload_size as usize;
            let Some(end) = pos.checked_add(size) else {
                break;
            };
            if end > rbsp.len() {
                break;
            }
            let payload = &rbsp[pos..end];
            pos = end;

            if payload_type == SEI_PAYLOAD_TYPE_USER_DATA_UNREGISTERED && payload.len() >= 16 {
                let mut uuid = [0u8; 16];
                uuid.copy_from_slice(&payload[..16]);
                let body = &payload[16..];

                if uuid == TIMING_SEI_UUID {
                    if let Ok(t) = TimingSei::decode_body(body) {
                        if parsed.timing.is_none() {
                            parsed.timing = Some(t);
                        }
                        parsed.all_timing.push(t);
                        continue;
                    }
                } else if uuid == VIEW_SEI_UUID {
                    if let Ok(v) = ViewSei::decode_body(body) {
                        if parsed.view.is_none() {
                            parsed.view = Some(v);
                        }
                        parsed.all_views.push(v);
                        continue;
                    }
                }

                parsed.unknown_user_data.push(UserDataUnregisteredSei {
                    uuid,
                    payload: body.to_vec(),
                });
            } else {
                parsed.other_sei_types.push(payload_type);
            }
        }
    }

    parsed
}

/// Removes all SEI NALUs (`nal_unit_type == 6`) from an H.264 Annex-B Access Unit,
/// preserving all other NALUs and their original start codes verbatim.
pub fn strip_sei_nalus(au: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(au.len());
    let mut saw_any = false;
    for nalu in iter_annex_b_nalus(au) {
        if !saw_any && nalu.start_code_offset > 0 {
            out.extend_from_slice(&au[..nalu.start_code_offset]);
        }
        saw_any = true;
        if nalu.nal_type() != Some(NAL_TYPE_SEI) {
            out.extend_from_slice(&au[nalu.start_code_offset..nalu.end_offset]);
        }
    }
    if !saw_any {
        return au.to_vec();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_au() -> Vec<u8> {
        let mut au = Vec::new();
        // AUD with 3-byte start code
        au.extend_from_slice(&[0x00, 0x00, 0x01, NAL_TYPE_AUD, 0xF0]);
        // SPS with 4-byte start code
        au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0xC0, 0x1E]);
        // PPS with 3-byte start code
        au.extend_from_slice(&[0x00, 0x00, 0x01, 0x68, 0xCE, 0x3C, 0x80]);
        // IDR slice with 4-byte start code
        au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x21, 0xA0]);
        au
    }

    #[test]
    fn epb_escape_unescape_handles_all_zero_run_edges() {
        let cases: &[&[u8]] = &[
            &[0x00, 0x00, 0x00],
            &[0x00, 0x00, 0x01],
            &[0x00, 0x00, 0x02],
            &[0x00, 0x00, 0x03],
            &[0x00, 0x00, 0x04],
            &[0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x03],
            &[0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x03, 0x80],
        ];
        for &raw in cases {
            let escaped = escape_rbsp_to_ebsp(raw);
            // Escaped output must never contain 00 00 00, 00 00 01, or 00 00 02.
            for win in escaped.windows(3) {
                assert!(
                    !(win[0] == 0 && win[1] == 0 && win[2] <= 2),
                    "found unescaped sequence {win:?} in {escaped:?} from {raw:?}"
                );
            }
            let unescaped = unescape_ebsp_to_rbsp(&escaped);
            assert_eq!(unescaped.as_slice(), raw);
        }
    }

    #[test]
    fn dual_sei_inject_and_extract_roundtrip_with_epb_patterns() {
        // Craft values containing 00 00 00, 00 00 01, 00 00 02, and 00 00 03 sequences in BE bytes!
        let timing = TimingSei::new(
            0x0000_0001_0000_0200,
            0x0000_0300_0000_0000,
            Some(0x0000_0100_0002_0003),
        );
        let view = ViewSei::new(2, 1, -1234, 0x0000_0102).unwrap();

        let au = sample_au();
        let injected = inject_dual_sei(&au, &timing, Some(&view));

        // Verify two independent SEI NALUs exist (type 6) between PPS and IDR.
        let types: Vec<u8> = iter_annex_b_nalus(&injected)
            .filter_map(|n| n.nal_type())
            .collect();
        assert_eq!(types, vec![9, 7, 8, 6, 6, 5]);

        // Verify full multi-NALU scan recovers both payloads identically.
        let parsed = extract_all_seis(&injected);
        assert_eq!(parsed.sei_nalu_count, 2);
        assert_eq!(parsed.timing, Some(timing));
        assert_eq!(parsed.view, Some(view));
        assert_eq!(parsed.timing.unwrap().display_time_opt(), Some(0x0000_0100_0002_0003));
        assert!(parsed.unknown_user_data.is_empty());

        // Verify strip restores exact original AU byte-for-byte.
        let stripped = strip_sei_nalus(&injected);
        assert_eq!(stripped, au);
    }

    #[test]
    fn timing_sei_missing_display_time_sentinel() {
        let timing = TimingSei::new(42, 999, None);
        assert_eq!(timing.display_time_us, i64::MIN);
        assert_eq!(timing.display_time_opt(), None);

        let au = sample_au();
        let injected = inject_dual_sei(&au, &timing, None);
        let parsed = extract_all_seis(&injected);
        assert_eq!(parsed.sei_nalu_count, 1);
        assert_eq!(parsed.timing, Some(timing));
        assert_eq!(parsed.view, None);
    }

    #[test]
    fn extract_scans_past_unrelated_and_malformed_sei_nalus() {
        let mut au = Vec::new();
        // Leading unrelated SEI payloadType = 0 (buffering period) with 3-byte start code.
        au.extend_from_slice(&[0x00, 0x00, 0x01, NAL_TYPE_SEI, 0x00, 0x01, 0xAA, 0x80]);
        // Second unrelated User Data Unregistered SEI with random UUID.
        let random_uuid = [0xDEu8; 16];
        au.extend_from_slice(&encode_user_data_sei_nalu(&random_uuid, b"hello"));
        // Now TimingSei and ViewSei AFTER both unrelated SEIs and mixed with slice.
        let timing = TimingSei::new(12345, 67890, Some(-50));
        let view = ViewSei::new(3, 2, 100, 200).unwrap();
        au.extend_from_slice(&timing.to_annex_b_nalu());
        au.extend_from_slice(&[0x00, 0x00, 0x01, 0x41, 0x9A, 0x22]); // non-IDR slice
        au.extend_from_slice(&view.to_annex_b_nalu());

        let parsed = extract_all_seis(&au);
        assert_eq!(parsed.sei_nalu_count, 4);
        assert_eq!(parsed.other_sei_types, vec![0]);
        assert_eq!(parsed.unknown_user_data.len(), 1);
        assert_eq!(parsed.unknown_user_data[0].uuid, random_uuid);
        assert_eq!(parsed.unknown_user_data[0].payload, b"hello");
        assert_eq!(parsed.timing, Some(timing));
        assert_eq!(parsed.view, Some(view));

        let stripped = strip_sei_nalus(&au);
        assert_eq!(stripped, vec![0x00, 0x00, 0x01, 0x41, 0x9A, 0x22]);
    }

    #[test]
    fn view_sei_rejects_zero_view() {
        assert!(ViewSei::new(0, 0, 0, 0).is_err());
        let mut bad = ViewSei::new(1, 0, 0, 0).unwrap().encode_body();
        bad[0] = 0;
        assert!(ViewSei::decode_body(&bad).is_err());
    }

    #[test]
    fn annex_b_iterator_handles_3_and_4_byte_start_codes() {
        let au = sample_au();
        let nalus: Vec<(usize, Option<u8>)> = iter_annex_b_nalus(&au)
            .map(|n| (n.start_code_len, n.nal_type()))
            .collect();
        assert_eq!(nalus, vec![(3, Some(9)), (4, Some(7)), (3, Some(8)), (4, Some(5))]);
    }
}
