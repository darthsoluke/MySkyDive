use crate::sei::DISPLAY_TIME_MISSING_SENTINEL;
use crate::MediaError;
use serde::{Deserialize, Serialize};
use skydive_protocol::{now_ntp_ms, DisplayBounds, DisplayInfo, RECENT_FRAME_HISTORY_LEN};
use std::collections::{BTreeMap, VecDeque};
use std::sync::OnceLock;
use std::time::Instant;

static MONO_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Returns monotonic microseconds elapsed since this process first queried the media clock.
pub fn monotonic_us() -> u64 {
    MONO_EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// Captured display frame stored as tightly packed BGRA pixels (`width * height * 4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameBuffer {
    pub display_index: u8,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    pub ntp_ms: u64,
    pub submit_mono_us: u64,
    /// Display presentation timestamp in microseconds, or `i64::MIN` sentinel when missing.
    pub display_time_us: i64,
    /// Display-local pixel coordinate of the cursor if currently on this display.
    pub cursor_pos: Option<(i32, i32)>,
}

impl FrameBuffer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        display_index: u8,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
        ntp_ms: u64,
        submit_mono_us: u64,
        display_time_us: Option<i64>,
        cursor_pos: Option<(i32, i32)>,
    ) -> Result<Self, MediaError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MediaError::InvalidDimensions {
                width,
                height,
                reason: "frame buffer size overflow".into(),
            })?;
        if pixels.len() != expected {
            return Err(MediaError::InvalidBufferSize {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            display_index,
            width,
            height,
            pixels,
            ntp_ms,
            submit_mono_us,
            display_time_us: display_time_us.unwrap_or(DISPLAY_TIME_MISSING_SENTINEL),
            cursor_pos,
        })
    }

    pub fn display_time_opt(&self) -> Option<i64> {
        if self.display_time_us == DISPLAY_TIME_MISSING_SENTINEL {
            None
        } else {
            Some(self.display_time_us)
        }
    }
}

/// Common interface implemented by DXGI, GDI fallback, and synthetic screen capturers.
pub trait ScreenCapturer {
    fn capture_displays(&mut self) -> Result<Vec<FrameBuffer>, MediaError>;
    fn list_displays(&self) -> Vec<DisplayInfo>;
}

/// Timestamp record retained in `FrameRingBuffer` for `stale_context` matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameTimestampEntry {
    pub sequence: u64,
    pub display_index: u8,
    pub ntp_ms: u64,
    pub submit_mono_us: u64,
    pub display_time_us: i64,
}

/// Latest-frame ring buffer retaining up to `RECENT_FRAME_HISTORY_LEN` (1024) capture
/// timestamps for `stale_context` detection and on-demand latest-frame fetch.
#[derive(Debug, Clone)]
pub struct FrameRingBuffer {
    capacity: usize,
    next_seq: u64,
    latest: Option<FrameBuffer>,
    latest_by_display: BTreeMap<u8, FrameBuffer>,
    history: VecDeque<FrameTimestampEntry>,
}

impl Default for FrameRingBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameRingBuffer {
    pub fn new() -> Self {
        Self::with_capacity(RECENT_FRAME_HISTORY_LEN)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            next_seq: 1,
            latest: None,
            latest_by_display: BTreeMap::new(),
            history: VecDeque::with_capacity(cap.min(1024)),
        }
    }

    pub fn push(&mut self, frame: FrameBuffer) -> FrameTimestampEntry {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);

        let entry = FrameTimestampEntry {
            sequence: seq,
            display_index: frame.display_index,
            ntp_ms: frame.ntp_ms,
            submit_mono_us: frame.submit_mono_us,
            display_time_us: frame.display_time_us,
        };

        if self.history.len() == self.capacity {
            self.history.pop_front();
        }
        self.history.push_back(entry);
        self.latest_by_display
            .insert(frame.display_index, frame.clone());
        self.latest = Some(frame);
        entry
    }

    pub fn latest(&self) -> Option<&FrameBuffer> {
        self.latest.as_ref()
    }

    pub fn latest_cloned(&self) -> Option<FrameBuffer> {
        self.latest.clone()
    }

    pub fn latest_for_display(&self, display_index: u8) -> Option<&FrameBuffer> {
        self.latest_by_display.get(&display_index)
    }

    pub fn contains_ntp_ms(&self, ntp_ms: u64) -> bool {
        self.history.iter().any(|e| e.ntp_ms == ntp_ms)
    }

    pub fn find_by_ntp_ms(&self, ntp_ms: u64) -> Option<FrameTimestampEntry> {
        self.history
            .iter()
            .rev()
            .find(|e| e.ntp_ms == ntp_ms)
            .copied()
    }

    /// Returns `true` when `input_video_capture_ntp_ms` is no longer present in the
    /// retained timestamp history (used for `stale_context` matching).
    pub fn is_stale_context(&self, input_video_capture_ntp_ms: u64) -> bool {
        !self.contains_ntp_ms(input_video_capture_ntp_ms)
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    pub fn history_capacity(&self) -> usize {
        self.capacity
    }

    pub fn oldest_timestamp(&self) -> Option<FrameTimestampEntry> {
        self.history.front().copied()
    }

    pub fn newest_timestamp(&self) -> Option<FrameTimestampEntry> {
        self.history.back().copied()
    }

    pub fn recent_timestamps(&self) -> impl Iterator<Item = &FrameTimestampEntry> {
        self.history.iter()
    }

    pub fn clear(&mut self) {
        self.latest = None;
        self.latest_by_display.clear();
        self.history.clear();
    }
}

/// Deterministic animated BGRA capturer for headless tests and benchmarks.
#[derive(Debug, Clone)]
pub struct SyntheticCapturer {
    displays: Vec<DisplayInfo>,
    frame_counter: u64,
    cursor_display: u8,
    cursor_pos: (i32, i32),
}

impl SyntheticCapturer {
    pub fn new(displays: Vec<DisplayInfo>) -> Self {
        let cursor_display = displays.first().map(|d| d.index).unwrap_or(1);
        let cursor_pos = displays
            .first()
            .map(|d| ((d.pixel_width / 2) as i32, (d.pixel_height / 2) as i32))
            .unwrap_or((0, 0));
        Self {
            displays,
            frame_counter: 0,
            cursor_display,
            cursor_pos,
        }
    }

    pub fn single_display(width: u32, height: u32) -> Self {
        Self::new(vec![DisplayInfo {
            index: 1,
            name: "SYNTHETIC-1".into(),
            bounds: DisplayBounds {
                x: 0.0,
                y: 0.0,
                width: width as f64,
                height: height as f64,
            },
            pixel_width: width,
            pixel_height: height,
            scale_factor: 1.0,
            is_primary: true,
        }])
    }

    pub fn dual_display(w1: u32, h1: u32, w2: u32, h2: u32) -> Self {
        Self::new(vec![
            DisplayInfo {
                index: 1,
                name: "SYNTHETIC-1".into(),
                bounds: DisplayBounds {
                    x: 0.0,
                    y: 0.0,
                    width: w1 as f64,
                    height: h1 as f64,
                },
                pixel_width: w1,
                pixel_height: h1,
                scale_factor: 1.0,
                is_primary: true,
            },
            DisplayInfo {
                index: 2,
                name: "SYNTHETIC-2".into(),
                bounds: DisplayBounds {
                    x: w1 as f64,
                    y: 0.0,
                    width: w2 as f64,
                    height: h2 as f64,
                },
                pixel_width: w2,
                pixel_height: h2,
                scale_factor: 1.0,
                is_primary: false,
            },
        ])
    }

    pub fn set_cursor(&mut self, display_index: u8, x: i32, y: i32) {
        self.cursor_display = display_index;
        self.cursor_pos = (x, y);
    }

    pub fn frame_counter(&self) -> u64 {
        self.frame_counter
    }
}

impl ScreenCapturer for SyntheticCapturer {
    fn capture_displays(&mut self) -> Result<Vec<FrameBuffer>, MediaError> {
        if self.displays.is_empty() {
            return Err(MediaError::EmptyDisplayList);
        }
        let seq = self.frame_counter;
        self.frame_counter = self.frame_counter.saturating_add(1);
        let ntp_ms = now_ntp_ms();
        let mono_us = monotonic_us();

        let mut frames = Vec::with_capacity(self.displays.len());
        for d in &self.displays {
            let w = d.pixel_width.max(1);
            let h = d.pixel_height.max(1);
            let mut pixels = vec![0u8; (w as usize) * (h as usize) * 4];
            let base_hue = (d.index as usize * 53) & 0xFF;
            let bar_x = ((seq * 7) as u32) % w;

            for y in 0..h {
                let row_off = y as usize * w as usize * 4;
                let g = ((y * 255) / h.max(1)) as u8;
                for x in 0..w {
                    let off = row_off + x as usize * 4;
                    let is_bar = x == bar_x || x + 1 == bar_x;
                    if is_bar {
                        pixels[off] = 255;
                        pixels[off + 1] = 255;
                        pixels[off + 2] = 255;
                        pixels[off + 3] = 255;
                    } else {
                        let r = (((x * 255) / w.max(1)) as usize + seq as usize * 3) as u8;
                        let b = (base_hue as u8).wrapping_add((seq & 0xFF) as u8);
                        pixels[off] = b;
                        pixels[off + 1] = g;
                        pixels[off + 2] = r;
                        pixels[off + 3] = 255;
                    }
                }
            }

            let cursor_pos = if d.index == self.cursor_display {
                Some(self.cursor_pos)
            } else {
                None
            };

            frames.push(FrameBuffer::new(
                d.index,
                w,
                h,
                pixels,
                ntp_ms,
                mono_us,
                Some(mono_us as i64),
                cursor_pos,
            )?);
        }
        Ok(frames)
    }

    fn list_displays(&self) -> Vec<DisplayInfo> {
        self.displays.clone()
    }
}

// ============================================================================
// Windows DXGI Desktop Duplication & GDI BitBlt Capturers
// ============================================================================

#[cfg(windows)]
mod win_capture {
    use super::*;
    use std::ffi::c_void;
    use windows::core::Interface;
    use windows::Win32::Foundation::{BOOL, LPARAM, POINT, RECT};
    use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
        D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
        D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
    };
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1, IDXGIOutput1, IDXGIOutputDuplication,
        IDXGIResource, DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
    };
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject,
        EnumDisplayMonitors, GetDC, GetDIBits, GetMonitorInfoW, ReleaseDC, SelectObject,
        BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, HDC, HMONITOR, MONITORINFOEXW,
        SRCCOPY,
    };
    use windows::Win32::UI::WindowsAndMessaging::{GetCursorPos, MONITORINFOF_PRIMARY};

    struct RawMonitor {
        name: String,
        rect: RECT,
        is_primary: bool,
    }

    unsafe extern "system" fn enum_monitor_proc(
        hmonitor: HMONITOR,
        _hdc: HDC,
        _rect: *mut RECT,
        lparam: LPARAM,
    ) -> BOOL {
        let out = &mut *(lparam.0 as *mut Vec<RawMonitor>);
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
        if GetMonitorInfoW(hmonitor, &mut info.monitorInfo as *mut _ as *mut _).as_bool() {
            let nul_pos = info
                .szDevice
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(info.szDevice.len());
            let name = String::from_utf16_lossy(&info.szDevice[..nul_pos]);
            let is_primary = (info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY) != 0;
            out.push(RawMonitor {
                name,
                rect: info.monitorInfo.rcMonitor,
                is_primary,
            });
        }
        BOOL(1)
    }

    pub(crate) fn enumerate_windows_displays() -> Vec<DisplayInfo> {
        let mut raw = Vec::<RawMonitor>::new();
        unsafe {
            let _ = EnumDisplayMonitors(
                HDC::default(),
                None,
                Some(enum_monitor_proc),
                LPARAM(&mut raw as *mut _ as isize),
            );
        }
        // Sort primary first, then left-to-right, top-to-bottom for stable 1-based indices.
        raw.sort_by_key(|m| (!m.is_primary, m.rect.left, m.rect.top));
        raw.into_iter()
            .enumerate()
            .take(255)
            .map(|(idx, m)| {
                let w = (m.rect.right - m.rect.left).max(0) as u32;
                let h = (m.rect.bottom - m.rect.top).max(0) as u32;
                DisplayInfo {
                    index: (idx + 1) as u8,
                    name: m.name,
                    bounds: DisplayBounds {
                        x: m.rect.left as f64,
                        y: m.rect.top as f64,
                        width: w as f64,
                        height: h as f64,
                    },
                    pixel_width: w,
                    pixel_height: h,
                    scale_factor: 1.0,
                    is_primary: m.is_primary,
                }
            })
            .collect()
    }

    fn query_cursor_pos() -> Option<(i32, i32)> {
        let mut pt = POINT::default();
        unsafe {
            if GetCursorPos(&mut pt).is_ok() {
                Some((pt.x, pt.y))
            } else {
                None
            }
        }
    }

    fn cursor_local_for_display(
        display: &DisplayInfo,
        global_cursor: Option<(i32, i32)>,
    ) -> Option<(i32, i32)> {
        let (gx, gy) = global_cursor?;
        if display.bounds.contains(gx as f64, gy as f64) {
            Some((
                (gx as f64 - display.bounds.x).round() as i32,
                (gy as f64 - display.bounds.y).round() as i32,
            ))
        } else {
            None
        }
    }

    struct DuplicatedOutput {
        display: DisplayInfo,
        device: ID3D11Device,
        context: ID3D11DeviceContext,
        duplication: IDXGIOutputDuplication,
        staging: Option<(ID3D11Texture2D, u32, u32)>,
        last_frame: Option<FrameBuffer>,
    }

    struct FrameReleaseGuard<'a>(&'a IDXGIOutputDuplication);

    impl Drop for FrameReleaseGuard<'_> {
        fn drop(&mut self) {
            unsafe {
                let _ = self.0.ReleaseFrame();
            }
        }
    }

    // Map scRGB half-floats to display-referred sRGB bytes.
    fn scrgb_table() -> &'static [u8] {
        static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
        TABLE.get_or_init(|| {
            (0..=u16::MAX)
                .map(|bits| {
                    let x = half::f16::from_bits(bits).to_f32().clamp(0., 1.);
                    let v = if x <= 0.0031308 {
                        12.92 * x
                    } else {
                        1.055 * x.powf(1. / 2.4) - 0.055
                    };
                    (v * 255.).round() as u8
                })
                .collect()
        })
    }

    pub struct DxgiCapturer {
        outputs: Vec<DuplicatedOutput>,
        displays: Vec<DisplayInfo>,
        acquire_timeout_ms: u32,
    }

    impl DxgiCapturer {
        pub fn new() -> Result<Self, MediaError> {
            Self::with_timeout_ms(16)
        }

        pub fn with_timeout_ms(acquire_timeout_ms: u32) -> Result<Self, MediaError> {
            let displays = enumerate_windows_displays();
            if displays.is_empty() {
                return Err(MediaError::CaptureUnavailable(
                    "EnumDisplayMonitors returned no active displays".into(),
                ));
            }

            let factory: IDXGIFactory1 = unsafe {
                CreateDXGIFactory1().map_err(|e| {
                    MediaError::CaptureUnavailable(format!("CreateDXGIFactory1 failed: {e}"))
                })?
            };

            let mut outputs = Vec::new();
            let mut last_err = String::new();
            let mut adapter_idx = 0u32;

            loop {
                let adapter: IDXGIAdapter1 = match unsafe { factory.EnumAdapters1(adapter_idx) } {
                    Ok(a) => a,
                    Err(_) => break,
                };
                adapter_idx += 1;

                let mut output_idx = 0u32;
                loop {
                    let output = match unsafe { adapter.EnumOutputs(output_idx) } {
                        Ok(o) => o,
                        Err(_) => break,
                    };
                    output_idx += 1;

                    let desc = match unsafe { output.GetDesc() } {
                        Ok(d) => d,
                        Err(e) => {
                            last_err = format!("IDXGIOutput::GetDesc failed: {e}");
                            continue;
                        }
                    };
                    if !desc.AttachedToDesktop.as_bool() {
                        continue;
                    }

                    let nul_pos = desc
                        .DeviceName
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(desc.DeviceName.len());
                    let dev_name = String::from_utf16_lossy(&desc.DeviceName[..nul_pos]);
                    let rect = desc.DesktopCoordinates;

                    let display = displays
                        .iter()
                        .find(|d| {
                            d.name == dev_name
                                || (d.bounds.x as i32 == rect.left && d.bounds.y as i32 == rect.top)
                        })
                        .cloned()
                        .unwrap_or_else(|| {
                            let w = (rect.right - rect.left).max(0) as u32;
                            let h = (rect.bottom - rect.top).max(0) as u32;
                            DisplayInfo {
                                index: (outputs.len() + 1).min(255) as u8,
                                name: dev_name,
                                bounds: DisplayBounds {
                                    x: rect.left as f64,
                                    y: rect.top as f64,
                                    width: w as f64,
                                    height: h as f64,
                                },
                                pixel_width: w,
                                pixel_height: h,
                                scale_factor: 1.0,
                                is_primary: outputs.is_empty(),
                            }
                        });

                    let mut device: Option<ID3D11Device> = None;
                    let mut context: Option<ID3D11DeviceContext> = None;
                    let hr = unsafe {
                        D3D11CreateDevice(
                            &adapter,
                            D3D_DRIVER_TYPE_UNKNOWN,
                            None,
                            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                            None,
                            D3D11_SDK_VERSION,
                            Some(&mut device),
                            None,
                            Some(&mut context),
                        )
                    };
                    if let Err(e) = hr {
                        last_err = format!("D3D11CreateDevice failed: {e}");
                        continue;
                    }
                    let (Some(device), Some(context)) = (device, context) else {
                        last_err = "D3D11CreateDevice returned null device/context".into();
                        continue;
                    };

                    let output1: IDXGIOutput1 = match output.cast() {
                        Ok(o) => o,
                        Err(e) => {
                            last_err = format!("cast to IDXGIOutput1 failed: {e}");
                            continue;
                        }
                    };

                    let duplication = match unsafe { output1.DuplicateOutput(&device) } {
                        Ok(d) => d,
                        Err(e) => {
                            last_err = format!(
                                "IDXGIOutput1::DuplicateOutput failed on {}: {e}",
                                display.name
                            );
                            continue;
                        }
                    };

                    outputs.push(DuplicatedOutput {
                        display,
                        device,
                        context,
                        duplication,
                        staging: None,
                        last_frame: None,
                    });
                }
            }

            if outputs.is_empty() {
                return Err(MediaError::CaptureUnavailable(if last_err.is_empty() {
                    "no DXGI desktop outputs available for duplication".into()
                } else {
                    last_err
                }));
            }

            outputs.sort_by_key(|o| o.display.index);
            let ordered_displays = outputs.iter().map(|o| o.display.clone()).collect();
            Ok(Self {
                outputs,
                displays: ordered_displays,
                acquire_timeout_ms,
            })
        }

        fn ensure_staging<'a>(
            device: &ID3D11Device,
            staging: &'a mut Option<(ID3D11Texture2D, u32, u32)>,
            src_desc: &D3D11_TEXTURE2D_DESC,
        ) -> Result<&'a ID3D11Texture2D, MediaError> {
            let needs_create = match staging {
                Some((_, w, h)) => *w != src_desc.Width || *h != src_desc.Height,
                None => true,
            };
            if needs_create {
                let mut desc = *src_desc;
                desc.Usage = D3D11_USAGE_STAGING;
                desc.BindFlags = 0;
                desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
                desc.MiscFlags = 0;
                desc.MipLevels = 1;
                desc.ArraySize = 1;
                let mut tex: Option<ID3D11Texture2D> = None;
                unsafe {
                    device
                        .CreateTexture2D(&desc, None, Some(&mut tex))
                        .map_err(|e| {
                            MediaError::CaptureFailed(format!(
                                "CreateTexture2D staging failed: {e}"
                            ))
                        })?;
                }
                let tex = tex.ok_or_else(|| {
                    MediaError::CaptureFailed("CreateTexture2D returned null".into())
                })?;
                *staging = Some((tex, src_desc.Width, src_desc.Height));
            }
            Ok(&staging.as_ref().unwrap().0)
        }
    }

    impl ScreenCapturer for DxgiCapturer {
        fn capture_displays(&mut self) -> Result<Vec<FrameBuffer>, MediaError> {
            let global_cursor = query_cursor_pos();
            let ntp_ms = now_ntp_ms();
            let mut results = Vec::with_capacity(self.outputs.len());

            for out in &mut self.outputs {
                let cursor_local = cursor_local_for_display(&out.display, global_cursor);
                let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
                let mut resource: Option<IDXGIResource> = None;

                let acquire = unsafe {
                    out.duplication.AcquireNextFrame(
                        self.acquire_timeout_ms,
                        &mut frame_info,
                        &mut resource,
                    )
                };

                if let Err(e) = acquire {
                    if e.code() == DXGI_ERROR_WAIT_TIMEOUT {
                        if let Some(mut cached) = out.last_frame.clone() {
                            cached.ntp_ms = ntp_ms;
                            cached.submit_mono_us = monotonic_us();
                            cached.cursor_pos = cursor_local;
                            results.push(cached);
                            continue;
                        }
                    }
                    return Err(MediaError::CaptureFailed(format!(
                        "AcquireNextFrame failed on {}: {e}",
                        out.display.name
                    )));
                }

                let _release_guard = FrameReleaseGuard(&out.duplication);
                let resource = resource.ok_or_else(|| {
                    MediaError::CaptureFailed("AcquireNextFrame returned null resource".into())
                })?;
                let src_tex: ID3D11Texture2D = resource.cast().map_err(|e| {
                    MediaError::CaptureFailed(format!("cast to ID3D11Texture2D failed: {e}"))
                })?;

                let mut src_desc = D3D11_TEXTURE2D_DESC::default();
                unsafe {
                    src_tex.GetDesc(&mut src_desc);
                }

                let swap_rb = src_desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM;
                let hdr = src_desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT;
                let is_known_format =
                    hdr || swap_rb || src_desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM;
                if !is_known_format {
                    return Err(MediaError::CaptureFailed(format!(
                        "unsupported DXGI surface format: {:?}",
                        src_desc.Format
                    )));
                }

                let staging_tex = Self::ensure_staging(&out.device, &mut out.staging, &src_desc)?;
                unsafe {
                    out.context.CopyResource(staging_tex, &src_tex);
                }

                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                unsafe {
                    out.context
                        .Map(staging_tex, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                        .map_err(|e| {
                            MediaError::CaptureFailed(format!(
                                "ID3D11DeviceContext::Map failed: {e}"
                            ))
                        })?;
                }

                let w = src_desc.Width;
                let h = src_desc.Height;
                let row_bytes = w as usize * 4;
                let pitch = mapped.RowPitch as usize;
                let mut pixels = vec![0u8; row_bytes * h as usize];

                unsafe {
                    let src_ptr = mapped.pData as *const u8;
                    for y in 0..h as usize {
                        let s_row = std::slice::from_raw_parts(
                            src_ptr.add(y * pitch),
                            if hdr { row_bytes * 2 } else { row_bytes },
                        );
                        let d_row = &mut pixels[y * row_bytes..(y + 1) * row_bytes];
                        if hdr {
                            let table = scrgb_table();
                            for (sp, dp) in s_row.chunks_exact(8).zip(d_row.chunks_exact_mut(4)) {
                                let c = |i: usize| {
                                    table[u16::from_le_bytes([sp[i], sp[i + 1]]) as usize]
                                };
                                dp.copy_from_slice(&[c(4), c(2), c(0), 255]);
                            }
                        } else if swap_rb {
                            for (sp, dp) in s_row.chunks_exact(4).zip(d_row.chunks_exact_mut(4)) {
                                dp[0] = sp[2];
                                dp[1] = sp[1];
                                dp[2] = sp[0];
                                dp[3] = 255;
                            }
                        } else {
                            d_row.copy_from_slice(s_row);
                        }
                    }
                    out.context.Unmap(staging_tex, 0);
                }

                let mono_us = monotonic_us();
                let display_time_us = if frame_info.LastPresentTime > 0 {
                    Some(mono_us as i64)
                } else {
                    None
                };
                let frame = FrameBuffer::new(
                    out.display.index,
                    w,
                    h,
                    pixels,
                    ntp_ms,
                    mono_us,
                    display_time_us,
                    cursor_local,
                )?;
                out.last_frame = Some(frame.clone());
                results.push(frame);
            }

            Ok(results)
        }

        fn list_displays(&self) -> Vec<DisplayInfo> {
            self.displays.clone()
        }
    }

    struct ScreenDcGuard(HDC);
    impl Drop for ScreenDcGuard {
        fn drop(&mut self) {
            unsafe {
                ReleaseDC(None, self.0);
            }
        }
    }

    struct MemDcGuard(HDC);
    impl Drop for MemDcGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = DeleteDC(self.0);
            }
        }
    }

    struct BitmapGuard(windows::Win32::Graphics::Gdi::HBITMAP);
    impl Drop for BitmapGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = DeleteObject(self.0);
            }
        }
    }

    /// Win32 GDI desktop capture in display-referred color.
    pub struct GdiCapturer {
        displays: Vec<DisplayInfo>,
    }

    impl GdiCapturer {
        pub fn primary() -> Result<Self, MediaError> {
            unsafe {
                use windows::Win32::UI::HiDpi::{
                    SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
                };
                SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            }
            let mut source = Self::new()?;
            source.displays.retain(|d| d.is_primary);
            Ok(source)
        }
        pub fn new() -> Result<Self, MediaError> {
            let displays = enumerate_windows_displays();
            if displays.is_empty() {
                return Err(MediaError::CaptureUnavailable(
                    "EnumDisplayMonitors returned no displays for GDI".into(),
                ));
            }
            Ok(Self { displays })
        }
    }

    impl ScreenCapturer for GdiCapturer {
        fn capture_displays(&mut self) -> Result<Vec<FrameBuffer>, MediaError> {
            if self.displays.is_empty() {
                return Err(MediaError::EmptyDisplayList);
            }
            let global_cursor = query_cursor_pos();
            let ntp_ms = now_ntp_ms();
            let mut frames = Vec::with_capacity(self.displays.len());

            let screen_dc = unsafe { GetDC(None) };
            if screen_dc.is_invalid() {
                return Err(MediaError::CaptureUnavailable(
                    "GetDC(NULL) failed (headless or Session 0)".into(),
                ));
            }
            let _screen_guard = ScreenDcGuard(screen_dc);

            for d in &self.displays {
                let w = d.pixel_width;
                let h = d.pixel_height;
                if w == 0 || h == 0 {
                    continue;
                }

                let mem_dc = unsafe { CreateCompatibleDC(screen_dc) };
                if mem_dc.is_invalid() {
                    return Err(MediaError::CaptureFailed(
                        "CreateCompatibleDC failed".into(),
                    ));
                }
                let _mem_guard = MemDcGuard(mem_dc);

                let bmp = unsafe { CreateCompatibleBitmap(screen_dc, w as i32, h as i32) };
                if bmp.is_invalid() {
                    return Err(MediaError::CaptureFailed(
                        "CreateCompatibleBitmap failed".into(),
                    ));
                }
                let _bmp_guard = BitmapGuard(bmp);

                let prev_obj = unsafe { SelectObject(mem_dc, bmp) };
                let blt_res = unsafe {
                    BitBlt(
                        mem_dc,
                        0,
                        0,
                        w as i32,
                        h as i32,
                        screen_dc,
                        d.bounds.x.round() as i32,
                        d.bounds.y.round() as i32,
                        SRCCOPY,
                    )
                };
                if let Err(e) = blt_res {
                    unsafe {
                        SelectObject(mem_dc, prev_obj);
                    }
                    return Err(MediaError::CaptureFailed(format!(
                        "BitBlt failed on {}: {e}",
                        d.name
                    )));
                }

                unsafe {
                    SelectObject(mem_dc, prev_obj);
                }
                let mut bmi = BITMAPINFO::default();
                bmi.bmiHeader = BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w as i32,
                    biHeight: -(h as i32), // top-down DIB
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                };

                let mut pixels = vec![0u8; w as usize * h as usize * 4];
                let lines = unsafe {
                    GetDIBits(
                        mem_dc,
                        bmp,
                        0,
                        h,
                        Some(pixels.as_mut_ptr() as *mut c_void),
                        &mut bmi,
                        DIB_RGB_COLORS,
                    )
                };
                if lines != h as i32 {
                    return Err(MediaError::CaptureFailed(format!(
                        "GetDIBits returned {lines} lines on {}",
                        d.name
                    )));
                }

                // GDI BitBlt leaves alpha byte undefined/zero on desktop surfaces.
                for px in pixels.chunks_exact_mut(4) {
                    px[3] = 255;
                }

                let mono_us = monotonic_us();
                frames.push(FrameBuffer::new(
                    d.index,
                    w,
                    h,
                    pixels,
                    ntp_ms,
                    mono_us,
                    Some(mono_us as i64),
                    cursor_local_for_display(d, global_cursor),
                )?);
            }

            Ok(frames)
        }

        fn list_displays(&self) -> Vec<DisplayInfo> {
            self.displays.clone()
        }
    }
}

#[cfg(not(windows))]
mod win_capture {
    use super::*;

    pub struct DxgiCapturer;

    impl DxgiCapturer {
        pub fn new() -> Result<Self, MediaError> {
            Err(MediaError::CaptureUnavailable(
                "DXGI Desktop Duplication is only available on Windows".into(),
            ))
        }

        pub fn with_timeout_ms(_acquire_timeout_ms: u32) -> Result<Self, MediaError> {
            Self::new()
        }
    }

    impl ScreenCapturer for DxgiCapturer {
        fn capture_displays(&mut self) -> Result<Vec<FrameBuffer>, MediaError> {
            Err(MediaError::CaptureUnavailable(
                "DXGI Desktop Duplication is only available on Windows".into(),
            ))
        }

        fn list_displays(&self) -> Vec<DisplayInfo> {
            Vec::new()
        }
    }

    pub struct GdiCapturer;

    impl GdiCapturer {
        pub fn primary() -> Result<Self, MediaError> {
            Self::new()
        }
        pub fn new() -> Result<Self, MediaError> {
            Err(MediaError::CaptureUnavailable(
                "GDI BitBlt capture is only available on Windows".into(),
            ))
        }
    }

    impl ScreenCapturer for GdiCapturer {
        fn capture_displays(&mut self) -> Result<Vec<FrameBuffer>, MediaError> {
            Err(MediaError::CaptureUnavailable(
                "GDI BitBlt capture is only available on Windows".into(),
            ))
        }

        fn list_displays(&self) -> Vec<DisplayInfo> {
            Vec::new()
        }
    }
}

pub use win_capture::{DxgiCapturer, GdiCapturer};

/// Encodes a tight 4-bytes-per-pixel BGRA frame into compact JPEG bytes for streaming vision models.
pub fn encode_bgra_to_jpeg(
    pixels: &[u8],
    width: u32,
    height: u32,
    quality: u8,
) -> Result<Vec<u8>, MediaError> {
    if width == 0 || height == 0 || width > u16::MAX as u32 || height > u16::MAX as u32 {
        return Err(MediaError::InvalidDimensions {
            width,
            height,
            reason: "JPEG dimensions must be in 1..=65535".into(),
        });
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| MediaError::InvalidDimensions {
            width,
            height,
            reason: "BGRA buffer size overflow".into(),
        })?;
    if pixels.len() != expected {
        return Err(MediaError::InvalidBufferSize {
            expected,
            actual: pixels.len(),
        });
    }

    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in pixels.chunks_exact(4) {
        rgb.push(px[2]); // R
        rgb.push(px[1]); // G
        rgb.push(px[0]); // B
    }

    let mut out = Vec::with_capacity((width as usize * height as usize) / 8);
    let encoder = jpeg_encoder::Encoder::new(&mut out, quality.clamp(10, 98));
    encoder
        .encode(
            &rgb,
            width as u16,
            height as u16,
            jpeg_encoder::ColorType::Rgb,
        )
        .map_err(|e| MediaError::CaptureFailed(format!("JPEG encode failed: {e}")))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_bgra_frame_to_valid_jpeg() {
        let mut cap = SyntheticCapturer::single_display(320, 180);
        let frames = cap.capture_displays().unwrap();
        let jpg = encode_bgra_to_jpeg(&frames[0].pixels, 320, 180, 80).unwrap();
        assert!(jpg.len() > 200);
        assert_eq!(&jpg[..2], &[0xFF, 0xD8]); // SOI
        assert_eq!(&jpg[jpg.len() - 2..], &[0xFF, 0xD9]); // EOI
    }

    #[test]
    fn synthetic_capturer_produces_animated_bgra_frames() {
        let mut cap = SyntheticCapturer::dual_display(160, 90, 128, 72);
        cap.set_cursor(2, 40, 30);

        let f1 = cap.capture_displays().unwrap();
        let f2 = cap.capture_displays().unwrap();

        assert_eq!(f1.len(), 2);
        assert_eq!(f1[0].display_index, 1);
        assert_eq!(f1[0].pixels.len(), 160 * 90 * 4);
        assert_eq!(f1[0].cursor_pos, None);
        assert_eq!(f1[1].display_index, 2);
        assert_eq!(f1[1].cursor_pos, Some((40, 30)));
        assert_ne!(f1[0].pixels, f2[0].pixels, "frames should animate");
        assert!(f2[0].submit_mono_us >= f1[0].submit_mono_us);
    }

    #[test]
    fn frame_ring_buffer_retains_1024_timestamps_and_latest_frame() {
        let mut ring = FrameRingBuffer::new();
        assert_eq!(ring.history_capacity(), RECENT_FRAME_HISTORY_LEN);

        for i in 0..(RECENT_FRAME_HISTORY_LEN + 25) {
            let ntp = 10_000 + i as u64;
            let frame = FrameBuffer::new(
                if i % 2 == 0 { 1 } else { 2 },
                2,
                2,
                vec![i as u8; 16],
                ntp,
                i as u64 * 100,
                Some(i as i64 * 100),
                None,
            )
            .unwrap();
            ring.push(frame);
        }

        assert_eq!(ring.history_len(), RECENT_FRAME_HISTORY_LEN);
        // Oldest 25 entries should have been evicted (stale_context).
        assert!(ring.is_stale_context(10_000));
        assert!(ring.is_stale_context(10_024));
        // Entry 25 and the newest entry must still be retained.
        assert!(!ring.is_stale_context(10_025));
        let newest_ntp = 10_000 + (RECENT_FRAME_HISTORY_LEN + 24) as u64;
        assert!(!ring.is_stale_context(newest_ntp));

        let latest = ring.latest().unwrap();
        assert_eq!(latest.ntp_ms, newest_ntp);
        assert!(ring.latest_for_display(1).is_some());
        assert!(ring.latest_for_display(2).is_some());
    }

    #[test]
    fn frame_buffer_rejects_mismatched_pixel_length() {
        assert!(FrameBuffer::new(1, 10, 10, vec![0u8; 10], 1, 1, None, None).is_err());
    }
}
