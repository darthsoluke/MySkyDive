use crate::raster::RgbaCanvas;
use crate::OverlayError;

/// `WDA_EXCLUDEFROMCAPTURE` (0x11) excludes the overlay from screenshots and DXGI capture.
pub const DISPLAY_AFFINITY_EXCLUDE_FROM_CAPTURE: u32 = 0x0000_0011;

/// Required extended window style flags for a transparent, click-through, non-activating topmost overlay.
pub const OVERLAY_EX_STYLE_BITS: u32 = 0x0008_0000 // WS_EX_LAYERED
    | 0x0000_0020 // WS_EX_TRANSPARENT
    | 0x0000_0008 // WS_EX_TOPMOST
    | 0x0000_0080 // WS_EX_TOOLWINDOW
    | 0x0800_0000; // WS_EX_NOACTIVATE

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
    use windows::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC,
        SelectObject, AC_SRC_ALPHA, AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
        BLENDFUNCTION, DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetSystemMetrics,
        PeekMessageW, RegisterClassExW, SetWindowDisplayAffinity, ShowWindow, TranslateMessage,
        MSG, PM_REMOVE, SM_CXSCREEN, SM_CXVIRTUALSCREEN, SM_CYSCREEN, SM_CYVIRTUALSCREEN,
        SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SW_SHOWNOACTIVATE, ULW_ALPHA, WDA_EXCLUDEFROMCAPTURE,
        WINDOW_DISPLAY_AFFINITY, WINDOW_EX_STYLE, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP, UpdateLayeredWindow,
    };

    static CLASS_REGISTERED: AtomicBool = AtomicBool::new(false);

    struct DibSurface {
        mem_dc: HDC,
        bitmap: HBITMAP,
        old_obj: HGDIOBJ,
        bits: *mut u8,
        width: u32,
        height: u32,
    }

    impl DibSurface {
        fn new(screen_dc: HDC, width: u32, height: u32) -> Result<Self, OverlayError> {
            unsafe {
                let mem_dc = CreateCompatibleDC(screen_dc);
                if mem_dc.is_invalid() {
                    return Err(OverlayError::PresentFailed(
                        "CreateCompatibleDC failed".to_string(),
                    ));
                }
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: width as i32,
                        biHeight: -(height as i32), // top-down DIB
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut raw_bits: *mut c_void = ptr::null_mut();
                let bitmap = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut raw_bits, None, 0)
                    .map_err(|e| {
                        let _ = DeleteDC(mem_dc);
                        OverlayError::PresentFailed(format!("CreateDIBSection failed: {e}"))
                    })?;
                if bitmap.is_invalid() || raw_bits.is_null() {
                    if !bitmap.is_invalid() {
                        let _ = DeleteObject(HGDIOBJ(bitmap.0));
                    }
                    let _ = DeleteDC(mem_dc);
                    return Err(OverlayError::PresentFailed(
                        "CreateDIBSection returned null buffer".to_string(),
                    ));
                }
                let old_obj = SelectObject(mem_dc, HGDIOBJ(bitmap.0));
                Ok(Self {
                    mem_dc,
                    bitmap,
                    old_obj,
                    bits: raw_bits as *mut u8,
                    width,
                    height,
                })
            }
        }
    }

    impl Drop for DibSurface {
        fn drop(&mut self) {
            unsafe {
                if !self.mem_dc.is_invalid() {
                    if !self.old_obj.is_invalid() {
                        SelectObject(self.mem_dc, self.old_obj);
                    }
                    if !self.bitmap.is_invalid() {
                        let _ = DeleteObject(HGDIOBJ(self.bitmap.0));
                    }
                    let _ = DeleteDC(self.mem_dc);
                }
            }
        }
    }

    /// Win32 fullscreen transparent click-through layered overlay window excluded from screen capture.
    ///
    /// Note: Win32 window handles have owning-thread affinity.
    pub struct Win32OverlayWindow {
        hwnd: HWND,
        origin_x: i32,
        origin_y: i32,
        width: u32,
        height: u32,
        excluded_from_capture: bool,
        surface: std::cell::RefCell<Option<DibSurface>>,
    }

    impl Win32OverlayWindow {
        /// Create a fullscreen overlay spanning the virtual desktop (all monitors).
        pub fn new_fullscreen() -> Result<Self, OverlayError> {
            let (x, y, w, h) = unsafe {
                let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
                let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
                let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
                let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
                if vw > 0 && vh > 0 {
                    (vx, vy, vw as u32, vh as u32)
                } else {
                    let sw = GetSystemMetrics(SM_CXSCREEN);
                    let sh = GetSystemMetrics(SM_CYSCREEN);
                    if sw <= 0 || sh <= 0 {
                        return Err(OverlayError::HeadlessUnsupported(
                            "no active desktop display session (screen metrics are zero)"
                                .to_string(),
                        ));
                    }
                    (0, 0, sw as u32, sh as u32)
                }
            };
            Self::new_at(x, y, w, h)
        }

        /// Create a layered click-through overlay window at the given desktop bounds.
        pub fn new_at(x: i32, y: i32, width: u32, height: u32) -> Result<Self, OverlayError> {
            if width == 0 || height == 0 {
                return Err(OverlayError::InvalidDimensions { width, height });
            }

            let screen_w = unsafe { GetSystemMetrics(SM_CXSCREEN) };
            let screen_h = unsafe { GetSystemMetrics(SM_CYSCREEN) };
            if screen_w <= 0 || screen_h <= 0 {
                return Err(OverlayError::HeadlessUnsupported(
                    "no active interactive desktop session".to_string(),
                ));
            }

            let class_name: Vec<u16> = "MySkyDiveOverlayWindow\0".encode_utf16().collect();
            let window_title: Vec<u16> = "MySkyDive Overlay\0".encode_utf16().collect();

            let hinstance = unsafe {
                GetModuleHandleW(None).map_err(|e| {
                    OverlayError::WindowCreationFailed(format!("GetModuleHandleW failed: {e}"))
                })?
            };

            if !CLASS_REGISTERED.swap(true, Ordering::AcqRel) {
                let wc = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    lpfnWndProc: Some(overlay_wnd_proc),
                    hInstance: hinstance.into(),
                    lpszClassName: PCWSTR(class_name.as_ptr()),
                    ..Default::default()
                };
                let atom = unsafe { RegisterClassExW(&wc) };
                if atom == 0 {
                    CLASS_REGISTERED.store(false, Ordering::Release);
                    return Err(OverlayError::WindowCreationFailed(
                        "RegisterClassExW failed".to_string(),
                    ));
                }
            }

            let ex_style: WINDOW_EX_STYLE = WS_EX_LAYERED
                | WS_EX_TRANSPARENT
                | WS_EX_TOPMOST
                | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE;

            let hwnd = unsafe {
                CreateWindowExW(
                    ex_style,
                    PCWSTR(class_name.as_ptr()),
                    PCWSTR(window_title.as_ptr()),
                    WS_POPUP,
                    x,
                    y,
                    width as i32,
                    height as i32,
                    None,
                    None,
                    hinstance,
                    None,
                )
            }
            .map_err(|e| {
                OverlayError::WindowCreationFailed(format!("CreateWindowExW failed: {e}"))
            })?;

            if hwnd.0.is_null() {
                return Err(OverlayError::WindowCreationFailed(
                    "CreateWindowExW returned null HWND".to_string(),
                ));
            }

            let affinity_res = unsafe {
                SetWindowDisplayAffinity(hwnd, WINDOW_DISPLAY_AFFINITY(WDA_EXCLUDEFROMCAPTURE.0))
            };
            if let Err(e) = affinity_res {
                unsafe {
                    let _ = DestroyWindow(hwnd);
                }
                return Err(OverlayError::DisplayAffinityFailed(format!(
                    "SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE) failed: {e}"
                )));
            }

            unsafe {
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            }

            Ok(Self {
                hwnd,
                origin_x: x,
                origin_y: y,
                width,
                height,
                excluded_from_capture: true,
                surface: std::cell::RefCell::new(None),
            })
        }

        pub fn hwnd_raw(&self) -> *mut c_void {
            self.hwnd.0
        }

        pub fn bounds(&self) -> (i32, i32, u32, u32) {
            (self.origin_x, self.origin_y, self.width, self.height)
        }

        pub fn is_excluded_from_capture(&self) -> bool {
            self.excluded_from_capture
        }

        /// Convert `RgbaCanvas` to premultiplied BGRA DIB section and upload via `UpdateLayeredWindow`.
        pub fn present_rgba(&self, canvas: &RgbaCanvas) -> Result<(), OverlayError> {
            let w = canvas.width();
            let h = canvas.height();
            if w == 0 || h == 0 {
                return Err(OverlayError::InvalidDimensions {
                    width: w,
                    height: h,
                });
            }

            let bgra = canvas.to_premultiplied_bgra();
            unsafe {
                let screen_dc = GetDC(None);
                if screen_dc.is_invalid() {
                    return Err(OverlayError::PresentFailed("GetDC(None) failed".to_string()));
                }

                let mut surf_opt = self.surface.borrow_mut();
                let needs_realloc = match surf_opt.as_ref() {
                    Some(s) => s.width != w || s.height != h,
                    None => true,
                };
                if needs_realloc {
                    match DibSurface::new(screen_dc, w, h) {
                        Ok(s) => *surf_opt = Some(s),
                        Err(e) => {
                            let _ = ReleaseDC(None, screen_dc);
                            return Err(e);
                        }
                    }
                }
                let surf = surf_opt.as_ref().unwrap();
                ptr::copy_nonoverlapping(bgra.as_ptr(), surf.bits, bgra.len());

                let dst_pt = POINT {
                    x: self.origin_x,
                    y: self.origin_y,
                };
                let size = SIZE {
                    cx: w as i32,
                    cy: h as i32,
                };
                let src_pt = POINT { x: 0, y: 0 };
                let blend = BLENDFUNCTION {
                    BlendOp: AC_SRC_OVER as u8,
                    BlendFlags: 0,
                    SourceConstantAlpha: 255,
                    AlphaFormat: AC_SRC_ALPHA as u8,
                };

                let res = UpdateLayeredWindow(
                    self.hwnd,
                    screen_dc,
                    Some(&dst_pt),
                    Some(&size),
                    surf.mem_dc,
                    Some(&src_pt),
                    COLORREF(0),
                    Some(&blend),
                    ULW_ALPHA,
                );
                let _ = ReleaseDC(None, screen_dc);
                res.map_err(|e| {
                    OverlayError::PresentFailed(format!("UpdateLayeredWindow failed: {e}"))
                })?;
            }
            Ok(())
        }

        /// Drain pending Win32 messages for this thread's overlay window without blocking.
        pub fn pump_messages(&self) {
            unsafe {
                let mut msg = MSG::default();
                while PeekMessageW(&mut msg, self.hwnd, 0, 0, PM_REMOVE).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }
    }

    impl Drop for Win32OverlayWindow {
        fn drop(&mut self) {
            // Free GDI DIB section and compatible DC first.
            let _ = self.surface.borrow_mut().take();
            if !self.hwnd.0.is_null() {
                unsafe {
                    let _ = DestroyWindow(self.hwnd);
                }
                self.hwnd = HWND(ptr::null_mut());
            }
        }
    }

    unsafe extern "system" fn overlay_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }
}

#[cfg(not(windows))]
mod platform {
    use super::*;

    pub struct Win32OverlayWindow;

    impl Win32OverlayWindow {
        pub fn new_fullscreen() -> Result<Self, OverlayError> {
            Err(OverlayError::HeadlessUnsupported(
                "Win32 overlay window is only supported on Windows".to_string(),
            ))
        }

        pub fn new_at(_x: i32, _y: i32, _width: u32, _height: u32) -> Result<Self, OverlayError> {
            Err(OverlayError::HeadlessUnsupported(
                "Win32 overlay window is only supported on Windows".to_string(),
            ))
        }

        pub fn is_excluded_from_capture(&self) -> bool {
            false
        }

        pub fn present_rgba(&self, _canvas: &RgbaCanvas) -> Result<(), OverlayError> {
            Err(OverlayError::HeadlessUnsupported(
                "Win32 overlay window is only supported on Windows".to_string(),
            ))
        }

        pub fn pump_messages(&self) {}
    }
}

pub use platform::Win32OverlayWindow;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win32_overlay_flags_match_spec() {
        assert_eq!(DISPLAY_AFFINITY_EXCLUDE_FROM_CAPTURE, 0x11);
        #[cfg(windows)]
        {
            use windows::Win32::UI::WindowsAndMessaging::{
                WDA_EXCLUDEFROMCAPTURE, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
                WS_EX_TOPMOST, WS_EX_TRANSPARENT,
            };
            let expected = (WS_EX_LAYERED
                | WS_EX_TRANSPARENT
                | WS_EX_TOPMOST
                | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE)
                .0;
            assert_eq!(OVERLAY_EX_STYLE_BITS, expected);
            assert_eq!(DISPLAY_AFFINITY_EXCLUDE_FROM_CAPTURE, WDA_EXCLUDEFROMCAPTURE.0);
        }
    }

    #[test]
    fn zero_dimension_window_is_rejected() {
        let res = Win32OverlayWindow::new_at(0, 0, 0, 100);
        assert!(res.is_err());
    }
}
