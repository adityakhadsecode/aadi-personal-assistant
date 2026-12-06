//! Win32 pieces the notch needs that tao and wry don't offer.

use std::ffi::c_void;

use anyhow::{bail, Result};
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMSBT_MAINWINDOW, DWMWA_SYSTEMBACKDROP_TYPE, DWMWA_USE_IMMERSIVE_DARK_MODE,
};
use windows_sys::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, CreateRectRgn, DeleteDC, DeleteObject, GetDC, ReleaseDC, SelectObject,
    SetBrushOrgEx, SetStretchBltMode, SetWindowRgn, StretchBlt, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
    HALFTONE, SRCCOPY,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    SetForegroundWindow, SetWindowDisplayAffinity, ShowWindow, SW_RESTORE, WDA_EXCLUDEFROMCAPTURE, WDA_NONE,
};

/// A rectangle in physical screen pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// Leave the window out of screenshots, screen recording and screen sharing,
/// so capturing the screen under it shows what is behind it.
pub fn exclude_from_capture(hwnd: isize, exclude: bool) -> bool {
    // SAFETY: plain call with a window handle owned by this process.
    unsafe { SetWindowDisplayAffinity(hwnd as HWND, if exclude { WDA_EXCLUDEFROMCAPTURE } else { WDA_NONE }) != 0 }
}

/// Clicks inside `rect` (window pixels) reach the window; everywhere else they
/// go to whatever is underneath.
pub fn set_click_region(hwnd: isize, x: i32, y: i32, w: i32, h: i32) {
    // SAFETY: the region is handed to the system (SetWindowRgn owns it after a
    // successful call; we delete it only on failure).
    unsafe {
        let rgn = CreateRectRgn(x, y, x + w.max(1), y + h.max(1));
        if !rgn.is_null() && SetWindowRgn(hwnd as HWND, rgn, 1) == 0 {
            DeleteObject(rgn);
        }
    }
}

/// Bring a window to the foreground (e.g. when Settings is opened from the tray).
pub fn bring_to_front(hwnd: isize) {
    // SAFETY: plain Win32 calls on a window handle owned by this process.
    unsafe {
        ShowWindow(hwnd as HWND, SW_RESTORE);
        SetForegroundWindow(hwnd as HWND);
    }
}

/// Windows 11 dark title bar and Mica backdrop (ignored on older Windows).
pub fn dark_mica(hwnd: isize) {
    let dark: i32 = 1;
    let backdrop: i32 = DWMSBT_MAINWINDOW;
    // SAFETY: pointers to live i32s with their exact sizes.
    unsafe {
        DwmSetWindowAttribute(
            hwnd as HWND,
            DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
            &dark as *const i32 as *const c_void,
            4,
        );
        DwmSetWindowAttribute(
            hwnd as HWND,
            DWMWA_SYSTEMBACKDROP_TYPE as u32,
            &backdrop as *const i32 as *const c_void,
            4,
        );
    }
}

/// Grab `src` from the screen, scaled to `out_w` x `out_h`, as a 32-bit BMP file.
pub fn capture_bmp(src: ScreenRect, out_w: i32, out_h: i32) -> Result<Vec<u8>> {
    if src.w <= 0 || src.h <= 0 || out_w <= 0 || out_h <= 0 {
        bail!("empty capture area");
    }
    let mut info: BITMAPINFO = unsafe { std::mem::zeroed() };
    info.bmiHeader = BITMAPINFOHEADER {
        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: out_w,
        biHeight: -out_h, // top-down rows
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB,
        ..unsafe { std::mem::zeroed() }
    };
    let len = (out_w * out_h * 4) as usize;
    let mut pixels = vec![0u8; len];
    // SAFETY: every handle is checked before use and released on all paths;
    // `bits` points to a DIB of exactly `len` bytes while the section lives.
    unsafe {
        let screen = GetDC(std::ptr::null_mut());
        if screen.is_null() {
            bail!("no screen DC");
        }
        let mem = CreateCompatibleDC(screen);
        let mut bits: *mut c_void = std::ptr::null_mut();
        let dib = CreateDIBSection(mem, &info, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        let ok = if mem.is_null() || dib.is_null() || bits.is_null() {
            false
        } else {
            let old = SelectObject(mem, dib);
            SetStretchBltMode(mem, HALFTONE);
            SetBrushOrgEx(mem, 0, 0, std::ptr::null_mut());
            let ok = StretchBlt(mem, 0, 0, out_w, out_h, screen, src.x, src.y, src.w, src.h, SRCCOPY) != 0;
            if ok {
                std::ptr::copy_nonoverlapping(bits as *const u8, pixels.as_mut_ptr(), len);
            }
            SelectObject(mem, old);
            ok
        };
        if !dib.is_null() {
            DeleteObject(dib);
        }
        if !mem.is_null() {
            DeleteDC(mem);
        }
        ReleaseDC(std::ptr::null_mut(), screen);
        if !ok {
            bail!("screen capture failed");
        }
    }
    Ok(bmp_file(out_w, out_h, pixels))
}

/// Wrap top-down BGRA pixels in a BMP file (alpha forced opaque).
pub fn bmp_file(w: i32, h: i32, mut bgra: Vec<u8>) -> Vec<u8> {
    for px in bgra.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    let header = 14 + 40;
    let size = header + bgra.len();
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(header as u32).to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&(-h).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    out.extend_from_slice(&(bgra.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 16]); // resolution, palette
    out.extend_from_slice(&bgra);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bmp_header_is_top_down_32_bit() {
        let bmp = bmp_file(2, 1, vec![1, 2, 3, 0, 4, 5, 6, 0]);
        assert_eq!(&bmp[..2], b"BM");
        assert_eq!(u32::from_le_bytes(bmp[2..6].try_into().unwrap()) as usize, bmp.len());
        assert_eq!(i32::from_le_bytes(bmp[22..26].try_into().unwrap()), -1, "negative height = top-down");
        assert_eq!(&bmp[54..], &[1, 2, 3, 255, 4, 5, 6, 255]);
    }
}
