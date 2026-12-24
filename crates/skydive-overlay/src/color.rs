use crate::OverlayError;
use serde::{Deserialize, Serialize};

/// All 12 named colors in the Skydive palette.
pub const PALETTE_NAMES: [&str; 12] = [
    "black",
    "blue",
    "cyan",
    "gray",
    "green",
    "orange",
    "primary",
    "purple",
    "red",
    "secondary",
    "white",
    "yellow",
];

/// Straight-alpha 8-bit RGBA color.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    pub const TRANSPARENT: Self = Self::new(0, 0, 0, 0);
    pub const BLACK: Self = Self::rgb(0, 0, 0);
    pub const BLUE: Self = Self::rgb(0, 122, 255);
    pub const CYAN: Self = Self::rgb(6, 182, 212);
    pub const GRAY: Self = Self::rgb(142, 142, 147);
    pub const GREEN: Self = Self::rgb(52, 199, 89);
    pub const ORANGE: Self = Self::rgb(255, 149, 0);
    pub const PRIMARY: Self = Self::rgb(79, 70, 229);
    pub const PURPLE: Self = Self::rgb(175, 82, 222);
    pub const RED: Self = Self::rgb(255, 59, 48);
    pub const SECONDARY: Self = Self::rgb(100, 116, 139);
    pub const WHITE: Self = Self::rgb(255, 255, 255);
    pub const YELLOW: Self = Self::rgb(255, 204, 0);

    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub const fn with_alpha(self, a: u8) -> Self {
        Self { a, ..self }
    }

    pub fn scale_alpha(self, factor: f32) -> Self {
        let clamped = factor.clamp(0.0, 1.0);
        let a = (self.a as f32 * clamped).round().clamp(0.0, 255.0) as u8;
        self.with_alpha(a)
    }

    /// Look up one of the 12 named Skydive palette colors (case-insensitive).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "black" => Some(Self::BLACK),
            "blue" => Some(Self::BLUE),
            "cyan" => Some(Self::CYAN),
            "gray" => Some(Self::GRAY),
            "green" => Some(Self::GREEN),
            "orange" => Some(Self::ORANGE),
            "primary" => Some(Self::PRIMARY),
            "purple" => Some(Self::PURPLE),
            "red" => Some(Self::RED),
            "secondary" => Some(Self::SECONDARY),
            "white" => Some(Self::WHITE),
            "yellow" => Some(Self::YELLOW),
            _ => None,
        }
    }

    /// Parse `#RRGGBB` or `#RRGGBBAA` hex color strings.
    pub fn from_hex(input: &str) -> Option<Self> {
        let hex = input.trim().strip_prefix('#')?;
        match hex.len() {
            6 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                Some(Self::rgb(r, g, b))
            }
            8 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
                Some(Self::new(r, g, b, a))
            }
            _ => None,
        }
    }

    /// Parse either a named Skydive palette color or a `#RRGGBB` / `#RRGGBBAA` hex string.
    pub fn parse(input: &str) -> Result<Self, OverlayError> {
        if let Some(c) = Self::from_name(input) {
            return Ok(c);
        }
        if let Some(c) = Self::from_hex(input) {
            return Ok(c);
        }
        Err(OverlayError::InvalidColor(input.to_string()))
    }

    /// Porter-Duff `self OVER dst` straight-alpha compositing.
    pub fn blend_over(self, dst: Rgba) -> Rgba {
        if self.a == 0 {
            return dst;
        }
        if self.a == 255 || dst.a == 0 {
            return self;
        }

        let src_a = self.a as f32 / 255.0;
        let dst_a = dst.a as f32 / 255.0;
        let inv_src_a = 1.0 - src_a;
        let out_a = src_a + dst_a * inv_src_a;
        if out_a <= 0.0 {
            return Self::TRANSPARENT;
        }

        let blend_ch = |s: u8, d: u8| -> u8 {
            let v = (s as f32 * src_a + d as f32 * dst_a * inv_src_a) / out_a;
            v.round().clamp(0.0, 255.0) as u8
        };

        Self {
            r: blend_ch(self.r, dst.r),
            g: blend_ch(self.g, dst.g),
            b: blend_ch(self.b, dst.b),
            a: (out_a * 255.0).round().clamp(0.0, 255.0) as u8,
        }
    }

    /// Convert straight RGBA to premultiplied `[B, G, R, A]` for Win32 `UpdateLayeredWindow`.
    pub fn to_premultiplied_bgra(self) -> [u8; 4] {
        let a = self.a as u16;
        let premul = |c: u8| ((c as u16 * a + 127) / 255) as u8;
        [premul(self.b), premul(self.g), premul(self.r), self.a]
    }

    /// Format as uppercase `#RRGGBBAA`.
    pub fn to_hex(self) -> String {
        format!("#{:02X}{:02X}{:02X}{:02X}", self.r, self.g, self.b, self.a)
    }

    /// Blend using a multiply-style tint when `dst` is already opaque/translucent (for highlighter).
    pub fn blend_multiply_over(self, dst: Rgba) -> Rgba {
        if self.a == 0 {
            return dst;
        }
        if dst.a == 0 {
            return self;
        }
        let mult_ch = |s: u8, d: u8| ((s as u16 * d as u16 + 127) / 255) as u8;
        let tinted = Rgba::new(
            mult_ch(self.r, dst.r),
            mult_ch(self.g, dst.g),
            mult_ch(self.b, dst.b),
            self.a,
        );
        tinted.blend_over(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_12_named_palette_colors() {
        let expected = skydive_protocol::default_palette();
        assert_eq!(expected.len(), 12);
        assert_eq!(PALETTE_NAMES.len(), 12);

        let mut distinct = std::collections::HashSet::new();
        for name in &expected {
            let color = Rgba::parse(name).expect("named color should parse");
            assert_eq!(color.a, 255);
            let upper = Rgba::parse(&name.to_ascii_uppercase()).expect("uppercase should parse");
            assert_eq!(color, upper);
            distinct.insert((color.r, color.g, color.b, color.a));
        }
        assert_eq!(distinct.len(), 12, "all 12 palette colors should be distinct");
    }

    #[test]
    fn parses_hex_6_and_8_digits_and_rejects_invalid() {
        assert_eq!(Rgba::parse("#1a2b3c").unwrap(), Rgba::new(0x1A, 0x2B, 0x3C, 0xFF));
        assert_eq!(Rgba::parse("  #11223344 ").unwrap(), Rgba::new(0x11, 0x22, 0x33, 0x44));
        assert!(Rgba::parse("#123").is_err());
        assert!(Rgba::parse("112233").is_err());
        assert!(Rgba::parse("#GGHHII").is_err());
        assert!(Rgba::parse("#1122334455").is_err());
        assert!(Rgba::parse("magenta").is_err());
    }

    #[test]
    fn blend_over_composites_accurately() {
        let dst = Rgba::new(0, 0, 255, 255);
        let src = Rgba::new(255, 0, 0, 128);
        let out = src.blend_over(dst);
        assert_eq!(out.a, 255);
        assert!((out.r as i16 - 128).abs() <= 1);
        assert_eq!(out.g, 0);
        assert!((out.b as i16 - 127).abs() <= 1);

        assert_eq!(Rgba::TRANSPARENT.blend_over(dst), dst);
        assert_eq!(Rgba::RED.blend_over(dst), Rgba::RED);
        assert_eq!(src.blend_over(Rgba::TRANSPARENT), src);
    }

    #[test]
    fn premultiplied_bgra_scales_channels() {
        let c = Rgba::new(200, 100, 50, 128);
        let [b, g, r, a] = c.to_premultiplied_bgra();
        assert_eq!(a, 128);
        assert_eq!(r, 100);
        assert_eq!(g, 50);
        assert_eq!(b, 25);
    }
}
