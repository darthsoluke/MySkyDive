use egui::{
    Align, Color32, CornerRadius, Frame, Margin, Pos2, Rect, Response, Sense, Shadow, Shape,
    Stroke, StrokeKind, Ui, Vec2,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbMode {
    Idle,
    Working,
    LiveIdle,
    Confirm,
    Error,
}

#[derive(Debug, Clone, Copy)]
pub struct GlassPalette {
    pub dark: bool,
    pub bg_base: Color32,
    pub surface: Color32,
    pub surface_elevated: Color32,
    pub surface_hover: Color32,
    pub surface_input: Color32,
    pub rim_subtle: Color32,
    pub rim_specular: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_tertiary: Color32,
    pub accent_blue: Color32,
    pub accent_coral: Color32,
    pub accent_emerald: Color32,
    pub accent_amber: Color32,
    pub accent_violet: Color32,
    pub shadow_color: Color32,
}

impl GlassPalette {
    pub fn for_theme(dark: bool) -> Self {
        if dark {
            Self {
                dark: true,
                bg_base: Color32::from_rgba_unmultiplied(13, 16, 24, 240),
                surface: Color32::from_rgba_unmultiplied(28, 34, 48, 214),
                surface_elevated: Color32::from_rgba_unmultiplied(36, 43, 60, 232),
                surface_hover: Color32::from_rgba_unmultiplied(52, 62, 84, 238),
                surface_input: Color32::from_rgba_unmultiplied(18, 22, 33, 235),
                rim_subtle: Color32::from_rgba_unmultiplied(255, 255, 255, 26),
                rim_specular: Color32::from_rgba_unmultiplied(255, 255, 255, 68),
                text_primary: Color32::from_rgb(244, 247, 252),
                text_secondary: Color32::from_rgb(164, 174, 194),
                text_tertiary: Color32::from_rgb(112, 122, 142),
                accent_blue: Color32::from_rgb(10, 132, 255),
                accent_coral: Color32::from_rgb(255, 69, 58),
                accent_emerald: Color32::from_rgb(48, 209, 88),
                accent_amber: Color32::from_rgb(255, 159, 10),
                accent_violet: Color32::from_rgb(191, 90, 242),
                shadow_color: Color32::from_rgba_unmultiplied(0, 0, 0, 115),
            }
        } else {
            Self {
                dark: false,
                bg_base: Color32::from_rgba_unmultiplied(238, 242, 249, 244),
                surface: Color32::from_rgba_unmultiplied(255, 255, 255, 192),
                surface_elevated: Color32::from_rgba_unmultiplied(255, 255, 255, 232),
                surface_hover: Color32::from_rgba_unmultiplied(236, 241, 250, 240),
                surface_input: Color32::from_rgba_unmultiplied(244, 247, 252, 235),
                rim_subtle: Color32::from_rgba_unmultiplied(15, 23, 42, 20),
                rim_specular: Color32::from_rgba_unmultiplied(255, 255, 255, 225),
                text_primary: Color32::from_rgb(18, 22, 32),
                text_secondary: Color32::from_rgb(86, 96, 115),
                text_tertiary: Color32::from_rgb(138, 148, 166),
                accent_blue: Color32::from_rgb(0, 122, 255),
                accent_coral: Color32::from_rgb(255, 59, 48),
                accent_emerald: Color32::from_rgb(40, 188, 76),
                accent_amber: Color32::from_rgb(245, 146, 0),
                accent_violet: Color32::from_rgb(175, 82, 222),
                shadow_color: Color32::from_rgba_unmultiplied(15, 23, 42, 28),
            }
        }
    }

    pub fn apply_to_egui(&self, ctx: &egui::Context) {
        let mut visuals = if self.dark {
            egui::Visuals::dark()
        } else {
            egui::Visuals::light()
        };
        visuals.panel_fill = Color32::TRANSPARENT;
        visuals.window_fill = self.surface_elevated;
        visuals.extreme_bg_color = self.surface_input;
        visuals.faint_bg_color = self.surface;
        visuals.override_text_color = Some(self.text_primary);
        visuals.selection.bg_fill = self.accent_blue.gamma_multiply(0.32);
        visuals.selection.stroke = Stroke::new(1.0, self.accent_blue);

        visuals.widgets.noninteractive.bg_fill = Color32::TRANSPARENT;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, self.rim_subtle);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, self.text_secondary);
        visuals.widgets.noninteractive.corner_radius = CornerRadius::same(12);

        visuals.widgets.inactive.bg_fill = self.surface;
        visuals.widgets.inactive.weak_bg_fill = self.surface;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, self.rim_subtle);
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, self.text_primary);
        visuals.widgets.inactive.corner_radius = CornerRadius::same(12);

        visuals.widgets.hovered.bg_fill = self.surface_hover;
        visuals.widgets.hovered.weak_bg_fill = self.surface_hover;
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, self.rim_specular);
        visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, self.text_primary);
        visuals.widgets.hovered.corner_radius = CornerRadius::same(12);

        visuals.widgets.active.bg_fill = self.accent_blue.gamma_multiply(0.28);
        visuals.widgets.active.weak_bg_fill = self.accent_blue.gamma_multiply(0.24);
        visuals.widgets.active.bg_stroke = Stroke::new(1.0, self.accent_blue);
        visuals.widgets.active.fg_stroke = Stroke::new(1.0, self.text_primary);
        visuals.widgets.active.corner_radius = CornerRadius::same(12);

        visuals.popup_shadow = Shadow {
            offset: [0, 10],
            blur: 28,
            spread: 0,
            color: self.shadow_color,
        };
        visuals.window_corner_radius = CornerRadius::same(18);
        ctx.set_visuals(visuals);

        let mut style = (*ctx.global_style()).clone();
        style.spacing.item_spacing = Vec2::new(8.0, 8.0);
        style.spacing.button_padding = Vec2::new(12.0, 6.0);
        style.spacing.interact_size.y = 28.0;
        style.animation_time = 0.16;
        ctx.set_global_style(style);
    }
}

/// Paints a full edge-to-edge Apple Liquid Glass atmospheric backdrop with soft refractions
/// and crisp inner specular glass rim.
pub fn paint_atmospheric_backdrop(
    painter: &egui::Painter,
    rect: Rect,
    pal: &GlassPalette,
    mode: OrbMode,
    time_s: f64,
) {
    let radius = CornerRadius::same(22);
    painter.rect_filled(rect, radius, pal.bg_base);

    let (c1, c2) = match mode {
        OrbMode::Idle => (pal.accent_blue, pal.accent_violet),
        OrbMode::Working => (pal.accent_violet, Color32::from_rgb(56, 189, 248)),
        OrbMode::LiveIdle => (pal.accent_coral, pal.accent_blue),
        OrbMode::Confirm => (pal.accent_amber, pal.accent_coral),
        OrbMode::Error => (pal.accent_coral, pal.accent_amber),
    };

    let t = time_s as f32;
    let drift_x = (t * 0.35).sin() * rect.width() * 0.08;
    let drift_y = (t * 0.25).cos() * rect.height() * 0.08;

    let glow_a = Pos2::new(
        rect.left() + rect.width() * 0.18 + drift_x,
        rect.top() + rect.height() * 0.22 + drift_y,
    );
    let glow_b = Pos2::new(
        rect.right() - rect.width() * 0.18 - drift_x,
        rect.bottom() - rect.height() * 0.20 - drift_y,
    );

    let base_r = rect.width().max(rect.height()) * 0.46;
    let alpha_scale = if pal.dark { 1.0 } else { 0.48 };

    // 28 ultra-soft layered refraction passes eliminate banding for silky Apple Liquid Glass glow
    let clipped = painter.with_clip_rect(rect);
    let steps = 28usize;
    for step in 0..steps {
        let frac = 1.0 - (step as f32 / steps as f32);
        let r = base_r * (0.18 + 0.82 * frac);
        let smooth = (1.0 - frac).powf(1.4);
        let a = ((1.2 + smooth * 3.6) * alpha_scale).round().max(1.0) as u8;
        clipped.circle_filled(glow_a, r, with_alpha(c1, a));
        clipped.circle_filled(glow_b, r * 0.88, with_alpha(c2, a));
    }

    // Subtle upper luminous glass sheen
    let top_sheen = Rect::from_min_max(
        Pos2::new(rect.left() + 1.0, rect.top() + 1.0),
        Pos2::new(rect.right() - 1.0, rect.top() + (rect.height() * 0.24).min(34.0)),
    );
    clipped.rect_filled(
        top_sheen,
        CornerRadius {
            nw: 21,
            ne: 21,
            sw: 0,
            se: 0,
        },
        Color32::from_rgba_unmultiplied(255, 255, 255, if pal.dark { 7 } else { 40 }),
    );

    // Outer luminous glass edge + inner top specular highlight
    painter.rect_stroke(
        rect.shrink(0.5),
        radius,
        Stroke::new(1.0, with_alpha(pal.rim_specular, if pal.dark { 52 } else { 195 })),
        StrokeKind::Inside,
    );
    painter.line_segment(
        [
            Pos2::new(rect.left() + 26.0, rect.top() + 1.0),
            Pos2::new(rect.right() - 26.0, rect.top() + 1.0),
        ],
        Stroke::new(1.0, with_alpha(Color32::WHITE, if pal.dark { 76 } else { 225 })),
    );
}

/// Frosted Liquid Glass card container with subtle depth shadow & specular top edge.
pub fn glass_card(pal: &GlassPalette, radius: u8, padding: i8) -> Frame {
    Frame::NONE
        .fill(pal.surface)
        .stroke(Stroke::new(1.0, pal.rim_subtle))
        .corner_radius(CornerRadius::same(radius))
        .inner_margin(Margin::same(padding))
        .shadow(Shadow {
            offset: [0, 8],
            blur: 24,
            spread: 0,
            color: pal.shadow_color,
        })
}

/// Elevated hero capsule container (e.g. main Skydive Command Bar).
pub fn glass_capsule(pal: &GlassPalette, accent_rim: Option<Color32>) -> Frame {
    let stroke_color = accent_rim
        .map(|c| with_alpha(c, if pal.dark { 130 } else { 150 }))
        .unwrap_or(pal.rim_specular);
    Frame::NONE
        .fill(pal.surface_elevated)
        .stroke(Stroke::new(1.2, stroke_color))
        .corner_radius(CornerRadius::same(24))
        .inner_margin(Margin::symmetric(14, 10))
        .shadow(Shadow {
            offset: [0, 12],
            blur: 32,
            spread: 0,
            color: pal.shadow_color,
        })
}

/// Draws a top-edge specular sheen line inside an already-laid-out glass rectangle.
pub fn paint_top_specular(ui: &Ui, rect: Rect, pal: &GlassPalette, inset: f32) {
    let y = rect.top() + 1.0;
    let p0 = Pos2::new(rect.left() + inset, y);
    let p1 = Pos2::new(rect.right() - inset, y);
    if p1.x > p0.x {
        ui.painter().line_segment(
            [p0, p1],
            Stroke::new(1.0, with_alpha(pal.rim_specular, if pal.dark { 46 } else { 160 })),
        );
    }
}

/// Animated Apple-style Fluid Glass Orb — communicates state purely visually without text clutter.
pub fn fluid_orb(ui: &mut Ui, diameter: f32, mode: OrbMode, pal: &GlassPalette) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(diameter), Sense::hover());
    let t = ui.ctx().input(|i| i.time) as f32;
    let center = rect.center();
    let r = diameter * 0.44;

    let (primary, secondary, speed) = match mode {
        OrbMode::Idle => (pal.accent_blue, pal.accent_violet, 1.4),
        OrbMode::Working => (pal.accent_violet, Color32::from_rgb(56, 189, 248), 4.6),
        OrbMode::LiveIdle => (pal.accent_coral, pal.accent_amber, 2.2),
        OrbMode::Confirm => (pal.accent_amber, pal.accent_coral, 3.4),
        OrbMode::Error => (pal.accent_coral, pal.accent_coral, 1.0),
    };

    let pulse = 1.0 + 0.06 * (t * speed).sin();
    let painter = ui.painter();

    // Soft outer halo
    painter.circle_filled(center, r * 1.32 * pulse, with_alpha(primary, 36));
    painter.circle_filled(center, r * 1.10 * pulse, with_alpha(primary, 65));

    // Core frosted glass sphere
    painter.circle_filled(center, r, with_alpha(primary, 205));

    // Orbiting fluid refractive blobs inside the orb
    let a1 = t * speed;
    let a2 = -t * speed * 0.78 + 2.1;
    let b1 = Pos2::new(center.x + a1.cos() * r * 0.30, center.y + a1.sin() * r * 0.28);
    let b2 = Pos2::new(center.x + a2.cos() * r * 0.26, center.y + a2.sin() * r * 0.26);
    painter.circle_filled(b1, r * 0.62, with_alpha(secondary, 155));
    painter.circle_filled(b2, r * 0.45, with_alpha(Color32::WHITE, 75));

    // Crisp upper-left glass specular crescent
    let spec = Pos2::new(center.x - r * 0.28, center.y - r * 0.30);
    painter.circle_filled(spec, r * 0.26, with_alpha(Color32::WHITE, 165));

    // Specular rim
    painter.circle_stroke(center, r, Stroke::new(1.0, with_alpha(Color32::WHITE, 110)));

    if matches!(mode, OrbMode::Working | OrbMode::Confirm) {
        ui.ctx().request_repaint();
    }
    response
}

/// Apple-style sliding segmented glass pill control (`Option A | Option B | ...`).
pub fn segmented_pill<T: Copy + PartialEq>(
    ui: &mut Ui,
    pal: &GlassPalette,
    current: &mut T,
    options: &[(T, &str, Option<Color32>)],
) -> bool {
    let mut changed = false;
    Frame::NONE
        .fill(pal.surface_input)
        .stroke(Stroke::new(1.0, pal.rim_subtle))
        .corner_radius(CornerRadius::same(255))
        .inner_margin(Margin::same(3))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            ui.horizontal(|ui| {
                // Force left-to-right order even when hosted inside a right-to-left toolbar
                let ordered: Vec<_> = if ui.layout().main_dir() == egui::Direction::RightToLeft {
                    options.iter().rev().copied().collect()
                } else {
                    options.to_vec()
                };
                for (value, label, tint) in ordered {
                    let selected = *current == value;
                    let bg = if selected {
                        tint.map(|c| with_alpha(c, if pal.dark { 215 } else { 225 }))
                            .unwrap_or(pal.surface_elevated)
                    } else {
                        Color32::TRANSPARENT
                    };
                    let fg = if selected && tint.is_some() {
                        Color32::WHITE
                    } else if selected {
                        pal.text_primary
                    } else {
                        pal.text_secondary
                    };
                    let btn = egui::Button::new(egui::RichText::new(label).size(12.0).color(fg))
                        .fill(bg)
                        .stroke(if selected {
                            Stroke::new(1.0, pal.rim_specular)
                        } else {
                            Stroke::NONE
                        })
                        .corner_radius(CornerRadius::same(255))
                        .min_size(Vec2::new(0.0, 24.0));
                    if ui.add(btn).clicked() && !selected {
                        *current = value;
                        changed = true;
                    }
                }
            });
        });
    changed
}

/// Minimal pill toggle / action chip button.
pub fn glass_chip(
    ui: &mut Ui,
    pal: &GlassPalette,
    label: &str,
    active: bool,
    active_tint: Option<Color32>,
) -> Response {
    let tint = active_tint.unwrap_or(pal.accent_blue);
    let fill = if active {
        with_alpha(tint, if pal.dark { 62 } else { 36 })
    } else {
        pal.surface
    };
    let stroke = if active {
        Stroke::new(1.0, with_alpha(tint, 180))
    } else {
        Stroke::new(1.0, pal.rim_subtle)
    };
    let text_col = if active {
        if pal.dark {
            Color32::WHITE
        } else {
            tint
        }
    } else {
        pal.text_secondary
    };
    let btn = egui::Button::new(egui::RichText::new(label).size(12.0).color(text_col))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(255))
        .min_size(Vec2::new(0.0, 28.0));
    ui.add(btn)
}

/// Circular primary action button (Fitts's Law hero send / stop button) with crisp vector glyph.
pub fn circle_action_button(
    ui: &mut Ui,
    size: f32,
    fill: Color32,
    is_stop: bool,
    enabled: bool,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(
        Vec2::splat(size),
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let effective_fill = if !enabled {
        with_alpha(fill, 75)
    } else if response.is_pointer_button_down_on() {
        fill.gamma_multiply(0.82)
    } else if response.hovered() {
        fill.gamma_multiply(1.12)
    } else {
        fill
    };
    let center = rect.center();
    let r = size * 0.5;
    let painter = ui.painter();
    if enabled && response.hovered() {
        painter.circle_filled(center, r + 2.5, with_alpha(fill, 48));
    }
    painter.circle_filled(center, r, effective_fill);
    painter.circle_stroke(center, r - 0.5, Stroke::new(1.0, with_alpha(Color32::WHITE, 95)));

    let icon_stroke = Stroke::new(2.0, Color32::WHITE);
    if is_stop {
        let half = size * 0.16;
        let sq = Rect::from_center_size(center, Vec2::splat(half * 2.0));
        painter.rect_filled(sq, CornerRadius::same(3), Color32::WHITE);
    } else {
        // Crisp SF-style up arrow
        let top = Pos2::new(center.x, center.y - size * 0.19);
        let bot = Pos2::new(center.x, center.y + size * 0.19);
        let left = Pos2::new(center.x - size * 0.16, center.y - size * 0.03);
        let right = Pos2::new(center.x + size * 0.16, center.y - size * 0.03);
        painter.line_segment([bot, top], icon_stroke);
        painter.line_segment([left, top], icon_stroke);
        painter.line_segment([right, top], icon_stroke);
    }
    response
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorIcon {
    Pin,
    Layers,
    Eye,
    Sliders,
    Activity,
}

/// SF-Symbols-inspired vector icon pill — zero missing Unicode glyphs on any OS.
pub fn glass_icon_pill(
    ui: &mut Ui,
    pal: &GlassPalette,
    icon: VectorIcon,
    active: bool,
    active_tint: Option<Color32>,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(28.0, 26.0), Sense::click());
    let tint = active_tint.unwrap_or(pal.accent_blue);
    let fill = if active {
        with_alpha(tint, if pal.dark { 66 } else { 38 })
    } else if response.hovered() {
        pal.surface_hover
    } else {
        pal.surface
    };
    let stroke = if active {
        Stroke::new(1.0, with_alpha(tint, 185))
    } else if response.hovered() {
        Stroke::new(1.0, pal.rim_specular)
    } else {
        Stroke::new(1.0, pal.rim_subtle)
    };
    let fg = if active {
        if pal.dark { Color32::WHITE } else { tint }
    } else if response.hovered() {
        pal.text_primary
    } else {
        pal.text_secondary
    };

    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(255), fill);
    p.rect_stroke(rect, CornerRadius::same(255), stroke, StrokeKind::Inside);

    let c = rect.center();
    let st = Stroke::new(1.4, fg);
    match icon {
        VectorIcon::Pin => {
            p.circle_stroke(Pos2::new(c.x, c.y - 2.2), 2.8, st);
            p.line_segment([Pos2::new(c.x, c.y + 0.8), Pos2::new(c.x, c.y + 5.8)], st);
        }
        VectorIcon::Layers => {
            let pts_top = vec![
                Pos2::new(c.x, c.y - 5.0),
                Pos2::new(c.x + 5.5, c.y - 1.5),
                Pos2::new(c.x, c.y + 2.0),
                Pos2::new(c.x - 5.5, c.y - 1.5),
            ];
            p.add(Shape::closed_line(pts_top, st));
            p.line_segment([Pos2::new(c.x - 5.0, c.y + 1.8), Pos2::new(c.x, c.y + 5.0)], st);
            p.line_segment([Pos2::new(c.x, c.y + 5.0), Pos2::new(c.x + 5.0, c.y + 1.8)], st);
        }
        VectorIcon::Eye => {
            let r_outer = Rect::from_center_size(c, Vec2::new(11.5, 6.8));
            p.rect_stroke(r_outer, CornerRadius::same(255), st, StrokeKind::Middle);
            p.circle_filled(c, 2.0, fg);
        }
        VectorIcon::Sliders => {
            for (dy, kx) in [(-3.4, -2.0), (0.0, 2.5), (3.4, -1.0)] {
                p.line_segment([Pos2::new(c.x - 5.5, c.y + dy), Pos2::new(c.x + 5.5, c.y + dy)], Stroke::new(1.2, fg));
                p.circle_filled(Pos2::new(c.x + kx, c.y + dy), 1.8, fg);
            }
        }
        VectorIcon::Activity => {
            let pts = vec![
                Pos2::new(c.x - 6.0, c.y),
                Pos2::new(c.x - 3.0, c.y),
                Pos2::new(c.x - 1.2, c.y - 4.5),
                Pos2::new(c.x + 1.4, c.y + 4.5),
                Pos2::new(c.x + 3.2, c.y),
                Pos2::new(c.x + 6.0, c.y),
            ];
            p.add(Shape::line(pts, st));
        }
    }
    response
}

/// Crisp glowing status dot (communicates ready / missing key / running without prose).
pub fn paint_status_dot(ui: &mut Ui, color: Color32, size: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size + 4.0), Sense::hover());
    let c = rect.center();
    let p = ui.painter();
    p.circle_filled(c, size * 0.72, with_alpha(color, 55));
    p.circle_filled(c, size * 0.42, color);
}

/// Fixed-width translucent glass text input (never expands vertically in parent containers).
pub fn glass_field_row_width(
    ui: &mut Ui,
    pal: &GlassPalette,
    outer_width: f32,
    placeholder: &str,
    value: &mut String,
    password: bool,
) -> Response {
    let inner_w = (outer_width - 20.0).max(60.0);
    let mut resp = None;
    Frame::NONE
        .fill(pal.surface_input)
        .stroke(Stroke::new(1.0, pal.rim_subtle))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.allocate_ui_with_layout(
                Vec2::new(inner_w, 18.0),
                egui::Layout::left_to_right(Align::Center),
                |ui| {
                    resp = Some(
                        ui.add(
                            egui::TextEdit::singleline(value)
                                .frame(Frame::NONE)
                                .password(password)
                                .desired_width(inner_w)
                                .font(egui::FontId::proportional(13.0))
                                .hint_text(
                                    egui::RichText::new(placeholder)
                                        .size(12.5)
                                        .color(pal.text_tertiary),
                                ),
                        ),
                    );
                },
            );
        });
    resp.unwrap()
}

pub fn with_alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}
