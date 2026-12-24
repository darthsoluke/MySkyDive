#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
use skydive_runtime::config;
mod glass;
mod worker;

use anyhow::Result;
use app::Drawer;
use eframe::egui;
use tracing_subscriber::EnvFilter;

fn parse_initial_drawer() -> (Drawer, [f32; 2]) {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--drawer" {
            if let Some(val) = args.next() {
                return match val.to_ascii_lowercase().as_str() {
                    "providers" => (Drawer::Providers, [820.0, 592.0]),
                    "viewport" | "view" => (Drawer::Viewport, [780.0, 534.0]),
                    "tuning" | "tune" => (Drawer::Tuning, [740.0, 604.0]),
                    "activity" | "log" => (Drawer::Activity, [760.0, 462.0]),
                    _ => (Drawer::None, [740.0, 180.0]),
                };
            }
        }
    }
    (Drawer::None, [740.0, 180.0])
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_target(false)
        .init();

    let (initial_drawer, initial_size) = parse_initial_drawer();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("MySkyDive")
            .with_inner_size(initial_size)
            .with_min_inner_size([700.0, 174.0])
            .with_decorations(false)
            .with_transparent(true)
            .with_always_on_top(),
        ..Default::default()
    };

    eframe::run_native(
        "MySkyDive",
        native_options,
        Box::new(move |cc| Ok(Box::new(app::MySkyDiveApp::new(cc, initial_drawer)?))),
    )
    .map_err(|e| anyhow::anyhow!("eframe GUI exited with error: {e}"))?;

    Ok(())
}
