use anyhow::{Context, Result};
use skydive_overlay::{RgbaCanvas, Win32OverlayWindow};
use skydive_protocol::DisplayBounds;
use std::{sync::mpsc, time::Duration};
use tokio::sync::oneshot;

struct Paint {
    scene: RgbaCanvas,
    done: oneshot::Sender<Result<()>>,
}

/// One owner thread pumps the native window even when the agent is awaiting a
/// frame or querying UI Automation. Dropping the sender closes the window.
pub(crate) struct Presenter(mpsc::Sender<Paint>);

impl Presenter {
    pub fn start(bounds: DisplayBounds) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<Paint>();
        std::thread::Builder::new()
            .name("myskydive-overlay".into())
            .spawn(move || {
                #[cfg(windows)]
                unsafe {
                    use windows::Win32::UI::HiDpi::{
                        SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
                    };
                    SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
                }
                let (w, h) = (bounds.width as u32, bounds.height as u32);
                let Ok(first) = rx.recv() else { return };
                let win = match Win32OverlayWindow::new_at(bounds.x as i32, bounds.y as i32, w, h) {
                    Ok(win) => win,
                    Err(e) => {
                        let _ = first.done.send(Err(e.into()));
                        return;
                    }
                };
                let paint = |job: Paint| {
                    if job.done.is_closed() {
                        return;
                    }
                    let _ = job
                        .done
                        .send(win.present_rgba(&job.scene).map_err(Into::into));
                };
                paint(first);
                loop {
                    win.pump_messages();
                    match rx.recv_timeout(Duration::from_millis(10)) {
                        Ok(job) => paint(job),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })?;
        Ok(Self(tx))
    }

    pub async fn present(&self, scene: RgbaCanvas) -> Result<()> {
        let (done, ack) = oneshot::channel();
        self.0
            .send(Paint { scene, done })
            .map_err(|_| anyhow::anyhow!("标注窗口已关闭"))?;
        tokio::time::timeout(Duration::from_secs(3), ack)
            .await
            .context("标注窗口响应超时")?
            .context("标注窗口线程已退出")?
    }
}

#[cfg(all(windows, test))]
mod tests {
    use super::*;

    #[tokio::test]
    #[ignore = "requires an interactive Windows desktop"]
    async fn capture_keeps_advancing_after_presenting_an_overlay() {
        let mut camera = crate::Camera::new(true, 70).unwrap();
        let first = camera.grab(false).unwrap();
        drop(camera);
        let presenter = Presenter::start(first.bounds).unwrap();
        let mut canvas = RgbaCanvas::new(128, 64);
        canvas.fill_rect(6., 6., 18., 18., skydive_overlay::Rgba::BLUE);
        presenter.present(canvas).await.unwrap();
        let (tx, rx) = oneshot::channel();
        std::thread::spawn(move || {
            let mut camera = crate::Camera::new(true, 70).unwrap();
            let stamps: Vec<_> = (0..3)
                .map(|_| camera.grab(false).unwrap().frame.ntp_ms)
                .collect();
            let _ = tx.send(stamps);
        });
        let frames = tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .unwrap()
            .unwrap();
        assert!(frames.windows(2).all(|w| w[0] < w[1]));
        drop(presenter);
    }
}
