use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use tokio::sync::watch;

pub struct Snapshot {
    pub frame: FrameBuffer,
    pub bounds: DisplayBounds,
    pub image: Arc<FrameAttachment>,
    pub jpeg_bytes: usize,
    pub capture_ms: f64,
    pub started: Instant,
    pub hd: bool,
    pub focus: desktop::Focus,
}

pub struct Camera {
    source: Box<dyn ScreenCapturer>,
    primary: DisplayInfo,
    quality: u8,
    desktop: bool,
}

impl Camera {
    pub fn new(desktop: bool, quality: u8) -> Result<Self> {
        let source: Box<dyn ScreenCapturer> = if desktop {
            Box::new(skydive_media::GdiCapturer::primary()?)
        } else {
            Box::new(SyntheticCapturer::single_display(1280, 720))
        };
        let primary = source
            .list_displays()
            .into_iter()
            .find(|d| d.is_primary)
            .context("no primary display")?;
        Ok(Self {
            source,
            primary,
            quality,
            desktop,
        })
    }

    pub fn grab(&mut self, hd: bool) -> Result<Snapshot> {
        let started = Instant::now();
        let focus = if self.desktop {
            desktop::read()?
        } else {
            desktop::Focus {
                role: "simulated",
                ..Default::default()
            }
        };
        anyhow::ensure!(!focus.private, "sensitive_screen");

        let mut frame = self
            .source
            .capture_displays()?
            .into_iter()
            .find(|f| f.display_index == self.primary.index)
            .context("primary frame unavailable")?;
        if self.desktop {
            desktop::mask_launcher(&mut frame, self.primary.bounds);
        }
        let plan = TileBudgetScaler::default().plan(frame.width, frame.height);
        let dims = if hd {
            plan.inspect.unwrap_or(plan.cruising)
        } else {
            plan.cruising
        };
        if (dims.width, dims.height) != (frame.width, frame.height) {
            frame.pixels = skydive_media::scale_bgra_frame(
                &frame.pixels,
                frame.width,
                frame.height,
                dims.width,
                dims.height,
            )?;
            frame.width = dims.width;
            frame.height = dims.height;
        }
        if self.desktop {
            let after = desktop::read()?;
            anyhow::ensure!(!after.private, "sensitive_screen");
            anyhow::ensure!(
                after.window == focus.window && after.page == focus.page,
                "capture_transition"
            );
        }
        let jpeg = encode_bgra_to_jpeg(&frame.pixels, frame.width, frame.height, self.quality)?;
        let image = Arc::new(FrameAttachment {
            data_base64: BASE64.encode(&jpeg),
            format: ImageFormat::Jpeg,
            width: frame.width,
            height: frame.height,
        });
        Ok(Snapshot {
            focus,
            frame,
            image,
            jpeg_bytes: jpeg.len(),
            bounds: self.primary.bounds,
            capture_ms: started.elapsed().as_secs_f64() * 1000.,
            started,
            hd,
        })
    }
}

type Sample = std::result::Result<Arc<Snapshot>, String>;

/// Latest-only channels keep a slow renderer or network from accumulating old screenshots.
pub(crate) struct CaptureLoop {
    latest: watch::Receiver<Option<Sample>>,
    pub video: skydive_providers::VideoFeed,

    hd: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    stop: Arc<AtomicBool>,
}

impl CaptureLoop {
    pub fn start(rt: &SkydiveRuntime, count: Arc<AtomicU64>) -> Self {
        let (tx, latest) = watch::channel(None);
        let (images, video) = watch::channel(None);
        let hd = Arc::new(AtomicBool::new(rt.inspect_hd));
        let stop = Arc::new(AtomicBool::new(false));

        let (quality, desktop) = (rt.opts.jpeg_quality, rt.capture_desktop);
        let (hi, quit, n, notify) = (hd.clone(), stop.clone(), count.clone(), rt.notify.clone());
        let pause = rt.pause.clone();
        let target = rt.target_window.clone();
        let reviewing = rt.reviewing.clone();
        let worker = std::thread::spawn(move || {
            let run = || -> Result<()> {
                let mut camera = Camera::new(desktop, quality)?;
                while !quit.load(Ordering::Acquire) {
                    if pause.borrow().is_some() {
                        break;
                    }
                    if reviewing.load(Ordering::Acquire) {
                        images.send_replace(None);
                        std::thread::park_timeout(Duration::from_millis(40));
                        continue;
                    }
                    let result = camera.grab(hi.load(Ordering::Acquire));
                    if quit.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    let snap = match result {
                        Ok(v) => Arc::new(v),
                        Err(e) if e.to_string() == "capture_transition" => continue,
                        Err(e) if e.to_string() == "sensitive_screen" => {
                            images.send_replace(None);
                            pause.send_replace(Some("sensitive_screen"));
                            break;
                        }
                        Err(e) => return Err(e),
                    };
                    if quit.load(Ordering::Acquire)
                        || reviewing.load(Ordering::Acquire)
                        || pause.borrow().is_some()
                    {
                        continue;
                    }
                    if desktop
                        && (!desktop::matches_title(snap.focus.window, &target) || snap.focus.own)
                    {
                        images.send_replace(None);
                        pause.send_replace(Some("wrong_window"));
                        break;
                    }
                    let elapsed = snap.started;
                    n.fetch_add(1, Ordering::Relaxed);
                    images.send_replace(Some(snap.image.clone()));
                    tx.send_replace(Some(Ok(snap.clone())));
                    if let Some(f) = &notify {
                        f(RuntimeEvent::Frame(snap));
                    }
                    std::thread::park_timeout(
                        Duration::from_millis(66).saturating_sub(elapsed.elapsed()),
                    );
                }
                Ok(())
            };
            if let Err(e) = run() {
                if quit.load(Ordering::Acquire) {
                    return;
                }
                images.send_replace(None);
                pause.send_replace(Some("capture_failed"));
                tx.send_replace(Some(Err(e.to_string())));
            }
        });
        Self {
            latest,
            video,
            hd,
            stop,
            worker: Some(worker),
        }
    }

    pub async fn settled(
        &mut self,
        after: Instant,
        hd: bool,
        old: &progress::View,
        region: Option<(i32, i32)>,
        wait: bool,
    ) -> Result<(Arc<Snapshot>, bool)> {
        let mut previous = None;
        loop {
            let frame = self.fresh(after, hd).await?;
            let view = progress::View::of(&frame);
            let changed = old.changed(&view, region);
            if !wait
                || after.elapsed() >= Duration::from_millis(900)
                || (changed
                    && previous.as_ref().is_some_and(|p| !view.changed(p, region))
                    && after.elapsed() >= Duration::from_millis(90))
            {
                return Ok((frame, changed));
            }
            previous = Some(view);
        }
    }

    pub async fn fresh(&mut self, after: Instant, hd: bool) -> Result<Arc<Snapshot>> {
        self.hd.store(hd, Ordering::Release);
        if let Some(worker) = &self.worker {
            worker.thread().unpark();
        }
        let deadline =
            tokio::time::Instant::from_std(after.max(Instant::now()) + Duration::from_secs(5));
        loop {
            tokio::time::timeout_at(deadline, self.latest.changed())
                .await
                .context("等待新画面超时，已停止以避免使用过期截图")?
                .context("capture stopped")?;
            if let Some(sample) = self.latest.borrow_and_update().as_ref() {
                let frame = sample.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
                if frame.started >= after && frame.hd == hd {
                    return Ok(frame.clone());
                }
            }
        }
    }
}

impl Drop for CaptureLoop {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.worker.take() {
            thread.thread().unpark();
            // A stalled UIA provider must not prevent stop or takeover.
            if thread.is_finished() {
                let _ = thread.join();
            }
        }
    }
}
