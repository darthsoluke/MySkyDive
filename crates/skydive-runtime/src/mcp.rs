use super::*;

/// Real `McpHost` backed by `SkydiveRuntime` enforcing the local confirmation gate.
pub struct RuntimeMcpHost {
    runtime: Arc<SkydiveRuntime>,
    actions: tokio::sync::Mutex<()>,
    view: Mutex<Option<(u32, u32, DisplayBounds, u64, desktop::Focus, (f64, f64))>>,
    log: Mutex<Option<Trace>>,
}

impl RuntimeMcpHost {
    fn record(&self, event: &str, data: Value) -> Result<(), ProviderError> {
        let mut slot = self.log.lock();
        if slot.is_none() {
            *slot = Some(Trace::open().map_err(|e| ProviderError::InvalidState(e.to_string()))?);
        }
        if let Some(trace) = slot.as_mut() {
            let frame = *self.runtime.frames_observed.lock() as usize;
            trace
                .log(frame, event, data)
                .map_err(|e| ProviderError::InvalidState(e.to_string()))?;
        }
        Ok(())
    }
    pub fn new(runtime: Arc<SkydiveRuntime>) -> Self {
        Self {
            runtime,
            actions: tokio::sync::Mutex::new(()),
            view: Mutex::new(None),
            log: Mutex::new(None),
        }
    }
}

#[async_trait]
impl McpHost for RuntimeMcpHost {
    async fn observe(&self, include_frame: bool) -> Result<DesktopObservation, ProviderError> {
        let rt = &self.runtime;
        if *rt.cancel.borrow()
            || rt.pause.borrow().is_some()
            || *rt.mcp_state.lock() != McpRunState::Running
        {
            return Err(ProviderError::InvalidState("stopped".into()));
        }
        let (desktop, quality) = (rt.capture_desktop, rt.opts.jpeg_quality);
        let snap = tokio::task::spawn_blocking(move || Camera::new(desktop, quality)?.grab(false))
            .await
            .map_err(|e| ProviderError::InvalidState(e.to_string()))?
            .map_err(|e| ProviderError::InvalidState(e.to_string()))?;
        if rt.capture_desktop
            && (!desktop::matches_title(snap.focus.window, &rt.target_window) || snap.focus.own)
        {
            return Err(ProviderError::InvalidState(
                "wrong foreground window".into(),
            ));
        }
        let snap = Arc::new(snap);
        let frame = &snap.frame;
        let cursor = rt.backend.cursor_pos();
        *self.view.lock() = Some((
            frame.width,
            frame.height,
            snap.bounds,
            frame.ntp_ms,
            snap.focus.clone(),
            cursor,
        ));
        *rt.frames_observed.lock() += 1;
        self.record("mcp_observe",json!({"role":snap.focus.role,"window":snap.focus.window,"ntp_ms":frame.ntp_ms,"frame_requested":include_frame}))?;
        {
            let mut scene = rt.overlay_scene.lock();
            if (scene.width(), scene.height()) != (frame.width, frame.height) {
                *scene = OverlayScene::new(frame.width, frame.height);
            }
        }
        if let Some(f) = &rt.notify {
            f(RuntimeEvent::Frame(snap.clone()));
        }
        let (x, y) = desktop_to_picture(
            cursor.0,
            cursor.1,
            frame.width as f64,
            frame.height as f64,
            snap.bounds,
        );
        Ok(DesktopObservation {
            frame_id: format!("frame_{}_{}", frame.ntp_ms, frame.submit_mono_us),
            width: frame.width,
            height: frame.height,
            capture_ntp_ms: frame.ntp_ms,
            cursor_pos: [x, y],
            active_window: snap.focus.summary(),
            state: *rt.mcp_state.lock(),
            frame_base64: include_frame.then(|| snap.image.data_base64.clone()),
        })
    }

    async fn act(&self, commands: Vec<SkydiveCommand>) -> Result<Value, ProviderError> {
        let rt = &self.runtime;
        let _exclusive = self.actions.lock().await;
        if *rt.mcp_state.lock() != McpRunState::Running
            || *rt.pending_confirm_flag.lock()
            || *rt.cancel.borrow()
        {
            return Err(ProviderError::InvalidState(
                "session is paused or stopped".into(),
            ));
        }
        let view = self.view.lock().clone();
        let mut pause = rt.pause.subscribe();
        if rt.opts.live && commands.len() > 5 {
            return Err(ProviderError::InvalidState(
                "batch exceeds five actions".into(),
            ));
        }
        let mut cancel = rt.cancel.subscribe();
        let _guard = rt
            .guard()
            .map_err(|e| ProviderError::InvalidState(e.to_string()))?;
        let mut motion = rt.motion.subscribe();
        let mut expected_cursor = view.as_ref().map(|v| v.5);
        let mut updates = vec![];
        let run = async {
            let mut stop_after = false;
            for cmd in commands {
                let check = rt.safety.lock().check_command(&cmd, None, None);
                if check.outcome == SafetyOutcome::Blocked {
                    *rt.safety_blocks_total.lock() += 1;
                    return Ok(json!({"blocked":1,"executed":0}));
                }
                if matches!(cmd, SkydiveCommand::Confirm { .. }) || check.confirm.is_some() {
                    *rt.mcp_state.lock() = McpRunState::Paused;
                    if !rt.confirm(&cmd, check.confirm).await {
                        return Ok(
                            json!({"executed":0,"blocked":1,"pending_local_confirm":*rt.pending_confirm_flag.lock()}),
                        );
                    }
                    *rt.mcp_state.lock() = McpRunState::Running;
                    if matches!(cmd, SkydiveCommand::Confirm { .. }) {
                        continue;
                    }
                }
                if matches!(cmd, SkydiveCommand::Stop {} | SkydiveCommand::Hangup {}) {
                    stop_after = true;
                    break;
                }
                let (command, ts) = match &view {
                    Some((w, h, b, t, _, _)) => (remap_command_to_desktop(&cmd, *w, *h, *b), *t),
                    None if rt.opts.live => {
                        return Err(ProviderError::InvalidState("observe before acting".into()))
                    }
                    None => (cmd, now_ntp_ms()),
                };
                updates.push(CommandUpdate {
                    op: CommandOp::Ready,
                    command_id: Uuid::new_v4().to_string(),
                    input_video_capture_ntp_ms: Some(ts),
                    command: Some(command),
                    command_type: None,
                    preview: None,
                    field: None,
                    append: None,
                });
            }
            let mut executed = 0;
            let mut need_observation = false;
            let mut intended = None;
            for update in updates {
                if *rt.cancel.borrow() {
                    return Err(ProviderError::InvalidState("stopped".into()));
                }
                if rt.opts.live {
                    let (_, _, bounds, _, expected, _) = view.as_ref().ok_or_else(|| {
                        ProviderError::InvalidState("observation required".into())
                    })?;
                    let current = tokio::task::spawn_blocking(desktop::read)
                        .await
                        .map_err(|e| ProviderError::InvalidState(e.to_string()))?
                        .map_err(|e| ProviderError::InvalidState(e.to_string()))?;
                    if current.private
                        || current.own
                        || !desktop::matches_title(current.window, &rt.target_window)
                        || !current.same_target(expected)
                    {
                        self.view.lock().take();
                        return Err(ProviderError::InvalidState(
                            "focus changed; observe again".into(),
                        ));
                    }
                    if let Some(cmd) = &update.command {
                        if let Some(text) = progress::text_of(cmd) {
                            match progress::text_decision("", text, &current, true) {
                                Decision::Skip(_) => continue,
                                Decision::Execute if current.empty => {}
                                _ => {
                                    return Err(ProviderError::InvalidState(
                                        "no empty editable target".into(),
                                    ))
                                }
                            }
                        }
                        if current.github_form
                            && matches!(cmd,SkydiveCommand::Press{key:Some(k),..} if k.eq_ignore_ascii_case("enter"))
                        {
                            return Err(ProviderError::InvalidState(
                                "requires local interaction".into(),
                            ));
                        }
                        if matches!(
                            cmd,
                            SkydiveCommand::Click { .. }
                                | SkydiveCommand::Move { .. }
                                | SkydiveCommand::Scroll { .. }
                        ) {
                            let cursor = rt.backend.cursor_pos();
                            let (x, y) = match cmd {
                                SkydiveCommand::Move { x, y, .. } => {
                                    (x.resolve(cursor.0), y.resolve(cursor.1))
                                }
                                _ => cursor,
                            };
                            if x < bounds.x
                                || y < bounds.y
                                || x >= bounds.x + bounds.width
                                || y >= bounds.y + bounds.height
                            {
                                return Err(ProviderError::InvalidState(
                                    "outside observed screen".into(),
                                ));
                            }
                            let hit = tokio::task::spawn_blocking(move || desktop::hit(x, y))
                                .await
                                .map_err(|e| ProviderError::InvalidState(e.to_string()))?
                                .map_err(|e| ProviderError::InvalidState(e.to_string()))?;
                            if matches!(cmd, SkydiveCommand::Move { .. }) {
                                intended = Some(hit.target);
                            }
                            if intended.is_some_and(|v| v != hit.target)
                                || hit.window != expected.window
                                || hit.own
                                || hit.protected
                                || hit.submit
                                || !hit.enabled
                            {
                                return Err(ProviderError::InvalidState(
                                    "requires local interaction".into(),
                                ));
                            }
                        }
                        need_observation = progress::changes(cmd);
                    }
                }
                let cmd = update
                    .command
                    .as_ref()
                    .ok_or_else(|| ProviderError::InvalidState("command missing".into()))?;
                let pointer = rt.opts.live && progress::uses_pointer(cmd);
                let moving = matches!(cmd, SkydiveCommand::Move { .. });
                if pointer
                    && (motion.has_changed().unwrap_or(false)
                        || expected_cursor != Some(rt.backend.cursor_pos()))
                {
                    self.view.lock().take();
                    return Ok(
                        json!({"executed":executed,"observe_required":true,"reason":"pointer_moved"}),
                    );
                }
                let mut detail = json!({"command":cmd.command_type(),"cursor_px":rt.backend.cursor_pos(),"characters":progress::text_of(cmd).map(|t|t.chars().count()),"ntp_ms":update.input_video_capture_ntp_ms});
                self.record("mcp_dispatch", detail.clone())?;
                let at = Instant::now();
                let outcome = tokio::select! {
                    biased;
                    _=motion.changed(),if moving && pointer=>{
                        self.view.lock().take();
                        return Ok(json!({"executed":executed,"observe_required":true,"reason":"pointer_moved"}));
                    }
                    r=rt.executor.process_batch(rt.next_batch_seq(),vec![update])=>r.map_err(|e| ProviderError::InvalidState(e.to_string()))?,
                };
                if moving {
                    expected_cursor = Some(rt.backend.cursor_pos());
                }
                detail["duration_ms"] = json!(at.elapsed().as_secs_f64() * 1000.);
                detail["ok"] = json!(checked_count(&outcome).is_ok());
                self.record("mcp_result", detail)?;
                executed += checked_count(&outcome)
                    .map_err(|e| ProviderError::InvalidState(e.to_string()))?;
                *rt.commands_executed_total.lock() += 1;
                if need_observation {
                    self.view.lock().take();
                    break;
                }
            }
            if stop_after {
                self.stop().await?;
            }
            Ok(
                json!({"executed":executed,"blocked":0,"pending_local_confirm":false,"observe_required":need_observation}),
            )
        };
        tokio::select! {
            biased;
            _=cancel.wait_for(|v|*v)=> { *rt.mcp_state.lock()=McpRunState::Stopped; Err(ProviderError::InvalidState("stopped".into())) }
            _=pause.wait_for(|v|v.is_some())=>{self.record("mcp_pause",json!({"reason":"manual_takeover"}))?;self.view.lock().take();*rt.mcp_state.lock()=McpRunState::Paused;Err(ProviderError::InvalidState("manual takeover; paused".into()))}
            r=run=>r
        }
    }

    async fn annotate(&self, commands: Vec<SkydiveCommand>) -> Result<Value, ProviderError> {
        if *self.runtime.mcp_state.lock() != McpRunState::Running || *self.runtime.cancel.borrow() {
            return Err(ProviderError::InvalidState(
                "session is paused or stopped".into(),
            ));
        }
        for cmd in &commands {
            if !cmd.is_overlay() {
                return Err(ProviderError::InvalidSpec(format!(
                    "'{}' is not an overlay command",
                    cmd.command_type()
                )));
            }
        }
        let mut scene = self.runtime.overlay_scene.lock();
        let mut applied = 0usize;
        for cmd in commands {
            scene
                .apply_command(&cmd)
                .map_err(|e| ProviderError::InvalidState(e.to_string()))?;
            applied += 1;
        }
        let count = scene.canvas_count();
        drop(scene);
        if let Some(f) = &self.runtime.notify {
            f(RuntimeEvent::Overlay(self.runtime.overlay_scene.clone()));
        }
        Ok(json!({"applied":applied,"canvas_count":count}))
    }

    async fn status(&self) -> Result<McpSessionStatus, ProviderError> {
        Ok(McpSessionStatus {
            state: if *self.runtime.cancel.borrow() {
                McpRunState::Stopped
            } else {
                *self.runtime.mcp_state.lock()
            },
            pending_local_confirm: *self.runtime.pending_confirm_flag.lock(),
            frames_observed: *self.runtime.frames_observed.lock(),
            commands_executed: *self.runtime.commands_executed_total.lock(),
            annotations_active: self.runtime.overlay_scene.lock().canvas_count() as u64,
            safety_blocks: *self.runtime.safety_blocks_total.lock(),
            pause_reason: self.runtime.pause.borrow().map(str::to_string),
        })
    }

    async fn resume(&self) -> Result<McpSessionStatus, ProviderError> {
        if *self.runtime.pending_confirm_flag.lock() {
            *self.runtime.safety_blocks_total.lock() += 1;
            return Err(ProviderError::InvalidState(
                "local confirmation gate cannot be bypassed via MCP".into(),
            ));
        }
        if *self.runtime.cancel.borrow() {
            return Err(ProviderError::InvalidState("stopped locally".into()));
        }
        self.view.lock().take();
        self.runtime.pause.send_replace(None);
        self.record("mcp_resume", json!({}))?;
        *self.runtime.mcp_state.lock() = McpRunState::Running;
        self.status().await
    }

    async fn stop(&self) -> Result<McpSessionStatus, ProviderError> {
        self.runtime.cancel.send_replace(true);
        *self.runtime.mcp_state.lock() = McpRunState::Stopped;
        let _ = self
            .runtime
            .interruption
            .selective_release(self.runtime.backend.as_ref());
        self.status().await
    }
}
