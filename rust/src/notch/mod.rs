//! The glass notch: a small window hanging from the top edge of the screen
//! that shows what Aadi is doing (listening waveform, thinking, the words it
//! is saying, a yes/no card) and has Talk / Stop / Mute / Settings controls.
//! Plus the settings window.
//!
//! Both are WebView2 pages (`rust/ui/*.html`) in tao windows, the window and
//! WebView layers Tauri is built on, on their own thread. The pages talk to
//! this module with JSON messages (`window.ipc.postMessage`); this module
//! answers by running small scripts in them.
//!
//! The glass refracts what is really behind it: the notch is left out of
//! screen capture (`WDA_EXCLUDEFROMCAPTURE`), so capturing the screen area
//! under it gives the backdrop, which the page bends in a WebGL shader.
//! `[ui] glass = "frosted"` skips the capture (and shows up in screenshots).

pub mod settings;
#[cfg(windows)]
mod win32;

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::config::{Glass, Mode};
use crate::levels::Levels;
use crate::ui::View;

pub const NOTCH_HTML: &str = include_str!("../../ui/notch.html");
pub const SETTINGS_HTML: &str = include_str!("../../ui/settings.html");

/// Notch window size in CSS pixels; the glass shape inside it grows and
/// shrinks, and only its area takes clicks.
pub const NOTCH_W: f64 = 640.0;
pub const NOTCH_H: f64 = 250.0;

pub struct NotchOptions {
    pub name: String,
    pub show_notch: bool,
    pub glass: Glass,
    pub config_path: PathBuf,
    pub levels: Option<Arc<Levels>>,
    pub hotkey: String,
    pub mute_hotkey: String,
    pub mode: Mode,
    pub barge_in_min_speech_ms: u32,
}

/// The message the notch page gets for a state change.
fn state_message(view: &View, opts: &NotchOptions) -> Value {
    json!({
        "type": "state",
        "state": view.state(),
        "mode": view.mode,
        "muted": view.muted,
        "name": opts.name,
        "hotkey": opts.hotkey,
        "mute_hotkey": opts.mute_hotkey,
    })
}

/// Serve the embedded pages.
fn page(path: &str) -> Option<(&'static str, &'static [u8])> {
    match path {
        "/" | "/notch.html" => Some(("text/html; charset=utf-8", NOTCH_HTML.as_bytes())),
        "/settings.html" => Some(("text/html; charset=utf-8", SETTINGS_HTML.as_bytes())),
        _ => None,
    }
}

/// A script that calls `window.aadi.<method>(<json>)` if the page is ready.
fn call(method: &str, arg: &Value) -> String {
    format!("window.aadi && window.aadi.{method}({arg})")
}

#[cfg(windows)]
pub use win::{Notch, NotchHandle};

#[cfg(not(windows))]
mod stub {
    use super::*;

    #[derive(Clone)]
    pub struct NotchHandle;

    impl NotchHandle {
        pub fn send(&self, _update: crate::ui::UiUpdate) {}
        pub fn open_settings(&self) {}
        pub fn set_ui(&self, _ui: crate::ui::UiHandle) {}
    }

    pub struct Notch;

    impl Notch {
        pub fn spawn(_opts: NotchOptions, _commands: std::sync::mpsc::Sender<crate::engine::Command>) -> anyhow::Result<Notch> {
            anyhow::bail!("the notch needs Windows")
        }
        pub fn handle(&self) -> NotchHandle {
            NotchHandle
        }
        pub fn shutdown(self) {}
    }
}
#[cfg(not(windows))]
pub use stub::{Notch, NotchHandle};

#[cfg(windows)]
mod win {
    use std::borrow::Cow;
    use std::sync::mpsc::{channel, Sender};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    use anyhow::{anyhow, Context, Result};
    use serde_json::{json, Value};
    use tao::dpi::{LogicalSize, PhysicalPosition};
    use tao::event::{Event, StartCause, WindowEvent};
    use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy, EventLoopWindowTarget};
    use tao::platform::run_return::EventLoopExtRunReturn;
    use tao::platform::windows::{EventLoopBuilderExtWindows, WindowBuilderExtWindows, WindowExtWindows};
    use tao::window::{Window, WindowBuilder, WindowId};
    use wry::http::{header::CONTENT_TYPE, Request, Response, StatusCode};
    use wry::{RequestAsyncResponder, WebContext, WebView, WebViewBuilder};

    use super::settings::{self, Settings};
    use super::win32::{self, ScreenRect};
    use super::{call, page, state_message, NotchOptions, NOTCH_H, NOTCH_W};
    use crate::config::{Glass, Mode};
    use crate::engine::Command;
    use crate::ui::{UiHandle, UiUpdate, View};

    /// Level updates while listening or speaking.
    const FRAME: Duration = Duration::from_millis(33);
    /// Backdrop pixels per CSS pixel (the glass blurs it anyway).
    const BACKDROP_SCALE: f64 = 0.6;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Target {
        Notch,
        Settings,
    }

    enum NotchEvent {
        Update(UiUpdate),
        OpenSettings,
        SetUi(UiHandle),
        Ipc(Target, String),
    }

    #[derive(Clone)]
    pub struct NotchHandle {
        proxy: EventLoopProxy<NotchEvent>,
    }

    impl NotchHandle {
        pub fn send(&self, update: UiUpdate) {
            let _ = self.proxy.send_event(NotchEvent::Update(update));
        }

        pub fn open_settings(&self) {
            let _ = self.proxy.send_event(NotchEvent::OpenSettings);
        }

        pub fn set_ui(&self, ui: UiHandle) {
            let _ = self.proxy.send_event(NotchEvent::SetUi(ui));
        }
    }

    pub struct Notch {
        handle: NotchHandle,
        thread: JoinHandle<()>,
    }

    impl Notch {
        pub fn spawn(opts: NotchOptions, commands: Sender<Command>) -> Result<Notch> {
            let (init_tx, init_rx) = channel();
            let thread = std::thread::Builder::new().name("notch".into()).spawn(move || {
                if let Err(e) = run(opts, commands, &init_tx) {
                    let _ = init_tx.send(Err(e));
                }
            })?;
            let proxy = init_rx.recv().context("the notch thread stopped during startup")??;
            Ok(Notch { handle: NotchHandle { proxy }, thread })
        }

        pub fn handle(&self) -> NotchHandle {
            self.handle.clone()
        }

        pub fn shutdown(self) {
            self.handle.send(UiUpdate::Exit);
            let _ = self.thread.join();
        }
    }

    /// Where the backdrop comes from: the screen under the notch window.
    #[derive(Clone)]
    struct Backdrop {
        area: Arc<Mutex<ScreenRect>>,
        /// A fixed image instead of live captures (AADI_NOTCH_SHOW_IN_CAPTURE).
        frozen: Arc<Mutex<Option<Vec<u8>>>>,
        jobs: Arc<Mutex<Sender<RequestAsyncResponder>>>,
    }

    impl Backdrop {
        fn start() -> Backdrop {
            let area = Arc::new(Mutex::new(ScreenRect::default()));
            let frozen: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
            let (tx, rx) = channel::<RequestAsyncResponder>();
            {
                let (area, frozen) = (area.clone(), frozen.clone());
                // Captures run here, not on the window thread.
                let _ = std::thread::Builder::new().name("notch-backdrop".into()).spawn(move || {
                    while let Ok(responder) = rx.recv() {
                        let fixed = frozen.lock().expect("backdrop lock").clone();
                        let result = match fixed {
                            Some(bytes) => Ok(bytes),
                            None => Backdrop::grab(*area.lock().expect("backdrop lock")),
                        };
                        responder.respond(match result {
                            Ok(bmp) => bytes_response("image/bmp", Cow::Owned(bmp)),
                            Err(e) => {
                                tracing::debug!("backdrop: {e:#}");
                                status_response(StatusCode::SERVICE_UNAVAILABLE)
                            }
                        });
                    }
                });
            }
            Backdrop { area, frozen, jobs: Arc::new(Mutex::new(tx)) }
        }

        fn grab(area: ScreenRect) -> Result<Vec<u8>> {
            let scale = BACKDROP_SCALE * NOTCH_W / area.w.max(1) as f64;
            let (w, h) = (((area.w as f64) * scale).round() as i32, ((area.h as f64) * scale).round() as i32);
            win32::capture_bmp(area, w.max(1), h.max(1))
        }
    }

    fn bytes_response(content_type: &str, body: Cow<'static, [u8]>) -> Response<Cow<'static, [u8]>> {
        Response::builder()
            .header(CONTENT_TYPE, content_type)
            .header("Cache-Control", "no-store")
            .body(body)
            .expect("static response")
    }

    fn status_response(status: StatusCode) -> Response<Cow<'static, [u8]>> {
        Response::builder().status(status).body(Cow::Borrowed(&[][..])).expect("static response")
    }

    fn webview(
        window: &Window,
        context: &mut WebContext,
        url: &str,
        target: Target,
        proxy: EventLoopProxy<NotchEvent>,
        backdrop: Option<Backdrop>,
    ) -> Result<WebView> {
        WebViewBuilder::new_with_web_context(context)
            .with_transparent(true)
            .with_background_color((0, 0, 0, 0))
            .with_devtools(cfg!(debug_assertions))
            .with_asynchronous_custom_protocol("aadi".into(), move |_id, request: Request<Vec<u8>>, responder| {
                let path = request.uri().path();
                tracing::debug!("webview request: {path}");
                if path == "/backdrop" {
                    match &backdrop {
                        Some(b) => {
                            let _ = b.jobs.lock().expect("backdrop lock").send(responder);
                        }
                        None => responder.respond(status_response(StatusCode::NOT_FOUND)),
                    }
                    return;
                }
                responder.respond(match page(path) {
                    Some((kind, body)) => bytes_response(kind, Cow::Borrowed(body)),
                    None => status_response(StatusCode::NOT_FOUND),
                });
            })
            .with_ipc_handler(move |req: Request<String>| {
                let _ = proxy.send_event(NotchEvent::Ipc(target, req.into_body()));
            })
            .with_url(url)
            .build(window)
            .map_err(|e| anyhow!("WebView2: {e}"))
    }

    struct SettingsWindow {
        window: Window,
        view: WebView,
    }

    struct NotchWindow {
        window: Window,
        view: WebView,
        backdrop: Backdrop,
        area: ScreenRect,
    }

    struct State {
        opts: NotchOptions,
        commands: Sender<Command>,
        ui: Option<UiHandle>,
        view: View,
        ready: bool,
        last_levels: (f32, f32),
        /// The brain's latest voice catalog, for the settings window.
        catalog: Option<Value>,
        notch: Option<NotchWindow>,
        settings: Option<SettingsWindow>,
    }

    fn create_notch_window(
        target: &EventLoopWindowTarget<NotchEvent>,
        context: &mut WebContext,
        proxy: &EventLoopProxy<NotchEvent>,
        opts: &NotchOptions,
    ) -> Result<NotchWindow> {
        let monitor = target.primary_monitor().ok_or_else(|| anyhow!("no monitor"))?;
        let scale = monitor.scale_factor();
        let (mw, _) = (monitor.size().width as f64, monitor.size().height as f64);
        let w_phys = (NOTCH_W * scale).round();
        let pos = PhysicalPosition::new(monitor.position().x + ((mw - w_phys) / 2.0).round() as i32, monitor.position().y);
        let show_in_capture = std::env::var_os("AADI_NOTCH_SHOW_IN_CAPTURE").is_some();
        let window = WindowBuilder::new()
            .with_title(format!("{} notch", opts.name))
            .with_inner_size(LogicalSize::new(NOTCH_W, NOTCH_H))
            .with_position(pos)
            .with_decorations(false)
            .with_transparent(true)
            .with_resizable(false)
            .with_always_on_top(true)
            .with_focusable(false)
            .with_focused(false)
            .with_visible(false)
            .with_skip_taskbar(true)
            .with_undecorated_shadow(false)
            .with_drag_and_drop(false)
            .build(target)
            .context("creating the notch window")?;
        let hwnd = window.hwnd();
        let area = ScreenRect {
            x: pos.x,
            y: pos.y,
            w: window.inner_size().width as i32,
            h: window.inner_size().height as i32,
        };
        win32::set_click_region(hwnd, 0, 0, 1, 1);

        // Always attach the lazy backdrop worker (only captures when notch.html fetches /backdrop),
        // so switching between refract and frosted works live without recreating the WebView.
        let backdrop = Backdrop::start();
        *backdrop.area.lock().expect("backdrop lock") = area;
        if opts.glass == Glass::Refract {
            if show_in_capture {
                *backdrop.frozen.lock().expect("backdrop lock") = Some(Backdrop::grab(area)?);
            } else if !win32::exclude_from_capture(hwnd, true) {
                tracing::warn!("could not hide the notch from screen capture; using frosted glass");
            }
        }
        let view = webview(
            &window,
            context,
            "http://aadi.localhost/notch.html",
            Target::Notch,
            proxy.clone(),
            Some(backdrop.clone()),
        )?;
        window.set_visible(true);
        tracing::info!("notch ready ({} glass, {}x{} px at {},{})", opts.glass.label(), area.w, area.h, area.x, area.y);
        Ok(NotchWindow { window, view, backdrop, area })
    }

    fn run(
        opts: NotchOptions,
        commands: Sender<Command>,
        init: &Sender<Result<EventLoopProxy<NotchEvent>>>,
    ) -> Result<()> {
        let mut event_loop = EventLoopBuilder::<NotchEvent>::with_user_event().with_any_thread(true).build();
        let proxy = event_loop.create_proxy();
        let data_dir = std::env::var_os("LOCALAPPDATA")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("aadi")
            .join("webview");
        let mut context = WebContext::new(Some(data_dir));

        let notch = if opts.show_notch {
            Some(create_notch_window(&event_loop, &mut context, &proxy, &opts)?)
        } else {
            tracing::info!("settings host ready (notch disabled)");
            None
        };
        let _ = init.send(Ok(proxy.clone()));

        let mut state = State {
            view: View { brain: None, mic_open: false, mode: opts.mode, muted: false },
            opts,
            commands,
            ui: None,
            ready: false,
            last_levels: (-1.0, -1.0),
            catalog: None,
            notch,
            settings: None,
        };
        let mut next_frame = Instant::now();

        event_loop.run_return(|event, target, flow| {
            match event {
                Event::NewEvents(StartCause::ResumeTimeReached { .. }) => {
                    state.tick();
                    next_frame = Instant::now() + FRAME;
                }
                Event::UserEvent(NotchEvent::Update(UiUpdate::Exit)) => {
                    *flow = ControlFlow::Exit;
                    return;
                }
                Event::UserEvent(NotchEvent::Update(update)) => state.update(update),
                Event::UserEvent(NotchEvent::OpenSettings) => state.open_settings(target, &mut context, &proxy),
                Event::UserEvent(NotchEvent::SetUi(ui)) => state.ui = Some(ui),
                Event::UserEvent(NotchEvent::Ipc(from, body)) => match from {
                    Target::Notch => state.notch_ipc(&body, target, &mut context, &proxy),
                    Target::Settings => state.settings_ipc(&body, target, &mut context, &proxy),
                },
                Event::WindowEvent { window_id, event: WindowEvent::CloseRequested, .. } => {
                    state.close_settings(window_id);
                }
                _ => {}
            }
            *flow = if state.animating() {
                ControlFlow::WaitUntil(next_frame.max(Instant::now()))
            } else {
                ControlFlow::Wait
            };
        });
        drop(state);
        Ok(())
    }

    fn eval(view: &WebView, js: &str) {
        if let Err(e) = view.evaluate_script(js) {
            tracing::debug!("notch script failed: {e}");
        }
    }

    impl State {
        fn animating(&self) -> bool {
            self.ready
                && self.notch.is_some()
                && self.opts.levels.is_some()
                && matches!(self.view.state(), "listening" | "speaking")
        }

        fn push_state(&self) {
            if self.ready
                && let Some(n) = &self.notch
            {
                eval(&n.view, &call("update", &state_message(&self.view, &self.opts)));
            }
        }

        fn update(&mut self, update: UiUpdate) {
            match update {
                UiUpdate::Brain(state) => {
                    self.view.brain = state;
                    if self.view.brain.is_none() {
                        self.view.mic_open = false;
                    }
                }
                UiUpdate::Mic(open) => self.view.mic_open = open,
                UiUpdate::Activation { mode, muted } => {
                    self.view.mode = mode;
                    self.view.muted = muted;
                }
                UiUpdate::Hotkeys { hotkey, mute_hotkey } => {
                    self.opts.hotkey = hotkey;
                    self.opts.mute_hotkey = mute_hotkey;
                }
                UiUpdate::Tray(_) => return,
                UiUpdate::BrainEvent(event) => {
                    match event.get("event").and_then(Value::as_str) {
                        Some("catalog") => {
                            self.catalog = Some(event.clone());
                            if let Some(s) = &self.settings {
                                eval(&s.view, &call("catalog", &event));
                            }
                        }
                        Some("reload_status") => {
                            if let Some(s) = &self.settings {
                                eval(&s.view, &call("reloadStatus", &event));
                            }
                        }
                        _ => {}
                    }
                    if self.ready
                        && let Some(n) = &self.notch
                    {
                        eval(&n.view, &call("brain", &event));
                    }
                    return;
                }
                UiUpdate::Exit => return,
            }
            self.push_state();
        }

        /// Audio levels for the waveform and the orb.
        fn tick(&mut self) {
            if !self.animating() {
                return;
            }
            let (Some(n), Some(lv)) = (&self.notch, &self.opts.levels) else {
                return;
            };
            let levels = (lv.mic(), lv.out());
            if (levels.0 - self.last_levels.0).abs() > 1e-4 || (levels.1 - self.last_levels.1).abs() > 1e-4 {
                self.last_levels = levels;
                eval(&n.view, &format!("window.aadi && window.aadi.levels({:.4},{:.4})", levels.0, levels.1));
            }
        }

        fn command(&self, cmd: Command) {
            let _ = self.commands.send(cmd);
        }

        fn apply_notch_ui(
            &mut self,
            target: &EventLoopWindowTarget<NotchEvent>,
            context: &mut WebContext,
            proxy: &EventLoopProxy<NotchEvent>,
            show_notch: bool,
            glass: Glass,
        ) {
            self.opts.show_notch = show_notch;
            self.opts.glass = glass;
            if !show_notch {
                self.notch = None;
                self.ready = false;
                tracing::info!("notch hidden live");
                return;
            }
            if let Some(n) = &self.notch {
                let show_in_capture = std::env::var_os("AADI_NOTCH_SHOW_IN_CAPTURE").is_some();
                if glass == Glass::Refract {
                    if show_in_capture {
                        if let Ok(bmp) = Backdrop::grab(n.area) {
                            *n.backdrop.frozen.lock().expect("backdrop lock") = Some(bmp);
                        }
                    } else {
                        let _ = win32::exclude_from_capture(n.window.hwnd(), true);
                    }
                } else {
                    let _ = win32::exclude_from_capture(n.window.hwnd(), false);
                }
                if self.ready {
                    eval(&n.view, &call("config", &json!({"glass": glass.label()})));
                }
                tracing::info!("notch glass switched live to {}", glass.label());
            } else {
                match create_notch_window(target, context, proxy, &self.opts) {
                    Ok(nw) => {
                        self.ready = false;
                        self.notch = Some(nw);
                    }
                    Err(e) => tracing::warn!("could not create notch live: {e:#}"),
                }
            }
        }

        fn notch_ipc(
            &mut self,
            body: &str,
            target: &EventLoopWindowTarget<NotchEvent>,
            context: &mut WebContext,
            proxy: &EventLoopProxy<NotchEvent>,
        ) {
            let Ok(msg) = serde_json::from_str::<Value>(body) else {
                return;
            };
            let num = |k: &str| msg.get(k).and_then(Value::as_f64).unwrap_or(0.0);
            match msg.get("cmd").and_then(Value::as_str).unwrap_or("") {
                "ready" => {
                    tracing::info!("notch page ready (glass={})", self.opts.glass.label());
                    self.ready = true;
                    if let Some(n) = &self.notch {
                        eval(&n.view, &call("config", &json!({"glass": self.opts.glass.label()})));
                    }
                    self.push_state();
                    if let (Some(n), Some(catalog)) = (&self.notch, &self.catalog) {
                        eval(&n.view, &call("brain", catalog));
                    }
                }
                "error" => {
                    let m = msg.get("message").and_then(Value::as_str).unwrap_or("");
                    tracing::warn!("notch page error: {m}");
                }
                "region" => {
                    if let Some(n) = &self.notch {
                        let s = n.window.scale_factor();
                        let px = |v: f64| (v * s).round() as i32;
                        let (x, y, w, h) = (px(num("x")), px(num("y")), px(num("w")), px(num("h")));
                        tracing::debug!("notch region: x={x} y={y} w={w} h={h} (scale={s})");
                        win32::set_click_region(n.window.hwnd(), x, y, w, h);
                    }
                }
                "talk" => self.command(Command::Tap),
                "stop" => self.command(Command::Interrupt),
                "mute" => self.command(Command::ToggleMute),
                "mode" => {
                    if let Some(mode) = msg.get("mode").and_then(|m| serde_json::from_value::<Mode>(m.clone()).ok()) {
                        self.command(Command::SetMode(mode));
                    }
                }
                "approve" => {
                    let allow = msg.get("allow").and_then(Value::as_bool).unwrap_or(false);
                    let action = if allow { "approve" } else { "deny" };
                    self.command(Command::ToBrain(json!({"type": "ui_action", "action": action})));
                }
                "settings" => self.open_settings(target, context, proxy),
                other => tracing::debug!("notch: unknown message {other:?}"),
            }
        }

        fn open_settings(
            &mut self,
            target: &EventLoopWindowTarget<NotchEvent>,
            context: &mut WebContext,
            proxy: &EventLoopProxy<NotchEvent>,
        ) {
            if let Some(s) = &self.settings {
                s.window.set_minimized(false);
                win32::bring_to_front(s.window.hwnd());
                s.window.set_focus();
                return;
            }
            let window = match WindowBuilder::new()
                .with_title(format!("{} settings", self.opts.name))
                .with_inner_size(LogicalSize::new(780.0, 640.0))
                .with_min_inner_size(LogicalSize::new(560.0, 480.0))
                .with_transparent(true)
                .build(target)
            {
                Ok(w) => w,
                Err(e) => {
                    tracing::warn!("settings window: {e}");
                    return;
                }
            };
            win32::dark_mica(window.hwnd());
            match webview(&window, context, "http://aadi.localhost/settings.html", Target::Settings, proxy.clone(), None) {
                Ok(view) => {
                    win32::bring_to_front(window.hwnd());
                    window.set_focus();
                    self.settings = Some(SettingsWindow { window, view });
                }
                Err(e) => tracing::warn!("settings page: {e:#}"),
            }
        }

        fn close_settings(&mut self, id: WindowId) {
            let notch_id = self.notch.as_ref().map(|n| n.window.id());
            if Some(id) != notch_id && self.settings.as_ref().is_some_and(|s| s.window.id() == id) {
                self.settings = None;
            }
        }

        fn settings_ipc(
            &mut self,
            body: &str,
            target: &EventLoopWindowTarget<NotchEvent>,
            context: &mut WebContext,
            proxy: &EventLoopProxy<NotchEvent>,
        ) {
            let Some(view) = self.settings.as_ref().map(|s| &s.view) else {
                return;
            };
            let Ok(msg) = serde_json::from_str::<Value>(body) else {
                return;
            };
            match msg.get("cmd").and_then(Value::as_str).unwrap_or("") {
                "load" => {
                    let reply = match Settings::load(&self.opts.config_path) {
                        Ok(s) => {
                            let (inputs, outputs) = crate::audio::devices::device_names();
                            let catalog = self.catalog.clone().unwrap_or(Value::Null);
                            json!({
                                "values": s.values(),
                                "providers": s.providers(),
                                "devices": {"inputs": inputs, "outputs": outputs},
                                "voices": catalog.get("voices").cloned().unwrap_or(json!([])),
                                "stt_models": catalog.get("stt_models").cloned().unwrap_or(json!([])),
                                "tts_models": catalog.get("tts_models").cloned().unwrap_or(json!([])),
                                "config_path": s.config_path.display().to_string(),
                            })
                        }
                        Err(e) => json!({"error": format!("{e:#}")}),
                    };
                    eval(view, &call("loaded", &reply));
                }
                "save" => {
                    let reply = self.save(&msg, target, context, proxy);
                    if let Some(view) = self.settings.as_ref().map(|s| &s.view) {
                        eval(view, &call("saved", &reply));
                    }
                }
                "close" => self.settings = None,
                other => tracing::debug!("settings: unknown message {other:?}"),
            }
        }

        fn save(
            &mut self,
            msg: &Value,
            target: &EventLoopWindowTarget<NotchEvent>,
            context: &mut WebContext,
            proxy: &EventLoopProxy<NotchEvent>,
        ) -> Value {
            let result = (|| -> Result<(Vec<&'static str>, Vec<&'static str>)> {
                let values: settings::Values = serde_json::from_value(msg.get("values").cloned().unwrap_or_default())
                    .context("the settings form sent incomplete values")?;
                let mut s = Settings::load(&self.opts.config_path)?;
                let mut changed = s.apply(&values)?;
                let key_input = msg.get("key").and_then(Value::as_str).filter(|k| !k.trim().is_empty());

                // Validate & reopen audio devices live BEFORE writing config.toml so a bad
                // device pair (like Bluetooth HFP mic + A2DP stereo speaker) never bricks startup.
                if changed.contains(&"devices") {
                    let (tx, rx) = channel();
                    self.command(Command::ReopenAudio {
                        input: values.input_device.clone(),
                        output: values.output_device.clone(),
                        aec: values.aec,
                        reply: tx,
                    });
                    match rx.recv_timeout(Duration::from_secs(5)) {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => return Err(anyhow!(err)),
                        Err(_) => return Err(anyhow!("timed out switching audio devices")),
                    }
                }

                if let Some(key) = key_input {
                    let env_name = s.providers()[values.provider.as_str()]["key_env"].as_str().unwrap_or("").to_string();
                    settings::set_key(&s.env_path(), &env_name, key)?;
                    tracing::info!("settings: saved a new key for {env_name}");
                    if !changed.contains(&"model") {
                        changed.push("model");
                    }
                }
                s.save()?;

                // Apply all core-side changes live — no restart needed.
                if changed.contains(&"listening mode")
                    && let Ok(mode) = serde_json::from_value::<Mode>(json!(values.mode))
                {
                    self.command(Command::SetMode(mode));
                }
                if changed.contains(&"sounds") {
                    self.command(Command::SetSounds(values.sounds));
                }
                if changed.contains(&"interruptions") {
                    self.command(Command::SetBargeIn {
                        enabled: values.barge_in,
                        min_speech_ms: self.opts.barge_in_min_speech_ms,
                    });
                }
                if changed.contains(&"keys") {
                    let upd = UiUpdate::Hotkeys {
                        hotkey: values.hotkey.clone(),
                        mute_hotkey: values.mute_hotkey.clone(),
                    };
                    if let Some(ui) = &self.ui {
                        ui.send(upd);
                    } else {
                        self.opts.hotkey = values.hotkey.clone();
                        self.opts.mute_hotkey = values.mute_hotkey.clone();
                        self.push_state();
                    }
                }
                if changed.contains(&"tray")
                    && let Some(ui) = &self.ui
                {
                    ui.send(UiUpdate::Tray(values.tray));
                }
                if changed.contains(&"notch")
                    && let Ok(glass) = serde_json::from_value::<Glass>(json!(values.glass))
                {
                    self.apply_notch_ui(target, context, proxy, values.notch, glass);
                }

                // Forward brain-side changes for live hot-reload (including auto-downloading
                // switched STT / TTS models).
                let brain_keys = ["wake word", "STT model", "TTS model", "voice", "model"];
                let brain_changed: Vec<&'static str> =
                    changed.iter().copied().filter(|c| brain_keys.contains(c)).collect();
                if !brain_changed.is_empty() {
                    self.command(Command::ToBrain(json!({
                        "type": "reload_settings",
                        "changed": brain_changed,
                    })));
                }
                Ok((changed, brain_changed))
            })();
            match result {
                Ok((changed, brain_changed)) => {
                    tracing::info!("settings saved: {}", if changed.is_empty() { "no changes".into() } else { changed.join(", ") });
                    json!({
                        "ok": true,
                        "changed": changed,
                        "restart": false,
                        "reloading_brain": !brain_changed.is_empty(),
                    })
                }
                Err(e) => json!({"ok": false, "error": format!("{e:#}")}),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_are_embedded_and_scripts_are_guarded() {
        assert!(page("/notch.html").is_some_and(|(kind, body)| kind.starts_with("text/html") && !body.is_empty()));
        assert!(page("/settings.html").is_some());
        assert!(page("/../secret").is_none());
        let js = call("update", &json!({"state": "idle"}));
        assert_eq!(js, r#"window.aadi && window.aadi.update({"state":"idle"})"#);
    }

    #[test]
    fn state_message_combines_brain_mic_and_mode() {
        let opts = NotchOptions {
            name: "Aadi".into(),
            show_notch: true,
            glass: Glass::Refract,
            config_path: PathBuf::from("config.toml"),
            levels: Some(Arc::new(Levels::default())),
            hotkey: "ctrl+alt+a".into(),
            mute_hotkey: "ctrl+alt+m".into(),
            mode: Mode::WakeWord,
            barge_in_min_speech_ms: 200,
        };
        let view = View { brain: Some("idle".into()), mic_open: true, mode: Mode::WakeWord, muted: false };
        let msg = state_message(&view, &opts);
        assert_eq!((msg["state"].as_str(), msg["mode"].as_str()), (Some("listening"), Some("wake_word")));
    }
}
