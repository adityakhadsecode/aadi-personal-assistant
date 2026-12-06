//! Tray icon and global hotkeys.
//!
//! Both need a Win32 message loop on the thread that created them, so they get
//! their own thread. Key presses and menu clicks go straight to the engine as
//! commands; state changes (brain status, mic, mode) come back as `UiUpdate`s,
//! which wake the loop with a thread message.
//!
//! Tray colours: grey = idle, green = listening, amber = thinking, blue =
//! speaking, violet = waiting for a yes/no, red slash = hands-free muted,
//! hollow = no brain connected.

use std::sync::mpsc::Sender;

use crate::config::Mode;
use crate::engine::Command;

pub struct UiOptions {
    pub name: String,
    pub tray: bool,
    pub hotkey: String,
    pub mute_hotkey: String,
    pub mode: Mode,
    /// The glass notch, which gets every update too (and the tray's Settings item).
    pub notch: Option<crate::notch::NotchHandle>,
}

#[derive(Debug, Clone)]
pub enum UiUpdate {
    /// The brain's state ("idle", "listening", "thinking", "speaking", "asking"), None = no brain.
    Brain(Option<String>),
    Mic(bool),
    Activation { mode: Mode, muted: bool },
    /// A `ui` message from the brain for the notch (captions, tools, questions).
    BrainEvent(serde_json::Value),
    /// Re-register the talk and mute hotkeys at runtime.
    Hotkeys { hotkey: String, mute_hotkey: String },
    /// Show or hide the tray icon at runtime.
    Tray(bool),
    Exit,
}

#[derive(Clone)]
pub struct UiHandle {
    tx: Sender<UiUpdate>,
    #[cfg_attr(not(windows), allow(dead_code))]
    thread_id: u32,
    notch: Option<crate::notch::NotchHandle>,
}

impl UiHandle {
    pub fn send(&self, update: UiUpdate) {
        if let Some(notch) = &self.notch
            && !matches!(update, UiUpdate::Tray(_))
        {
            notch.send(update.clone());
        }
        if matches!(update, UiUpdate::BrainEvent(_)) {
            return; // nothing for the tray
        }
        if self.tx.send(update).is_ok() {
            #[cfg(windows)]
            win::wake(self.thread_id);
        }
    }
}

pub struct Ui {
    handle: UiHandle,
    thread: std::thread::JoinHandle<()>,
}

impl Ui {
    pub fn spawn(opts: UiOptions, commands: Sender<Command>) -> anyhow::Result<Ui> {
        #[cfg(windows)]
        {
            win::spawn(opts, commands)
        }
        #[cfg(not(windows))]
        {
            let _ = (opts, commands);
            anyhow::bail!("the tray icon and hotkeys need Windows; run with --headless")
        }
    }

    pub fn handle(&self) -> UiHandle {
        self.handle.clone()
    }

    pub fn shutdown(self) {
        self.handle.send(UiUpdate::Exit);
        let _ = self.thread.join();
    }
}

/// What the tray shows, derived from everything it was told.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct View {
    pub brain: Option<String>,
    pub mic_open: bool,
    pub mode: Mode,
    pub muted: bool,
}

impl View {
    /// The state to show: "offline", "listening", "muted" or the brain's state.
    pub fn state(&self) -> &str {
        match &self.brain {
            None => "offline",
            Some(_) if self.mic_open => "listening",
            Some(s) if s == "idle" && self.muted && self.mode.hands_free() => "muted",
            Some(s) => s.as_str(),
        }
    }

    fn tooltip(&self, name: &str, hotkey: &str) -> String {
        let state = match self.state() {
            "offline" => "waiting for aadi-brain".to_string(),
            "asking" => "waiting for your yes or no".to_string(),
            "muted" => "muted (hands-free listening paused)".to_string(),
            other => other.to_string(),
        };
        let key = if hotkey.is_empty() { String::new() } else { format!("\ntalk key: {hotkey}") };
        format!("{name}: {state}\nmode: {}{key}", self.mode.label())
    }
}

/// A 32x32 RGBA status dot.
fn icon_rgba(state: &str) -> Vec<u8> {
    const N: usize = 32;
    let (r, g, b) = match state {
        "listening" => (34, 197, 94),
        "thinking" => (245, 158, 11),
        "speaking" => (59, 130, 246),
        "asking" => (168, 85, 247),
        "muted" => (100, 116, 139),
        _ => (148, 163, 184), // idle, offline
    };
    let hollow = state == "offline";
    let mut px = vec![0u8; N * N * 4];
    let c = (N as f32 - 1.0) / 2.0;
    let radius = 13.5f32;
    for y in 0..N {
        for x in 0..N {
            let (dx, dy) = (x as f32 - c, y as f32 - c);
            let d = (dx * dx + dy * dy).sqrt();
            // Anti-aliased disc (or ring when offline).
            let mut a = (radius + 0.5 - d).clamp(0.0, 1.0);
            if hollow {
                a *= (d - (radius - 4.0) + 0.5).clamp(0.0, 1.0);
            }
            let mut rgb = (r, g, b);
            if state == "muted" && (dx + dy).abs() < 2.2 && d < radius {
                rgb = (239, 68, 68); // red slash
            }
            let i = (y * N + x) * 4;
            px[i] = rgb.0;
            px[i + 1] = rgb.1;
            px[i + 2] = rgb.2;
            px[i + 3] = (a * 255.0) as u8;
        }
    }
    px
}

#[cfg(windows)]
mod win {
    use std::collections::HashMap;
    use std::str::FromStr;
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::{Arc, Mutex};

    use anyhow::{anyhow, Context, Result};
    use global_hotkey::hotkey::HotKey;
    use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
    use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem, Submenu};
    use tray_icon::{Icon, TrayIcon, TrayIconBuilder};
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetMessageW, PeekMessageW, PostThreadMessageW, TranslateMessage, MSG, PM_NOREMOVE, WM_APP,
        WM_USER,
    };

    use super::{icon_rgba, Ui, UiHandle, UiOptions, UiUpdate, View};
    use crate::config::Mode;
    use crate::engine::Command;

    const WM_WAKE: u32 = WM_APP + 1;
    const MODES: [(Mode, &str); 3] =
        [(Mode::PushToTalk, "mode_ptt"), (Mode::AlwaysOn, "mode_always"), (Mode::WakeWord, "mode_wake")];

    pub fn wake(thread_id: u32) {
        // SAFETY: posting a message with no pointers to a thread id is always sound.
        unsafe {
            PostThreadMessageW(thread_id, WM_WAKE, 0, 0);
        }
    }

    pub fn spawn(opts: UiOptions, commands: Sender<Command>) -> Result<Ui> {
        let (tx, rx) = channel();
        let (init_tx, init_rx) = channel();
        let notch = opts.notch.clone();
        let thread = std::thread::Builder::new()
            .name("ui".into())
            .spawn(move || run(opts, commands, rx, init_tx))?;
        let thread_id = init_rx.recv().context("the tray thread stopped during startup")??;
        Ok(Ui { handle: UiHandle { tx, thread_id, notch }, thread })
    }

    struct Tray {
        icon: TrayIcon,
        mute: CheckMenuItem,
        modes: Vec<(Mode, CheckMenuItem)>,
        icons: HashMap<&'static str, Icon>,
    }

    fn build_tray(name: &str, view: &View) -> Result<Tray> {
        let talk = MenuItem::with_id("talk", "Talk", true, None);
        let stop = MenuItem::with_id("stop", "Stop speaking", true, None);
        let settings = MenuItem::with_id("settings", "Settings…", true, None);
        let mute = CheckMenuItem::with_id("mute", "Mute hands-free listening", true, view.muted, None);
        let modes: Vec<(Mode, CheckMenuItem)> = MODES
            .iter()
            .map(|(mode, id)| {
                let label = match mode {
                    Mode::PushToTalk => "Push to talk",
                    Mode::AlwaysOn => "Always on",
                    Mode::WakeWord => "Wake word",
                };
                (*mode, CheckMenuItem::with_id(*id, label, true, *mode == view.mode, None))
            })
            .collect();
        let mode_menu = Submenu::with_items(
            "Listening mode",
            true,
            &[&modes[0].1 as &dyn tray_icon::menu::IsMenuItem, &modes[1].1, &modes[2].1],
        )?;
        let quit = MenuItem::with_id("quit", format!("Quit {name}"), true, None);
        let menu = Menu::with_items(&[
            &talk,
            &stop,
            &PredefinedMenuItem::separator(),
            &mute,
            &mode_menu,
            &PredefinedMenuItem::separator(),
            &settings,
            &quit,
        ])?;
        let mut icons = HashMap::new();
        for state in ["offline", "idle", "listening", "thinking", "speaking", "asking", "muted"] {
            icons.insert(state, Icon::from_rgba(icon_rgba(state), 32, 32).map_err(|e| anyhow!("tray icon: {e}"))?);
        }
        let icon = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_icon(icons["offline"].clone())
            .with_tooltip(name)
            .build()
            .map_err(|e| anyhow!("tray icon: {e}"))?;
        Ok(Tray { icon, mute, modes, icons })
    }

    fn register(manager: &GlobalHotKeyManager, spec: &str, what: &str) -> Option<HotKey> {
        if spec.trim().is_empty() {
            return None;
        }
        let hotkey = match HotKey::from_str(spec.trim()) {
            Ok(h) => h,
            Err(e) => {
                tracing::warn!("{what} key {spec:?} is not a valid hotkey: {e}");
                return None;
            }
        };
        match manager.register(hotkey) {
            Ok(()) => {
                tracing::info!("{what} key: {spec}");
                Some(hotkey)
            }
            Err(e) => {
                tracing::warn!("could not register the {what} key {spec:?} (another app may use it): {e}");
                None
            }
        }
    }

    fn run(opts: UiOptions, commands: Sender<Command>, updates: Receiver<UiUpdate>, init: Sender<Result<u32>>) {
        // SAFETY: plain Win32 calls on this thread with a valid MSG out-pointer.
        let thread_id = unsafe {
            let mut msg: MSG = std::mem::zeroed();
            PeekMessageW(&mut msg, std::ptr::null_mut(), WM_USER, WM_USER, PM_NOREMOVE); // create the queue
            GetCurrentThreadId()
        };

        let manager = match GlobalHotKeyManager::new() {
            Ok(m) => Some(m),
            Err(e) => {
                tracing::warn!("global hotkeys unavailable: {e}");
                None
            }
        };
        let mut hotkey_label = opts.hotkey.clone();
        let mut talk_hk = manager.as_ref().and_then(|m| register(m, &opts.hotkey, "talk"));
        let mut mute_hk = manager.as_ref().and_then(|m| register(m, &opts.mute_hotkey, "mute"));
        let key_ids = Arc::new(Mutex::new((talk_hk.map(|h| h.id()), mute_hk.map(|h| h.id()))));
        {
            let commands = commands.clone();
            let key_ids = key_ids.clone();
            GlobalHotKeyEvent::set_event_handler(Some(move |e: GlobalHotKeyEvent| {
                let pressed = e.state == HotKeyState::Pressed;
                let (talk_id, mute_id) = *key_ids.lock().expect("hotkey ids lock");
                if Some(e.id) == talk_id {
                    let _ = commands.send(Command::Talk(pressed));
                } else if Some(e.id) == mute_id && pressed {
                    let _ = commands.send(Command::ToggleMute);
                }
            }));
        }

        let mut view = View { brain: None, mic_open: false, mode: opts.mode, muted: false };
        let mut tray = if opts.tray {
            match build_tray(&opts.name, &view) {
                Ok(t) => Some(t),
                Err(e) => {
                    tracing::warn!("no tray icon: {e:#}");
                    None
                }
            }
        } else {
            None
        };
        {
            let commands = commands.clone();
            let notch = opts.notch.clone();
            MenuEvent::set_event_handler(Some(move |e: MenuEvent| {
                let id = e.id.as_ref();
                if id == "settings" {
                    match &notch {
                        Some(n) => n.open_settings(),
                        None => tracing::info!("settings need the notch ([ui] notch = true)"),
                    }
                    return;
                }
                let cmd = match id {
                    "talk" => Some(Command::Tap),
                    "stop" => Some(Command::Interrupt),
                    "mute" => Some(Command::ToggleMute),
                    "quit" => Some(Command::Quit),
                    _ => MODES.iter().find(|(_, m)| *m == id).map(|(mode, _)| Command::SetMode(*mode)),
                };
                if let Some(cmd) = cmd {
                    let _ = commands.send(cmd);
                }
            }));
        }
        let _ = init.send(Ok(thread_id));

        let mut shown = String::new();
        let refresh = |tray: &Option<Tray>, shown: &mut String, view: &View, hotkey: &str| {
            let Some(tray) = tray else { return };
            let state = view.state().to_string();
            if state != *shown {
                if let Some(icon) = tray.icons.get(state.as_str()) {
                    let _ = tray.icon.set_icon(Some(icon.clone()));
                }
                *shown = state;
            }
            let _ = tray.icon.set_tooltip(Some(view.tooltip(&opts.name, hotkey)));
            tray.mute.set_checked(view.muted);
            for (mode, item) in &tray.modes {
                item.set_checked(*mode == view.mode);
            }
        };
        refresh(&tray, &mut shown, &view, &hotkey_label);

        // SAFETY: standard message loop with a valid MSG; handles all window
        // messages of this thread (tray icon and hotkey windows).
        unsafe {
            let mut msg: MSG = std::mem::zeroed();
            'pump: while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                if msg.hwnd.is_null() && msg.message == WM_WAKE {
                    let before = view.clone();
                    let mut force_refresh = false;
                    while let Ok(update) = updates.try_recv() {
                        match update {
                            UiUpdate::Brain(state) => view.brain = state,
                            UiUpdate::Mic(open) => view.mic_open = open,
                            UiUpdate::Activation { mode, muted } => {
                                view.mode = mode;
                                view.muted = muted;
                            }
                            UiUpdate::BrainEvent(_) => {}
                            UiUpdate::Hotkeys { hotkey, mute_hotkey } => {
                                if let Some(m) = manager.as_ref() {
                                    if let Some(old) = talk_hk.take() {
                                        let _ = m.unregister(old);
                                    }
                                    if let Some(old) = mute_hk.take() {
                                        let _ = m.unregister(old);
                                    }
                                    talk_hk = register(m, &hotkey, "talk");
                                    mute_hk = register(m, &mute_hotkey, "mute");
                                    *key_ids.lock().expect("hotkey ids lock") =
                                        (talk_hk.map(|h| h.id()), mute_hk.map(|h| h.id()));
                                }
                                hotkey_label = hotkey;
                                force_refresh = true;
                            }
                            UiUpdate::Tray(enabled) => {
                                if enabled && tray.is_none() {
                                    match build_tray(&opts.name, &view) {
                                        Ok(t) => {
                                            tray = Some(t);
                                            shown.clear();
                                            force_refresh = true;
                                        }
                                        Err(e) => tracing::warn!("no tray icon: {e:#}"),
                                    }
                                } else if !enabled && tray.is_some() {
                                    tray = None;
                                    shown.clear();
                                }
                            }
                            UiUpdate::Exit => break 'pump,
                        }
                        if view.brain.is_none() {
                            view.mic_open = false;
                        }
                    }
                    if force_refresh || view != before {
                        refresh(&tray, &mut shown, &view, &hotkey_label);
                    }
                    continue;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        GlobalHotKeyEvent::set_event_handler(None::<fn(GlobalHotKeyEvent)>);
        MenuEvent::set_event_handler(None::<fn(MenuEvent)>);
        drop(tray); // removes the icon from the notification area
        drop(manager); // unregisters the hotkeys
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(brain: Option<&str>) -> View {
        View { brain: brain.map(String::from), mic_open: false, mode: Mode::PushToTalk, muted: false }
    }

    #[test]
    fn tray_state_combines_brain_mic_and_mute() {
        assert_eq!(view(None).state(), "offline");
        assert_eq!(view(Some("thinking")).state(), "thinking");
        let mut v = view(Some("idle"));
        v.mic_open = true;
        assert_eq!(v.state(), "listening");
        let mut v = view(Some("idle"));
        v.muted = true;
        assert_eq!(v.state(), "idle", "mute means nothing in push to talk");
        v.mode = Mode::AlwaysOn;
        assert_eq!(v.state(), "muted");
        assert!(v.tooltip("Aadi", "ctrl+alt+a").contains("talk key: ctrl+alt+a"));
    }

    #[test]
    fn icons_are_32x32_rgba_with_transparent_corners() {
        for state in ["offline", "idle", "listening", "muted"] {
            let px = icon_rgba(state);
            assert_eq!(px.len(), 32 * 32 * 4);
            assert_eq!(px[3], 0, "corner is transparent");
            let centre = (16 * 32 + 16) * 4;
            assert_eq!(px[centre + 3] > 0, state != "offline", "{state}");
        }
    }
}
