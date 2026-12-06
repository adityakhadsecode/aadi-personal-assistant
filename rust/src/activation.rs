//! When the microphone is open, and who opened it.
//!
//! * push to talk: the mic opens only through the talk key (or the brain's
//!   `listen`, used after Aadi asks a yes/no question).
//! * always on / wake word: the mic is open unless muted ("hands free"). In wake
//!   word mode the brain drops utterances that don't name Aadi, so other voices
//!   in the room never cut Aadi off: only the talk key or a hands-free utterance
//!   in always-on mode flushes the speaker.
//!
//! The talk key: tap = listen for one request (closes after the utterance, or
//! after `listen_timeout` without speech); hold = talk until released (silence
//! does not end the turn, the release does). Pressing it while Aadi talks stops
//! Aadi first.
//!
//! `Gate` is pure state; the engine applies what it decides to the speaker and
//! the segmenter.

use std::time::{Duration, Instant};

use serde::Serialize;

use crate::config::Mode;
use crate::vad::{Segmenter, VadEvent};

/// A press shorter than this, with no speech yet, is a tap.
pub const TAP_MAX: Duration = Duration::from_millis(350);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The mic was open anyway (always on / wake word).
    HandsFree,
    /// The talk key (or the tray's Talk item).
    Hotkey,
    /// The brain asked for one answer (after a question).
    Listen,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum OneShot {
    /// The talk key is down.
    Held { since: Instant },
    /// Open for one utterance; closes at `deadline` if nobody speaks.
    Waiting { source: Source, deadline: Instant },
    /// The one utterance is under way; the VAD's end of turn closes the mic.
    Speaking { source: Source },
}

impl OneShot {
    fn source(self) -> Source {
        match self {
            OneShot::Held { .. } => Source::Hotkey,
            OneShot::Waiting { source, .. } | OneShot::Speaking { source } => source,
        }
    }
}

/// What the engine must do after a gate change, in order.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Stop Aadi now, as a barge-in (the brain hears `barge_in`).
    Cut,
    /// Forward a segmenter event (an utterance ended early).
    Vad(VadEvent),
    Mic { open: bool, source: Source },
    /// Mode or mute changed.
    Activation,
    Sound(Earcon),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Earcon {
    Open,
    Close,
    Mute,
    Unmute,
}

pub struct Gate {
    pub mode: Mode,
    pub muted: bool,
    one_shot: Option<OneShot>,
    listen_timeout: Duration,
}

impl Gate {
    pub fn new(mode: Mode, listen_timeout: Duration) -> Self {
        Self { mode, muted: false, one_shot: None, listen_timeout }
    }

    fn hands_free_open(&self) -> bool {
        self.mode.hands_free() && !self.muted
    }

    /// Should mic frames reach the segmenter?
    pub fn accepting(&self) -> bool {
        self.one_shot.is_some() || self.hands_free_open()
    }

    /// Who an utterance starting now belongs to.
    pub fn source(&self) -> Source {
        self.one_shot.map_or(Source::HandsFree, OneShot::source)
    }

    /// May speech over Aadi's reply flush the speaker? Not for a hands-free
    /// utterance in wake word mode: it could be anyone in the room, so the
    /// brain decides after hearing the words.
    pub fn flush_on_barge_in(&self) -> bool {
        self.source() != Source::HandsFree || self.mode == Mode::AlwaysOn
    }

    fn open(&mut self, shot: OneShot, seg: &mut Segmenter, out: &mut Vec<Action>) {
        let was_open = self.one_shot.is_some();
        self.one_shot = Some(shot);
        if !was_open {
            out.push(Action::Mic { open: true, source: shot.source() });
            out.push(Action::Sound(Earcon::Open));
        }
        seg.set_hold(matches!(shot, OneShot::Held { .. }));
    }

    fn close(&mut self, seg: &mut Segmenter, out: &mut Vec<Action>) {
        if let Some(shot) = self.one_shot.take() {
            seg.set_hold(false);
            out.push(Action::Mic { open: false, source: shot.source() });
            out.push(Action::Sound(Earcon::Close));
        }
    }

    fn end_utterance(seg: &mut Segmenter, out: &mut Vec<Action>) {
        let mut events = Vec::new();
        seg.end_now(&mut events);
        out.extend(events.into_iter().map(Action::Vad));
    }

    pub fn talk_down(&mut self, now: Instant, playing: bool, seg: &mut Segmenter, out: &mut Vec<Action>) {
        if playing {
            out.push(Action::Cut);
        }
        if matches!(self.one_shot, Some(OneShot::Held { .. })) {
            return; // key repeat
        }
        // A hands-free utterance in progress (maybe someone else talking) ends
        // here; the user's own request starts fresh.
        if seg.in_speech() {
            Self::end_utterance(seg, out);
        }
        if self.one_shot.is_none() {
            seg.reset();
        }
        self.open(OneShot::Held { since: now }, seg, out);
    }

    pub fn talk_up(&mut self, now: Instant, seg: &mut Segmenter, out: &mut Vec<Action>) {
        let Some(OneShot::Held { since }) = self.one_shot else {
            return;
        };
        seg.set_hold(false);
        if seg.in_speech() {
            Self::end_utterance(seg, out);
            self.close(seg, out);
        } else if now.duration_since(since) < TAP_MAX {
            self.one_shot = Some(OneShot::Waiting { source: Source::Hotkey, deadline: now + self.listen_timeout });
        } else {
            self.close(seg, out);
        }
    }

    /// The tray's Talk item: a tap.
    pub fn tap(&mut self, now: Instant, playing: bool, seg: &mut Segmenter, out: &mut Vec<Action>) {
        self.talk_down(now, playing, seg, out);
        self.talk_up(now, seg, out);
    }

    /// The brain wants one answer (after asking a question).
    pub fn listen(&mut self, now: Instant, timeout: Option<Duration>, seg: &mut Segmenter, out: &mut Vec<Action>) {
        let deadline = now + timeout.unwrap_or(self.listen_timeout);
        match self.one_shot {
            None => {
                if !seg.in_speech() {
                    seg.reset();
                }
                self.open(OneShot::Waiting { source: Source::Listen, deadline }, seg, out);
            }
            Some(OneShot::Waiting { source, .. }) => self.one_shot = Some(OneShot::Waiting { source, deadline }),
            Some(_) => {} // already talking
        }
    }

    pub fn toggle_mute(&mut self, seg: &mut Segmenter, out: &mut Vec<Action>) {
        self.muted = !self.muted;
        if self.muted && self.one_shot.is_none() && seg.in_speech() {
            Self::end_utterance(seg, out);
        }
        if self.muted && self.one_shot.is_none() {
            seg.reset();
        }
        out.push(Action::Activation);
        out.push(Action::Sound(if self.muted { Earcon::Mute } else { Earcon::Unmute }));
    }

    pub fn set_mode(&mut self, mode: Mode, seg: &mut Segmenter, out: &mut Vec<Action>) {
        if mode == self.mode {
            return;
        }
        let was_hands_free = self.hands_free_open();
        self.mode = mode;
        if was_hands_free && !self.hands_free_open() && self.one_shot.is_none() {
            if seg.in_speech() {
                Self::end_utterance(seg, out);
            }
            seg.reset();
        }
        out.push(Action::Activation);
    }

    /// Close a one-shot mic nobody spoke into.
    pub fn tick(&mut self, now: Instant, seg: &mut Segmenter, out: &mut Vec<Action>) {
        if let Some(OneShot::Waiting { deadline, .. }) = self.one_shot
            && now >= deadline
            && !seg.in_speech()
        {
            self.close(seg, out);
        }
    }

    /// The segmenter started an utterance: a one-shot mic is now in use.
    pub fn speech_started(&mut self) {
        if let Some(OneShot::Waiting { source, .. }) = self.one_shot {
            self.one_shot = Some(OneShot::Speaking { source });
        }
    }

    /// The segmenter ended an utterance by itself (end of turn, max length).
    pub fn speech_ended(&mut self, seg: &mut Segmenter, out: &mut Vec<Action>) {
        if matches!(self.one_shot, Some(OneShot::Speaking { .. })) {
            self.close(seg, out);
        }
    }

    /// The brain went away: close everything.
    pub fn reset(&mut self, seg: &mut Segmenter) {
        self.one_shot = None;
        seg.reset();
    }
}

// ------------------------------------------------------------------- earcons

/// A short two-note tone at `rate`, quiet enough not to startle.
pub fn earcon(kind: Earcon, rate: u32) -> Vec<f32> {
    let notes: [(f32, u32); 2] = match kind {
        Earcon::Open => [(660.0, 60), (880.0, 80)],
        Earcon::Close => [(880.0, 60), (660.0, 80)],
        Earcon::Mute => [(523.3, 70), (392.0, 110)],
        Earcon::Unmute => [(392.0, 70), (523.3, 110)],
    };
    let rate_f = rate as f32;
    let fade = (rate_f * 0.006) as usize;
    let mut out = Vec::new();
    for (freq, ms) in notes {
        let n = (rate_f * ms as f32 / 1000.0) as usize;
        for i in 0..n {
            let env = if i < fade {
                i as f32 / fade as f32
            } else if i + fade > n {
                (n - i) as f32 / fade as f32
            } else {
                1.0
            };
            out.push((i as f32 * freq * std::f32::consts::TAU / rate_f).sin() * 0.12 * env);
        }
    }
    out
}

// ---------------------------------------------------------------- key script

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyAction {
    Down,
    Up,
    Tap,
    Mute,
}

impl KeyAction {
    pub fn parse(what: &str) -> Result<Self, String> {
        match what.trim() {
            "down" => Ok(KeyAction::Down),
            "up" => Ok(KeyAction::Up),
            "tap" => Ok(KeyAction::Tap),
            "mute" => Ok(KeyAction::Mute),
            other => Err(format!("unknown key action {other:?} (down, up, tap, mute)")),
        }
    }
}

/// "SECONDS:down|up|tap|mute,...", times counted from when the brain connects.
/// Drives the talk key in tests the way `--mic-script` drives the mic.
pub fn parse_key_script(spec: &str) -> Result<Vec<(Duration, KeyAction)>, String> {
    let mut out = Vec::new();
    for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (at, what) = item.split_once(':').ok_or_else(|| format!("{item:?}: expected SECONDS:ACTION"))?;
        let at: f64 = at.trim().parse().map_err(|_| format!("{item:?}: bad time"))?;
        if !(at >= 0.0 && at.is_finite()) {
            return Err(format!("{item:?}: bad time"));
        }
        let action = KeyAction::parse(what).map_err(|e| format!("{item:?}: {e}"))?;
        out.push((Duration::from_secs_f64(at), action));
    }
    out.sort_by_key(|(at, _)| *at);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vad::SegmenterConfig;

    fn seg() -> Segmenter {
        Segmenter::new(SegmenterConfig {
            threshold: 0.5,
            neg_threshold: 0.35,
            start_frames: 2,
            barge_in_frames: Some(4),
            pause_frames: 3,
            end_frames: 6,
            preroll_frames: 2,
            max_frames: 1000,
        })
    }

    fn speak(gate: &mut Gate, seg: &mut Segmenter, probs: &[f32], out: &mut Vec<Action>) -> Vec<VadEvent> {
        let mut all = Vec::new();
        let mut events = Vec::new();
        for &p in probs {
            if !gate.accepting() {
                continue;
            }
            seg.push(&[p; 4], p, false, &mut events);
            for e in events.drain(..) {
                match &e {
                    VadEvent::Start { .. } => gate.speech_started(),
                    VadEvent::End { .. } => gate.speech_ended(seg, out),
                    _ => {}
                }
                all.push(e);
            }
        }
        all
    }

    fn mic(out: &[Action]) -> Vec<(bool, Source)> {
        out.iter()
            .filter_map(|a| match a {
                Action::Mic { open, source } => Some((*open, *source)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn push_to_talk_is_closed_until_the_key() {
        let gate = Gate::new(Mode::PushToTalk, Duration::from_secs(8));
        assert!(!gate.accepting());
        assert_eq!(gate.source(), Source::HandsFree);
    }

    #[test]
    fn hold_talks_until_release_even_through_long_silence() {
        let t0 = Instant::now();
        let mut gate = Gate::new(Mode::PushToTalk, Duration::from_secs(8));
        let mut seg = seg();
        let mut out = Vec::new();
        gate.talk_down(t0, false, &mut seg, &mut out);
        assert_eq!(mic(&out), [(true, Source::Hotkey)]);
        assert!(out.contains(&Action::Sound(Earcon::Open)));
        let events = speak(&mut gate, &mut seg, &[0.9, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut out);
        assert!(events.iter().all(|e| !matches!(e, VadEvent::End { .. })), "silence must not end a held turn");
        out.clear();
        gate.talk_up(t0 + Duration::from_secs(3), &mut seg, &mut out);
        assert!(matches!(out[0], Action::Vad(VadEvent::End { .. })), "release ends the turn: {out:?}");
        assert_eq!(mic(&out), [(false, Source::Hotkey)]);
        assert!(!gate.accepting());
    }

    #[test]
    fn a_tap_listens_for_one_utterance_then_closes() {
        let t0 = Instant::now();
        let mut gate = Gate::new(Mode::PushToTalk, Duration::from_secs(8));
        let mut seg = seg();
        let mut out = Vec::new();
        gate.talk_down(t0, false, &mut seg, &mut out);
        gate.talk_up(t0 + Duration::from_millis(120), &mut seg, &mut out);
        assert!(gate.accepting(), "a tap keeps the mic open");
        assert_eq!(mic(&out), [(true, Source::Hotkey)]);
        let mut probs = vec![0.9; 3];
        probs.extend([0.0; 6]);
        let events = speak(&mut gate, &mut seg, &probs, &mut out);
        assert!(matches!(events.last(), Some(VadEvent::End { .. })));
        assert_eq!(mic(&out), [(true, Source::Hotkey), (false, Source::Hotkey)]);
        assert!(!gate.accepting(), "closed after the one utterance");
    }

    #[test]
    fn a_tap_with_no_speech_times_out() {
        let t0 = Instant::now();
        let mut gate = Gate::new(Mode::PushToTalk, Duration::from_secs(8));
        let mut seg = seg();
        let mut out = Vec::new();
        gate.tap(t0, false, &mut seg, &mut out);
        gate.tick(t0 + Duration::from_secs(7), &mut seg, &mut out);
        assert!(gate.accepting());
        gate.tick(t0 + Duration::from_secs(9), &mut seg, &mut out);
        assert!(!gate.accepting());
        assert_eq!(mic(&out), [(true, Source::Hotkey), (false, Source::Hotkey)]);
    }

    #[test]
    fn a_long_silent_hold_just_closes() {
        let t0 = Instant::now();
        let mut gate = Gate::new(Mode::PushToTalk, Duration::from_secs(8));
        let mut seg = seg();
        let mut out = Vec::new();
        gate.talk_down(t0, false, &mut seg, &mut out);
        gate.talk_up(t0 + Duration::from_secs(1), &mut seg, &mut out);
        assert!(!gate.accepting());
        assert!(out.iter().all(|a| !matches!(a, Action::Vad(_))));
    }

    #[test]
    fn the_key_cuts_aadi_off_first() {
        let t0 = Instant::now();
        let mut gate = Gate::new(Mode::PushToTalk, Duration::from_secs(8));
        let mut seg = seg();
        let mut out = Vec::new();
        gate.talk_down(t0, true, &mut seg, &mut out);
        assert_eq!(out[0], Action::Cut);
    }

    #[test]
    fn wake_word_mode_never_flushes_for_hands_free_speech() {
        let t0 = Instant::now();
        let mut gate = Gate::new(Mode::WakeWord, Duration::from_secs(8));
        let mut seg = seg();
        assert!(gate.accepting());
        assert!(!gate.flush_on_barge_in());
        let mut out = Vec::new();
        gate.talk_down(t0, false, &mut seg, &mut out);
        assert!(gate.flush_on_barge_in(), "the talk key always may");
        let always = Gate::new(Mode::AlwaysOn, Duration::from_secs(8));
        assert!(always.flush_on_barge_in());
    }

    #[test]
    fn the_key_ends_a_hands_free_utterance_and_starts_its_own() {
        let t0 = Instant::now();
        let mut gate = Gate::new(Mode::WakeWord, Duration::from_secs(8));
        let mut seg = seg();
        let mut out = Vec::new();
        speak(&mut gate, &mut seg, &[0.9, 0.9, 0.9], &mut out);
        assert!(seg.in_speech());
        gate.talk_down(t0, false, &mut seg, &mut out);
        assert!(matches!(out[0], Action::Vad(VadEvent::End { .. })));
        assert!(!seg.in_speech());
        assert_eq!(gate.source(), Source::Hotkey);
    }

    #[test]
    fn mute_stops_hands_free_listening_but_not_the_key() {
        let t0 = Instant::now();
        let mut gate = Gate::new(Mode::AlwaysOn, Duration::from_secs(8));
        let mut seg = seg();
        let mut out = Vec::new();
        gate.toggle_mute(&mut seg, &mut out);
        assert!(gate.muted && !gate.accepting());
        assert_eq!(out, [Action::Activation, Action::Sound(Earcon::Mute)]);
        gate.tap(t0, false, &mut seg, &mut out);
        assert!(gate.accepting(), "the talk key still works while muted");
    }

    #[test]
    fn listen_opens_once_and_extends_a_waiting_mic() {
        let t0 = Instant::now();
        let mut gate = Gate::new(Mode::PushToTalk, Duration::from_secs(8));
        let mut seg = seg();
        let mut out = Vec::new();
        gate.listen(t0, Some(Duration::from_secs(30)), &mut seg, &mut out);
        assert_eq!(mic(&out), [(true, Source::Listen)]);
        assert_eq!(gate.source(), Source::Listen);
        gate.tick(t0 + Duration::from_secs(20), &mut seg, &mut out);
        assert!(gate.accepting());
        gate.tick(t0 + Duration::from_secs(31), &mut seg, &mut out);
        assert!(!gate.accepting());
    }

    #[test]
    fn switching_to_push_to_talk_ends_hands_free_speech() {
        let mut gate = Gate::new(Mode::AlwaysOn, Duration::from_secs(8));
        let mut seg = seg();
        let mut out = Vec::new();
        speak(&mut gate, &mut seg, &[0.9, 0.9, 0.9], &mut out);
        gate.set_mode(Mode::PushToTalk, &mut seg, &mut out);
        assert!(matches!(out[0], Action::Vad(VadEvent::End { .. })));
        assert_eq!(out.last(), Some(&Action::Activation));
        assert!(!gate.accepting());
    }

    #[test]
    fn key_scripts_parse() {
        let s = parse_key_script("2.5:up, 1:down,4:tap,5:mute").unwrap();
        assert_eq!(s[0], (Duration::from_secs(1), KeyAction::Down));
        assert_eq!(s[1], (Duration::from_millis(2500), KeyAction::Up));
        assert_eq!(s.len(), 4);
        assert!(parse_key_script("1:jump").is_err());
        assert!(parse_key_script("x:down").is_err());
    }

    #[test]
    fn earcons_are_short_and_quiet() {
        let tone = earcon(Earcon::Open, 48_000);
        assert!(tone.len() < 48_000 / 5);
        assert!(tone.iter().all(|s| s.abs() <= 0.12));
    }
}
