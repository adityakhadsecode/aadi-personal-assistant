//! The engine thread: owns the microphone, the speaker and the VAD.
//!
//! Each pass (every few ms) it
//! 1. applies commands from the brain (start/stop a reply, TTS audio),
//! 2. moves queued TTS audio into the speaker ring,
//! 3. runs new mic audio through 16 kHz resampling, Silero and the segmenter,
//! 4. reports utterances, and on a barge-in flushes the speaker itself, without
//!    waiting for the brain, then tells the brain how much of the reply was heard.
//!
//! "played" counts are TTS samples (at the TTS rate) of the current reply that
//! reached the speaker: the input for the brain's spoken cursor.
//!
//! The mic gate (`activation.rs`) decides when mic frames reach the segmenter:
//! push to talk only through the talk key or the brain's `listen`; always on
//! and wake word whenever not muted.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ringbuf::traits::Consumer;
use serde::Serialize;
use tokio::sync::mpsc::UnboundedSender;

use crate::activation::{self, Action, Earcon, Gate, KeyAction, Source};
use crate::audio::aec::EchoCanceller;
use crate::audio::capture::MicInput;
use crate::audio::playback::Player;
use crate::audio::resample::Resampler;
use crate::audio::{self};
use crate::config::Mode;
use crate::levels::{self, Levels};
use crate::vad::{self, Segmenter, SegmenterConfig, Silero, VadEvent};

pub enum InputSpec {
    /// Device name substring; empty = Windows default.
    Device(String),
    /// "SECONDS:FILE.wav,..." fake microphone for tests.
    Script(String),
}

pub enum OutputSpec {
    Device(String),
    /// No sound card: a real-time clock, optionally recording what it plays.
    Virtual { rate: u32, record: Option<PathBuf> },
}

pub struct ActivationOptions {
    pub mode: Mode,
    pub listen_timeout: Duration,
    pub sounds: bool,
    /// Scripted talk-key presses for tests (times from when the brain connects).
    pub key_script: Vec<(Duration, KeyAction)>,
    /// For the brain's help text only; the UI thread registers the keys.
    pub hotkey: String,
    pub mute_hotkey: String,
    pub tray: bool,
}

pub struct EngineOptions {
    pub input: InputSpec,
    pub output: OutputSpec,
    /// Subtract speaker audio from the microphone stream (WebRTC AEC3).
    pub aec: bool,
    /// Record the 16 kHz mic stream (before the gate) to this WAV, for echo checks.
    pub record_mic: Option<PathBuf>,
    pub model: PathBuf,
    pub segmenter: SegmenterConfig,
    pub tts_rate: u32,
    pub activation: ActivationOptions,
    /// Live mic and speaker levels for the notch.
    pub levels: Option<Arc<Levels>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineInfo {
    pub input: String,
    pub input_rate: u32,
    pub output: String,
    pub output_rate: u32,
    /// Rate of the mic audio sent to the brain.
    pub mic_rate: u32,
    /// Rate the brain must send TTS audio at.
    pub tts_rate: u32,
    pub aec: bool,
    pub barge_in: bool,
    /// Activation mode at startup; `Event::Activation` reports changes.
    pub mode: Mode,
    pub hotkey: String,
    pub mute_hotkey: String,
    pub tray: bool,
}

pub enum Command {
    /// A new reply starts; the binary audio that follows belongs to it.
    PlayStart { id: u64 },
    PlayAudio(Vec<f32>),
    /// No more audio for this reply; report `PlayDone` once it has been heard.
    PlayEnd { id: u64 },
    /// Cut the current reply now (the brain decided, not the VAD).
    Stop,
    /// Open the mic for one answer (the brain asked a question).
    Listen { timeout: Option<Duration> },
    /// Talk key down (true) / up (false).
    Talk(bool),
    /// Tray "Talk": like a tap of the talk key.
    Tap,
    /// Tray "Stop speaking": cut Aadi off as if the user had barged in.
    Interrupt,
    ToggleMute,
    SetMode(Mode),
    /// Toggle listening open/close chimes at runtime.
    SetSounds(bool),
    /// Toggle voice barge-in at runtime.
    SetBargeIn { enabled: bool, min_speech_ms: u32 },
    /// Reopen microphone, speakers and AEC at runtime without restarting.
    ReopenAudio {
        input: String,
        output: String,
        aec: bool,
        reply: std::sync::mpsc::Sender<std::result::Result<(), String>>,
    },
    /// Tray "Quit": ask the brain to exit.
    Quit,
    /// Tests (scripted mic only): play this WAV into the fake mic now.
    TestSay(PathBuf),
    /// Tests (scripted mic only): press the talk or mute key.
    TestKey(KeyAction),
    /// From the notch to the brain (Allow / Deny on a question).
    ToBrain(serde_json::Value),
    ClientConnected,
    ClientGone,
    Shutdown,
}

#[derive(Debug, Clone)]
pub enum Event {
    SpeechStart { barge_in: bool, source: Source },
    MicAudio(Vec<f32>),
    Pause,
    Resume,
    SpeechEnd { speech_ms: u32, total_ms: u32, forced: bool },
    BargeIn { id: u64, played: u64, played_ms: u64 },
    PlayDone { id: u64, played: u64, played_ms: u64 },
    Stopped { id: Option<u64>, played: u64, played_ms: u64 },
    /// A one-shot mic (talk key or `listen`) opened or closed.
    Mic { open: bool, source: Source },
    Activation { mode: Mode, muted: bool },
    Quit,
    /// A message for the brain from the notch, sent as is.
    ToBrain(serde_json::Value),
}

pub fn spawn(
    opts: EngineOptions,
    commands: Receiver<Command>,
    events: UnboundedSender<Event>,
) -> Result<(EngineInfo, JoinHandle<()>)> {
    let (init_tx, init_rx) = std::sync::mpsc::channel();
    // cpal streams stay on the thread that created them.
    let handle = std::thread::Builder::new().name("engine".into()).spawn(move || match Engine::new(opts, events) {
        Ok(mut engine) => {
            let _ = init_tx.send(Ok(engine.info.clone()));
            engine.run(commands);
        }
        Err(e) => {
            let _ = init_tx.send(Err(e));
        }
    })?;
    let info = init_rx.recv().context("the engine thread stopped during startup")??;
    Ok((info, handle))
}

struct Segment {
    id: u64,
    /// `queued_total` when this reply started: its first frame's index.
    start: u64,
    dev_frames: u64,
    tts_in: u64,
    ended: bool,
}

struct Engine {
    info: EngineInfo,
    mic: MicInput,
    mic_rs: Resampler,
    aec: Option<EchoCanceller>,
    raw_mic_16k: Vec<f32>,
    vad: Silero,
    segmenter: Segmenter,
    player: Player,
    tts_rs: Resampler,
    /// TTS audio at the device rate that did not fit in the speaker ring yet.
    pending: VecDeque<f32>,
    /// Frames ever handed to the speaker path (ring + pending), minus flushed ones.
    queued_total: u64,
    segment: Option<Segment>,
    events: UnboundedSender<Event>,
    vad_buf: Vec<f32>,
    scratch: Vec<f32>,
    resampled: Vec<f32>,
    vad_events: Vec<VadEvent>,
    vad_errors: u64,
    dropped_audio: u64,
    gate: Gate,
    sounds: bool,
    earcons: [Vec<f32>; 4],
    key_script: Vec<(Duration, KeyAction)>,
    key_next: usize,
    script_start: Option<Instant>,
    mic_record: Option<MicRecorder>,
    levels: Option<Arc<Levels>>,
}

type WavFile = hound::WavWriter<std::io::BufWriter<std::fs::File>>;

/// The 16 kHz mic stream as the VAD sees it, written to a WAV (`--record-mic`).
struct MicRecorder {
    writer: WavFile,
    samples: u64,
}

impl MicRecorder {
    fn create(path: &std::path::Path) -> Result<Self> {
        let spec = hound::WavSpec { channels: 1, sample_rate: vad::RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let writer = hound::WavWriter::create(path, spec).with_context(|| format!("creating {}", path.display()))?;
        Ok(Self { writer, samples: 0 })
    }

    fn write(&mut self, pcm: &[f32]) {
        for &v in pcm {
            let _ = self.writer.write_sample((v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16);
        }
        let before = self.samples;
        self.samples += pcm.len() as u64;
        if before / vad::RATE as u64 != self.samples / vad::RATE as u64 {
            let _ = self.writer.flush(); // once a second: the file stays readable if the process is killed
        }
    }
}

impl Engine {
    fn new(opts: EngineOptions, events: UnboundedSender<Event>) -> Result<Self> {
        let host = cpal::default_host();
        let mut mic = match &opts.input {
            InputSpec::Device(name) => {
                let device = match audio::pick_input(&host, name) {
                    Ok(d) => d,
                    Err(e) if !name.trim().is_empty() => {
                        tracing::warn!("configured microphone {name:?} unavailable ({e:#}); falling back to Windows default");
                        audio::pick_input(&host, "")?
                    }
                    Err(e) => return Err(e),
                };
                let label = audio::device_name(&device);
                MicInput::open(&device, label, 2.0)?
            }
            InputSpec::Script(spec) => MicInput::script(spec, 2.0)?,
        };
        let (player, output) = match &opts.output {
            OutputSpec::Device(name) => {
                let device = match audio::pick_output(&host, name) {
                    Ok(d) => d,
                    Err(e) if !name.trim().is_empty() => {
                        tracing::warn!("configured speaker {name:?} unavailable ({e:#}); falling back to Windows default");
                        audio::pick_output(&host, "")?
                    }
                    Err(e) => return Err(e),
                };
                let out_label = audio::device_name(&device);
                match Player::open(&device, 1.0) {
                    Ok(p) => (p, out_label),
                    Err(e) if mic.name.starts_with("Headset (") && !mic.is_scripted() => {
                        // Windows Bluetooth cannot run an HFP Headset mic alongside an A2DP stereo speaker.
                        tracing::warn!(
                            "speaker {out_label:?} conflicted with Bluetooth mic {:?} ({e:#}); falling back to default microphone",
                            mic.name
                        );
                        let fallback_in = audio::pick_input(&host, "")?;
                        let fallback_label = audio::device_name(&fallback_in);
                        mic = MicInput::open(&fallback_in, fallback_label, 2.0)?;
                        (Player::open(&device, 1.0)?, out_label)
                    }
                    Err(e) => return Err(e),
                }
            }
            OutputSpec::Virtual { rate, record } => {
                let label = match record {
                    Some(path) => format!("virtual (recording to {})", path.display()),
                    None => "virtual".into(),
                };
                (Player::virtual_output(*rate, 1.0, record.clone())?, label)
            }
        };
        let vad = Silero::load(&opts.model)?;
        // Skip AEC on scripted test mics and on headphones/earbuds (no speaker-to-mic path).
        let use_aec = opts.aec && !mic.is_scripted() && !crate::audio::aec::is_headphone_output(&output);
        let aec = if use_aec { Some(EchoCanceller::new(player.sample_rate)?) } else { None };
        let mic_record = opts.record_mic.as_deref().map(MicRecorder::create).transpose()?;
        let info = EngineInfo {
            input: mic.name.clone(),
            input_rate: mic.sample_rate,
            output,
            output_rate: player.sample_rate,
            mic_rate: vad::RATE,
            tts_rate: opts.tts_rate,
            aec: aec.is_some(),
            barge_in: opts.segmenter.barge_in_frames.is_some(),
            mode: opts.activation.mode,
            hotkey: opts.activation.hotkey.clone(),
            mute_hotkey: opts.activation.mute_hotkey.clone(),
            tray: opts.activation.tray,
        };
        let rate = player.sample_rate;
        let earcons = [Earcon::Open, Earcon::Close, Earcon::Mute, Earcon::Unmute].map(|k| activation::earcon(k, rate));
        Ok(Self {
            mic_rs: Resampler::new(mic.sample_rate, vad::RATE),
            aec,
            raw_mic_16k: Vec::with_capacity(4 * vad::FRAME),
            tts_rs: Resampler::new(opts.tts_rate, player.sample_rate),
            segmenter: Segmenter::new(opts.segmenter),
            info,
            mic,
            vad,
            player,
            pending: VecDeque::new(),
            queued_total: 0,
            segment: None,
            events,
            vad_buf: Vec::with_capacity(4 * vad::FRAME),
            scratch: vec![0.0; 4096],
            resampled: Vec::with_capacity(8192),
            vad_events: Vec::new(),
            vad_errors: 0,
            dropped_audio: 0,
            gate: Gate::new(opts.activation.mode, opts.activation.listen_timeout),
            sounds: opts.activation.sounds,
            earcons,
            key_script: opts.activation.key_script,
            key_next: 0,
            script_start: None,
            mic_record,
            levels: opts.levels,
        })
    }

    fn run(&mut self, commands: Receiver<Command>) {
        loop {
            match commands.recv_timeout(Duration::from_millis(4)) {
                Ok(cmd) => {
                    if !self.handle(cmd) {
                        return;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            while let Ok(cmd) = commands.try_recv() {
                if !self.handle(cmd) {
                    return;
                }
            }
            self.run_key_script();
            self.tick_gate();
            self.feed_player();
            self.process_mic();
            self.check_done();
            if let Some(levels) = &self.levels {
                levels.set_out(self.player.level());
            }
        }
    }

    fn emit(&self, event: Event) {
        let _ = self.events.send(event);
    }

    fn ms(&self, tts_samples: u64) -> u64 {
        tts_samples * 1000 / self.info.tts_rate as u64
    }

    fn handle(&mut self, cmd: Command) -> bool {
        match cmd {
            Command::PlayStart { id } => {
                if let Some(old) = self.segment.as_ref().map(|s| s.id) {
                    let played = self.cut_playback();
                    self.emit(Event::Stopped { id: Some(old), played, played_ms: self.ms(played) });
                }
                self.tts_rs.reset();
                self.segment = Some(Segment { id, start: self.queued_total, dev_frames: 0, tts_in: 0, ended: false });
            }
            Command::PlayAudio(pcm) => match self.segment.as_mut() {
                Some(seg) if !seg.ended => {
                    seg.tts_in += pcm.len() as u64;
                    self.resampled.clear();
                    self.tts_rs.process(&pcm, &mut self.resampled);
                    seg.dev_frames += self.resampled.len() as u64;
                    self.queued_total += self.resampled.len() as u64;
                    self.pending.extend(self.resampled.iter().copied());
                }
                // Audio still in flight after a barge-in: the user must not hear it.
                _ => self.dropped_audio += pcm.len() as u64,
            },
            Command::PlayEnd { id } => {
                if let Some(seg) = self.segment.as_mut()
                    && seg.id == id
                    && !seg.ended
                {
                    self.resampled.clear();
                    self.tts_rs.finish(&mut self.resampled);
                    seg.dev_frames += self.resampled.len() as u64;
                    self.queued_total += self.resampled.len() as u64;
                    self.pending.extend(self.resampled.iter().copied());
                    seg.ended = true;
                }
            }
            Command::Stop => {
                let id = self.segment.as_ref().map(|s| s.id);
                let played = self.cut_playback();
                self.emit(Event::Stopped { id, played, played_ms: self.ms(played) });
            }
            Command::Listen { timeout } => {
                let mut acts = Vec::new();
                self.gate.listen(Instant::now(), timeout, &mut self.segmenter, &mut acts);
                self.apply(acts);
            }
            Command::Talk(down) => self.key(if down { KeyAction::Down } else { KeyAction::Up }),
            Command::Tap => self.key(KeyAction::Tap),
            Command::ToggleMute => self.key(KeyAction::Mute),
            Command::Interrupt => self.barge_in("tray"),
            Command::SetMode(mode) => {
                let mut acts = Vec::new();
                self.gate.set_mode(mode, &mut self.segmenter, &mut acts);
                self.apply(acts);
            }
            Command::SetSounds(enabled) => {
                self.sounds = enabled;
                tracing::info!("sounds: {}", if enabled { "on" } else { "off" });
            }
            Command::SetBargeIn { enabled, min_speech_ms } => {
                self.segmenter.set_barge_in(enabled, min_speech_ms);
                self.info.barge_in = enabled;
                tracing::info!("barge-in: {}", if enabled { "on" } else { "off" });
            }
            Command::ReopenAudio { input, output, aec, reply } => {
                let res = self.reopen_audio(&input, &output, aec);
                let _ = reply.send(res);
            }
            Command::Quit => self.emit(Event::Quit),
            Command::ToBrain(msg) => self.emit(Event::ToBrain(msg)),
            Command::TestSay(path) => match self.mic.inject_wav(&path) {
                Ok(secs) => tracing::info!("test mic: playing {} ({secs:.1} s)", path.display()),
                Err(e) => tracing::warn!("test_say refused: {e:#}"),
            },
            Command::TestKey(action) => {
                if self.mic.is_scripted() {
                    tracing::info!("test key: {action:?}");
                    self.key(action);
                } else {
                    tracing::warn!("test_key refused: only with a scripted mic");
                }
            }
            Command::ClientConnected => {
                self.mic.start_script();
                self.script_start = Some(Instant::now());
                self.key_next = 0;
                self.gate.reset(&mut self.segmenter);
                self.emit(Event::Activation { mode: self.gate.mode, muted: self.gate.muted });
            }
            Command::ClientGone => {
                self.cut_playback();
                self.gate.reset(&mut self.segmenter);
            }
            Command::Shutdown => return false,
        }
        true
    }

    fn feed_player(&mut self) {
        while !self.pending.is_empty() {
            let (front, _) = self.pending.as_slices();
            let n = self.player.push(front);
            if n == 0 {
                break;
            }
            self.pending.drain(..n);
        }
    }

    /// TTS samples of `seg` that reached the speaker.
    fn played_tts(&self, seg: &Segment) -> u64 {
        let frames = self.player.played_frames().saturating_sub(seg.start).min(seg.dev_frames);
        let tts = (frames as f64 * self.info.tts_rate as f64 / self.info.output_rate as f64).round() as u64;
        tts.min(seg.tts_in)
    }

    /// Silence the current reply right now. Returns how much of it was played.
    fn cut_playback(&mut self) -> u64 {
        let Some(seg) = self.segment.take() else {
            return 0;
        };
        match self.player.flush_and_wait(Duration::from_millis(100)) {
            Some(took) => tracing::debug!("speaker flushed in {:.1} ms", took.as_secs_f64() * 1000.0),
            None => tracing::warn!("the speaker did not confirm the flush within 100 ms"),
        }
        self.pending.clear();
        self.tts_rs.reset();
        let played = self.played_tts(&seg);
        self.queued_total = self.player.played_frames();
        played
    }

    fn check_done(&mut self) {
        let done = matches!(&self.segment, Some(seg) if seg.ended && self.pending.is_empty() && self.player.queued_frames() == 0);
        if done && let Some(seg) = self.segment.take() {
            let played = seg.tts_in;
            self.emit(Event::PlayDone { id: seg.id, played, played_ms: self.ms(played) });
        }
    }

    fn process_mic(&mut self) {
        let recorded = self.vad_buf.len();
        if let Some(aec) = self.aec.as_mut() {
            loop {
                let n = self.player.pop_reference(&mut self.scratch);
                if n == 0 {
                    break;
                }
                aec.feed_render(&self.scratch[..n]);
            }
            self.raw_mic_16k.clear();
            loop {
                let n = self.mic.consumer.pop_slice(&mut self.scratch);
                if n == 0 {
                    break;
                }
                self.mic_rs.process(&self.scratch[..n], &mut self.raw_mic_16k);
            }
            aec.process_capture(&self.raw_mic_16k, &mut self.vad_buf);
        } else {
            self.player.discard_reference();
            loop {
                let n = self.mic.consumer.pop_slice(&mut self.scratch);
                if n == 0 {
                    break;
                }
                self.mic_rs.process(&self.scratch[..n], &mut self.vad_buf);
            }
        }
        if let Some(rec) = self.mic_record.as_mut() {
            rec.write(&self.vad_buf[recorded..]);
        }
        if let Some(levels) = &self.levels
            && self.vad_buf.len() > recorded
        {
            levels.set_mic(levels::rms(&self.vad_buf[recorded..]));
        }
        let mut start = 0;
        let mut events = std::mem::take(&mut self.vad_events);
        while self.vad_buf.len() - start >= vad::FRAME {
            let frame = &self.vad_buf[start..start + vad::FRAME];
            let prob = match self.vad.prob(frame) {
                Ok(p) => p,
                Err(e) => {
                    if self.vad_errors == 0 {
                        tracing::error!("VAD failed: {e:#}");
                    }
                    self.vad_errors += 1;
                    0.0
                }
            };
            start += vad::FRAME;
            if !self.gate.accepting() {
                continue; // mic closed: nothing reaches the segmenter or the brain
            }
            // Over a reply, hands-free speech must last long enough to count as a
            // barge-in; with the mic opened on purpose it starts like any turn.
            let playing = self.segment.is_some() && self.gate.source() == Source::HandsFree;
            self.segmenter.push(frame, prob, playing, &mut events);
            for event in events.drain(..) {
                self.on_vad(event);
            }
        }
        self.vad_buf.drain(..start);
        self.vad_events = events;
    }

    fn on_vad(&mut self, event: VadEvent) {
        match event {
            VadEvent::Start { barge_in, preroll } => {
                // Speech over a reply stops it, except a hands-free voice in wake
                // word mode: the brain decides once it knows whether Aadi was addressed.
                let over_reply = barge_in || (self.segment.is_some() && self.gate.source() != Source::HandsFree);
                let flush = over_reply && self.gate.flush_on_barge_in();
                if flush {
                    self.barge_in("voice");
                }
                self.gate.speech_started();
                let source = self.gate.source();
                tracing::debug!("speech start (barge_in={flush}, source={source:?})");
                self.emit(Event::SpeechStart { barge_in: flush, source });
                self.emit(Event::MicAudio(preroll));
            }
            VadEvent::Audio(frame) => self.emit(Event::MicAudio(frame)),
            VadEvent::Pause => self.emit(Event::Pause),
            VadEvent::Resume => self.emit(Event::Resume),
            VadEvent::End { speech_ms, total_ms, forced } => {
                tracing::debug!("speech end: {speech_ms} ms speech, {total_ms} ms total, forced={forced}");
                self.emit(Event::SpeechEnd { speech_ms, total_ms, forced });
                let mut acts = Vec::new();
                self.gate.speech_ended(&mut self.segmenter, &mut acts);
                self.apply(acts);
            }
        }
    }

    /// Stop the current reply as an interruption: the brain commits only what was heard.
    fn barge_in(&mut self, why: &str) {
        let Some(id) = self.segment.as_ref().map(|s| s.id) else {
            return;
        };
        let t = Instant::now();
        let played = self.cut_playback();
        tracing::info!(
            "barge-in ({why}) on reply {id}: cut after {} ms of audio, flush took {:.1} ms",
            self.ms(played),
            t.elapsed().as_secs_f64() * 1000.0
        );
        self.emit(Event::BargeIn { id, played, played_ms: self.ms(played) });
    }

    fn key(&mut self, action: KeyAction) {
        let now = Instant::now();
        let playing = self.segment.is_some();
        let mut acts = Vec::new();
        match action {
            KeyAction::Down => self.gate.talk_down(now, playing, &mut self.segmenter, &mut acts),
            KeyAction::Up => self.gate.talk_up(now, &mut self.segmenter, &mut acts),
            KeyAction::Tap => self.gate.tap(now, playing, &mut self.segmenter, &mut acts),
            KeyAction::Mute => self.gate.toggle_mute(&mut self.segmenter, &mut acts),
        }
        self.apply(acts);
    }

    fn apply(&mut self, actions: Vec<Action>) {
        for action in actions {
            match action {
                Action::Cut => self.barge_in("talk key"),
                Action::Vad(event) => self.on_vad(event),
                Action::Mic { open, source } => {
                    tracing::debug!("mic {} ({source:?})", if open { "open" } else { "closed" });
                    self.emit(Event::Mic { open, source });
                }
                Action::Activation => {
                    tracing::info!("activation: {}{}", self.gate.mode.label(), if self.gate.muted { ", muted" } else { "" });
                    self.emit(Event::Activation { mode: self.gate.mode, muted: self.gate.muted });
                }
                Action::Sound(kind) => self.earcon(kind),
            }
        }
    }

    /// A short tone, only between replies (never mixed into Aadi's voice).
    fn earcon(&mut self, kind: Earcon) {
        if !self.sounds || self.segment.is_some() {
            return;
        }
        let tone = &self.earcons[kind as usize];
        self.queued_total += tone.len() as u64;
        self.pending.extend(tone.iter().copied());
    }

    fn tick_gate(&mut self) {
        let mut acts = Vec::new();
        self.gate.tick(Instant::now(), &mut self.segmenter, &mut acts);
        if !acts.is_empty() {
            self.apply(acts);
        }
    }

    fn run_key_script(&mut self) {
        let Some(start) = self.script_start else {
            return;
        };
        while let Some(&(at, action)) = self.key_script.get(self.key_next) {
            if start.elapsed() < at {
                break;
            }
            self.key_next += 1;
            tracing::info!("scripted key: {action:?}");
            self.key(action);
        }
    }

    fn reopen_audio(&mut self, input: &str, output: &str, aec_want: bool) -> std::result::Result<(), String> {
        if self.mic.is_scripted() {
            return Ok(());
        }
        let host = cpal::default_host();
        let in_dev = audio::pick_input(&host, input).map_err(|e| format!("{e:#}"))?;
        let in_label = audio::device_name(&in_dev);
        let out_dev = audio::pick_output(&host, output).map_err(|e| format!("{e:#}"))?;
        let out_label = audio::device_name(&out_dev);

        // Catch the common Windows Bluetooth HFP mic + A2DP stereo speaker conflict
        // before tearing down the working streams.
        let bt_conflict = in_label.starts_with("Headset (")
            && out_label.starts_with("Headphones (")
            && !out_label.contains("Hands-Free");
        if bt_conflict {
            return Err(format!(
                "Windows Bluetooth can't use \"{in_label}\" (Hands-Free mic) and \"{out_label}\" (Stereo) at the same time. \
                 Use your laptop microphone for stereo audio, or pick the Hands-Free speaker for both."
            ));
        }

        let new_mic = MicInput::open(&in_dev, in_label.clone(), 2.0).map_err(|e| format!("microphone: {e:#}"))?;
        let new_player = Player::open(&out_dev, 1.0).map_err(|e| format!("speakers: {e:#}"))?;
        let use_aec = aec_want && !crate::audio::aec::is_headphone_output(&out_label);
        let new_aec = if use_aec {
            Some(EchoCanceller::new(new_player.sample_rate).map_err(|e| format!("AEC: {e:#}"))?)
        } else {
            None
        };

        self.cut_playback();
        let rate = new_player.sample_rate;
        self.mic = new_mic;
        self.mic_rs = Resampler::new(self.mic.sample_rate, vad::RATE);
        self.player = new_player;
        self.tts_rs = Resampler::new(self.info.tts_rate, rate);
        self.aec = new_aec;
        self.earcons = [Earcon::Open, Earcon::Close, Earcon::Mute, Earcon::Unmute].map(|k| activation::earcon(k, rate));
        self.queued_total = 0;
        self.vad_buf.clear();
        self.raw_mic_16k.clear();
        self.info.input = in_label;
        self.info.input_rate = self.mic.sample_rate;
        self.info.output = out_label;
        self.info.output_rate = rate;
        self.info.aec = self.aec.is_some();
        tracing::info!(
            "audio reloaded: mic={} ({} Hz), speaker={} ({} Hz), aec={}",
            self.info.input,
            self.info.input_rate,
            self.info.output,
            self.info.output_rate,
            if self.info.aec { "on" } else { "off" }
        );
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if self.dropped_audio > 0 {
            tracing::debug!("dropped {} late TTS samples after interruptions", self.dropped_audio);
        }
        if let Some(rec) = self.mic_record.take() {
            let _ = rec.writer.finalize();
        }
    }
}
