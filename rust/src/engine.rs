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

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ringbuf::traits::Consumer;
use serde::Serialize;
use tokio::sync::mpsc::UnboundedSender;

use crate::audio::capture::MicInput;
use crate::audio::playback::Player;
use crate::audio::resample::Resampler;
use crate::audio::{self};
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

pub struct EngineOptions {
    pub input: InputSpec,
    pub output: OutputSpec,
    pub model: PathBuf,
    pub segmenter: SegmenterConfig,
    pub tts_rate: u32,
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
    pub barge_in: bool,
}

pub enum Command {
    /// A new reply starts; the binary audio that follows belongs to it.
    PlayStart { id: u64 },
    PlayAudio(Vec<f32>),
    /// No more audio for this reply; report `PlayDone` once it has been heard.
    PlayEnd { id: u64 },
    /// Cut the current reply now (the brain decided, not the VAD).
    Stop,
    ClientConnected,
    ClientGone,
    Shutdown,
}

#[derive(Debug, Clone)]
pub enum Event {
    SpeechStart { barge_in: bool },
    MicAudio(Vec<f32>),
    Pause,
    Resume,
    SpeechEnd { speech_ms: u32, total_ms: u32, forced: bool },
    BargeIn { id: u64, played: u64, played_ms: u64 },
    PlayDone { id: u64, played: u64, played_ms: u64 },
    Stopped { id: Option<u64>, played: u64, played_ms: u64 },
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
}

impl Engine {
    fn new(opts: EngineOptions, events: UnboundedSender<Event>) -> Result<Self> {
        let host = cpal::default_host();
        let mic = match &opts.input {
            InputSpec::Device(name) => {
                let device = audio::pick_input(&host, name)?;
                let label = audio::device_name(&device);
                MicInput::open(&device, label, 2.0)?
            }
            InputSpec::Script(spec) => MicInput::script(spec, 2.0)?,
        };
        let (player, output) = match &opts.output {
            OutputSpec::Device(name) => {
                let device = audio::pick_output(&host, name)?;
                (Player::open(&device, 1.0)?, audio::device_name(&device))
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
        let info = EngineInfo {
            input: mic.name.clone(),
            input_rate: mic.sample_rate,
            output,
            output_rate: player.sample_rate,
            mic_rate: vad::RATE,
            tts_rate: opts.tts_rate,
            barge_in: opts.segmenter.barge_in_frames.is_some(),
        };
        Ok(Self {
            mic_rs: Resampler::new(mic.sample_rate, vad::RATE),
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
            self.feed_player();
            self.process_mic();
            self.check_done();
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
            Command::ClientConnected => {
                self.mic.start_script();
            }
            Command::ClientGone => {
                self.cut_playback();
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
        loop {
            let n = self.mic.consumer.pop_slice(&mut self.scratch);
            if n == 0 {
                break;
            }
            self.mic_rs.process(&self.scratch[..n], &mut self.vad_buf);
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
            let playing = self.segment.is_some();
            self.segmenter.push(frame, prob, playing, &mut events);
            start += vad::FRAME;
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
                if barge_in && let Some(id) = self.segment.as_ref().map(|s| s.id) {
                    let t = Instant::now();
                    let played = self.cut_playback();
                    tracing::info!(
                        "barge-in on reply {id}: cut after {} ms of audio, flush took {:.1} ms",
                        self.ms(played),
                        t.elapsed().as_secs_f64() * 1000.0
                    );
                    self.emit(Event::BargeIn { id, played, played_ms: self.ms(played) });
                }
                tracing::debug!("speech start (barge_in={barge_in})");
                self.emit(Event::SpeechStart { barge_in });
                self.emit(Event::MicAudio(preroll));
            }
            VadEvent::Audio(frame) => self.emit(Event::MicAudio(frame)),
            VadEvent::Pause => self.emit(Event::Pause),
            VadEvent::Resume => self.emit(Event::Resume),
            VadEvent::End { speech_ms, total_ms, forced } => {
                tracing::debug!("speech end: {speech_ms} ms speech, {total_ms} ms total, forced={forced}");
                self.emit(Event::SpeechEnd { speech_ms, total_ms, forced });
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if self.dropped_audio > 0 {
            tracing::debug!("dropped {} late TTS samples after interruptions", self.dropped_audio);
        }
    }
}
