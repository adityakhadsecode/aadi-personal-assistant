//! Voice activity detection: Silero VAD (ONNX) plus the segmenter that turns
//! per-frame speech probabilities into utterances and barge-ins.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::config::VadConfig;

/// Silero works on 16 kHz audio in 512-sample (32 ms) frames.
pub const RATE: u32 = 16_000;
pub const FRAME: usize = 512;
pub const FRAME_MS: u32 = 32;
/// The model also needs the last 64 samples of the previous frame.
const CONTEXT: usize = 64;
const STATE_LEN: usize = 2 * 128;

/// File name of the model the brain downloads (silero-vad v6.2.3, MIT).
pub const MODEL_FILE: &str = "silero_vad_v6.2.3.onnx";

pub fn default_model_path() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("aadi").join("models").join(MODEL_FILE)
}

pub fn model_path(config: &VadConfig) -> PathBuf {
    if config.model.trim().is_empty() {
        default_model_path()
    } else {
        PathBuf::from(config.model.trim())
    }
}

pub struct Silero {
    session: Session,
    _env: ort::environment::Environment,
    state: Vec<f32>,
    context: [f32; CONTEXT],
    input: Vec<f32>,
}

impl Silero {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.is_file() {
            bail!(
                "Silero VAD model not found at {}. `uv run aadi-brain voice` downloads it, \
                 or set [vad].model in config.toml",
                path.display()
            );
        }
        let env = ort::init().with_name("aadi-core").build().map_err(|e| anyhow!("onnxruntime: {e}"))?;
        let session = build_session(&env, path).map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        Ok(Self { session, _env: env, state: vec![0.0; STATE_LEN], context: [0.0; CONTEXT], input: Vec::with_capacity(CONTEXT + FRAME) })
    }

    /// Speech probability (0..1) of one 512-sample 16 kHz frame.
    pub fn prob(&mut self, frame: &[f32]) -> Result<f32> {
        if frame.len() != FRAME {
            bail!("Silero needs {FRAME}-sample frames, got {}", frame.len());
        }
        self.input.clear();
        self.input.extend_from_slice(&self.context);
        self.input.extend_from_slice(frame);
        self.context.copy_from_slice(&frame[FRAME - CONTEXT..]);

        let input = Tensor::from_array(([1usize, CONTEXT + FRAME], self.input.clone()))?;
        let state = Tensor::from_array(([2usize, 1, 128], self.state.clone()))?;
        let sr = Tensor::from_array(((), vec![RATE as i64]))?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => input, "state" => state, "sr" => sr])
            .context("running Silero VAD")?;
        let (_, prob) = outputs["output"].try_extract_tensor::<f32>()?;
        let p = prob.first().copied().unwrap_or(0.0);
        let (_, new_state) = outputs["stateN"].try_extract_tensor::<f32>()?;
        if new_state.len() == STATE_LEN {
            self.state.copy_from_slice(new_state);
        }
        Ok(p)
    }
}

fn build_session(env: &ort::environment::Environment, path: &Path) -> ort::Result<Session> {
    // One thread: a 32 ms frame takes well under a millisecond, and the engine
    // thread must not fight Parakeet and Phonon for cores.
    let mut builder = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(1)?
        .with_inter_threads(1)?;
    builder.commit_from_file(path)
}

// ----------------------------------------------------------------- segmenter

#[derive(Debug, Clone, PartialEq)]
pub enum VadEvent {
    /// Speech confirmed. `preroll` holds the audio from shortly before the
    /// onset up to now. `barge_in` = it started while Aadi was talking.
    Start { barge_in: bool, preroll: Vec<f32> },
    /// One more frame of the current utterance.
    Audio(Vec<f32>),
    /// Silence long enough to start transcribing early (speech may resume).
    Pause,
    /// Speech came back after a `Pause`.
    Resume,
    /// End of the utterance.
    End { speech_ms: u32, total_ms: u32, forced: bool },
}

#[derive(Debug, Clone)]
pub struct SegmenterConfig {
    pub threshold: f32,
    pub neg_threshold: f32,
    pub start_frames: usize,
    /// `None` = never interrupt Aadi (half duplex, for open speakers).
    pub barge_in_frames: Option<usize>,
    pub pause_frames: usize,
    pub end_frames: usize,
    pub preroll_frames: usize,
    pub max_frames: usize,
}

fn frames(ms: u32) -> usize {
    (ms as usize).div_ceil(FRAME_MS as usize).max(1)
}

impl SegmenterConfig {
    pub fn from_config(c: &VadConfig) -> Self {
        let end_frames = frames(c.end_of_turn_silence_ms);
        Self {
            threshold: c.threshold,
            // Silero's own hysteresis: speech continues until 0.15 below the start threshold.
            neg_threshold: (c.threshold - 0.15).max(0.01),
            start_frames: frames(c.min_speech_ms),
            barge_in_frames: c.barge_in.then(|| frames(c.barge_in_min_speech_ms)),
            pause_frames: frames(200).min(end_frames.div_ceil(2)).max(1),
            end_frames,
            preroll_frames: (c.preroll_ms as usize).div_ceil(FRAME_MS as usize),
            max_frames: frames(c.max_utterance_s * 1000),
        }
    }
}

enum State {
    Idle { run: usize },
    Speech { silence: usize, frames: usize, speech: usize, paused: bool },
}

pub struct Segmenter {
    cfg: SegmenterConfig,
    history: VecDeque<Vec<f32>>,
    state: State,
    /// Push-to-talk key held: silence never ends the utterance (releasing the key does).
    hold: bool,
}

impl Segmenter {
    pub fn new(cfg: SegmenterConfig) -> Self {
        Self { cfg, history: VecDeque::new(), state: State::Idle { run: 0 }, hold: false }
    }

    pub fn in_speech(&self) -> bool {
        matches!(self.state, State::Speech { .. })
    }

    pub fn set_hold(&mut self, hold: bool) {
        self.hold = hold;
    }

    /// Enable or disable voice barge-in at runtime.
    pub fn set_barge_in(&mut self, enabled: bool, min_speech_ms: u32) {
        self.cfg.barge_in_frames = enabled.then(|| frames(min_speech_ms));
    }

    /// End the current utterance now (key released, mic muted). Returns whether one was open.
    pub fn end_now(&mut self, out: &mut Vec<VadEvent>) -> bool {
        let State::Speech { frames, speech, .. } = self.state else {
            return false;
        };
        out.push(VadEvent::End { speech_ms: speech as u32 * FRAME_MS, total_ms: frames as u32 * FRAME_MS, forced: false });
        self.state = State::Idle { run: 0 };
        true
    }

    /// Forget everything, including the pre-roll: audio from before the mic
    /// opened must never reach the brain.
    pub fn reset(&mut self) {
        self.history.clear();
        self.state = State::Idle { run: 0 };
        self.hold = false;
    }

    /// Feed one frame and its speech probability. `playing` = Aadi is talking.
    pub fn push(&mut self, frame: &[f32], prob: f32, playing: bool, out: &mut Vec<VadEvent>) {
        let cfg = &self.cfg;
        match &mut self.state {
            State::Idle { run } => {
                let longest_start = cfg.start_frames.max(cfg.barge_in_frames.unwrap_or(0));
                self.history.push_back(frame.to_vec());
                while self.history.len() > cfg.preroll_frames + longest_start {
                    self.history.pop_front();
                }
                if *run == 0 {
                    if prob >= cfg.threshold {
                        *run = 1;
                    }
                } else if prob >= cfg.neg_threshold {
                    *run += 1;
                } else {
                    *run = 0;
                }
                let needed = if playing { cfg.barge_in_frames } else { Some(cfg.start_frames) };
                if let Some(needed) = needed
                    && *run >= needed
                {
                    let speech = *run;
                    let take = (cfg.preroll_frames + speech).min(self.history.len());
                    let skip = self.history.len() - take;
                    let preroll: Vec<f32> = self.history.iter().skip(skip).flatten().copied().collect();
                    self.history.clear();
                    out.push(VadEvent::Start { barge_in: playing, preroll });
                    self.state = State::Speech { silence: 0, frames: take, speech, paused: false };
                }
            }
            State::Speech { silence, frames, speech, paused } => {
                out.push(VadEvent::Audio(frame.to_vec()));
                *frames += 1;
                if prob >= cfg.threshold || (prob >= cfg.neg_threshold && *silence == 0) {
                    *silence = 0;
                    *speech += 1;
                    if *paused {
                        *paused = false;
                        out.push(VadEvent::Resume);
                    }
                } else {
                    *silence += 1;
                    if *silence == cfg.pause_frames && !*paused {
                        *paused = true;
                        out.push(VadEvent::Pause);
                    }
                }
                let forced = *frames >= cfg.max_frames;
                if (*silence >= cfg.end_frames && !self.hold) || forced {
                    out.push(VadEvent::End {
                        speech_ms: *speech as u32 * FRAME_MS,
                        total_ms: *frames as u32 * FRAME_MS,
                        forced: forced && *silence < cfg.end_frames,
                    });
                    self.state = State::Idle { run: 0 };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> SegmenterConfig {
        SegmenterConfig {
            threshold: 0.5,
            neg_threshold: 0.35,
            start_frames: 3,
            barge_in_frames: Some(7),
            pause_frames: 3,
            end_frames: 10,
            preroll_frames: 4,
            max_frames: 1000,
        }
    }

    /// Run probabilities through the segmenter; each frame is filled with its index.
    fn run(seg: &mut Segmenter, probs: &[f32], playing: bool, first: usize) -> Vec<VadEvent> {
        let mut out = Vec::new();
        for (i, &p) in probs.iter().enumerate() {
            seg.push(&[(first + i) as f32; 2], p, playing, &mut out);
        }
        out
    }

    fn kinds(events: &[VadEvent]) -> String {
        events
            .iter()
            .map(|e| match e {
                VadEvent::Start { barge_in: true, .. } => "B",
                VadEvent::Start { .. } => "S",
                VadEvent::Audio(_) => ".",
                VadEvent::Pause => "p",
                VadEvent::Resume => "r",
                VadEvent::End { .. } => "E",
            })
            .collect()
    }

    #[test]
    fn utterance_with_preroll_pause_and_end() {
        let mut seg = Segmenter::new(cfg());
        let mut probs = vec![0.0; 6];
        probs.extend([0.9, 0.8, 0.9]); // onset at frame 6, confirmed at frame 8
        probs.extend([0.9; 4]);
        probs.extend([0.1; 10]);
        let events = run(&mut seg, &probs, false, 0);
        assert_eq!(kinds(&events), format!("S{}p{}E", ".".repeat(4 + 3), ".".repeat(7)));
        let VadEvent::Start { preroll, .. } = &events[0] else { panic!() };
        // 4 preroll frames before the onset + the 3 onset frames, 2 samples each.
        assert_eq!(preroll.first(), Some(&2.0));
        assert_eq!(preroll.last(), Some(&8.0));
        assert_eq!(preroll.len(), 7 * 2);
        let VadEvent::End { speech_ms, total_ms, forced } = events.last().unwrap() else { panic!() };
        assert_eq!((*speech_ms, *total_ms, *forced), (7 * 32, 21 * 32, false));
    }

    #[test]
    fn short_blips_never_start() {
        let mut seg = Segmenter::new(cfg());
        let events = run(&mut seg, &[0.9, 0.9, 0.1, 0.9, 0.1, 0.0, 0.9, 0.2], false, 0);
        assert!(events.is_empty());
    }

    #[test]
    fn hysteresis_keeps_a_soft_onset_going() {
        let mut seg = Segmenter::new(cfg());
        // 0.4 is under the start threshold but above the release threshold.
        let events = run(&mut seg, &[0.6, 0.4, 0.4], false, 0);
        assert_eq!(kinds(&events), "S");
    }

    #[test]
    fn barge_in_needs_longer_speech_while_aadi_talks() {
        let mut seg = Segmenter::new(cfg());
        let events = run(&mut seg, &[0.9; 5], true, 0);
        assert!(events.is_empty(), "5 frames are not enough to interrupt");
        let events = run(&mut seg, &[0.9; 2], true, 5);
        assert_eq!(kinds(&events), "B");
    }

    #[test]
    fn half_duplex_ignores_speech_while_playing() {
        let mut c = cfg();
        c.barge_in_frames = None;
        let mut seg = Segmenter::new(c);
        assert!(run(&mut seg, &[0.9; 50], true, 0).is_empty());
        assert_eq!(kinds(&run(&mut seg, &[0.9], false, 50)), "S");
    }

    #[test]
    fn speech_resuming_after_a_pause_continues_the_same_utterance() {
        let mut seg = Segmenter::new(cfg());
        let mut probs = vec![0.9; 3];
        probs.extend([0.1; 4]); // pause after 3 silent frames
        probs.extend([0.9; 2]);
        probs.extend([0.0; 10]);
        let k = kinds(&run(&mut seg, &probs, false, 0));
        // start | 4 silent frames, pause after 3 | speech, resume | 10 silent: pause, end
        assert_eq!(k, "S...p..r....p.......E");
    }

    #[test]
    fn holding_the_key_ignores_silence_until_released() {
        let mut seg = Segmenter::new(cfg());
        seg.set_hold(true);
        let mut probs = vec![0.9; 3];
        probs.extend([0.0; 30]); // far past end_frames
        let k = kinds(&run(&mut seg, &probs, false, 0));
        assert!(!k.contains('E'), "silence must not end a held utterance: {k}");
        assert!(k.contains('p'), "early transcription still gets its pause");
        assert!(seg.in_speech());
        let mut out = Vec::new();
        assert!(seg.end_now(&mut out));
        assert!(matches!(out[..], [VadEvent::End { speech_ms: 96, forced: false, .. }]));
        assert!(!seg.in_speech());
        assert!(!seg.end_now(&mut out), "nothing left to end");
    }

    #[test]
    fn reset_drops_the_preroll() {
        let mut seg = Segmenter::new(cfg());
        run(&mut seg, &[0.0; 6], false, 0);
        seg.reset();
        let events = run(&mut seg, &[0.9; 3], false, 100);
        let VadEvent::Start { preroll, .. } = &events[0] else { panic!() };
        assert_eq!(preroll.first(), Some(&100.0), "no audio from before the reset");
    }

    #[test]
    fn long_utterances_are_cut() {
        let mut c = cfg();
        c.max_frames = 20;
        let mut seg = Segmenter::new(c);
        let events = run(&mut seg, &[0.9; 30], false, 0);
        let ends: Vec<_> = events.iter().filter(|e| matches!(e, VadEvent::End { .. })).collect();
        assert_eq!(ends.len(), 1);
        assert!(matches!(ends[0], VadEvent::End { forced: true, .. }));
    }
}
