//! The parts of `config.toml` that aadi-core reads. Sections that only the
//! Python side uses (llm, speech, ...) are ignored here.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

pub const CONFIG_FILENAME: &str = "config.toml";

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Config {
    pub audio: AudioConfig,
    pub vad: VadConfig,
    pub activation: ActivationConfig,
    pub ui: UiConfig,
    pub ipc: IpcConfig,
    pub logging: LoggingConfig,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AudioConfig {
    /// Substring of the device name; empty = Windows default.
    pub input_device: String,
    pub output_device: String,
    pub mic_sample_rate: u32,
    pub tts_sample_rate: u32,
    /// Subtract speaker playback from the microphone stream (WebRTC AEC3).
    pub aec: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: String::new(),
            output_device: String::new(),
            mic_sample_rate: 16_000,
            tts_sample_rate: 24_000,
            aec: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VadConfig {
    /// Silero model file; empty = %LOCALAPPDATA%\aadi\models (the brain downloads it).
    pub model: String,
    pub threshold: f32,
    /// Speech needed to start a turn while Aadi is quiet.
    pub min_speech_ms: u32,
    /// false = Aadi can't be interrupted by voice (for open speakers without echo cancelling).
    pub barge_in: bool,
    pub barge_in_min_speech_ms: u32,
    pub end_of_turn_silence_ms: u32,
    pub preroll_ms: u32,
    pub max_utterance_s: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            threshold: 0.5,
            min_speech_ms: 100,
            barge_in: true,
            barge_in_min_speech_ms: 200,
            end_of_turn_silence_ms: 600,
            preroll_ms: 300,
            max_utterance_s: 30,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// The mic opens only while the talk key is used.
    #[default]
    PushToTalk,
    /// Always listening (the mute key pauses it).
    AlwaysOn,
    /// Always listening, but the brain only answers utterances that name Aadi.
    WakeWord,
}

impl Mode {
    pub fn hands_free(self) -> bool {
        self != Mode::PushToTalk
    }

    pub fn label(self) -> &'static str {
        match self {
            Mode::PushToTalk => "push to talk",
            Mode::AlwaysOn => "always on",
            Mode::WakeWord => "wake word",
        }
    }
}

impl std::str::FromStr for Mode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "push_to_talk" | "ptt" => Ok(Mode::PushToTalk),
            "always_on" => Ok(Mode::AlwaysOn),
            "wake_word" => Ok(Mode::WakeWord),
            other => Err(format!("unknown mode {other:?} (push_to_talk, always_on, wake_word)")),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ActivationConfig {
    pub mode: Mode,
    /// Tap = listen for one request, hold = talk until released. Also stops Aadi mid-reply.
    pub hotkey: String,
    /// Pauses and resumes hands-free listening. Empty = no key.
    pub mute_hotkey: String,
    /// Read by the brain only.
    pub wake_word: String,
    /// After a tap: how long to wait for speech before closing the mic again.
    pub listen_timeout_s: f32,
    /// Short tones when the mic opens and closes.
    pub sounds: bool,
}

impl Default for ActivationConfig {
    fn default() -> Self {
        Self {
            mode: Mode::PushToTalk,
            hotkey: "ctrl+alt+a".into(),
            mute_hotkey: "ctrl+alt+m".into(),
            wake_word: "hey aadi".into(),
            listen_timeout_s: 8.0,
            sounds: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UiConfig {
    /// Tray icon with the current state and a menu.
    pub tray: bool,
    /// The glass notch at the top of the screen (state, captions, controls).
    pub notch: bool,
    /// How the notch's glass looks.
    pub glass: Glass,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self { tray: true, notch: true, glass: Glass::Refract }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Glass {
    /// Refracts what is behind it. The notch captures the screen under itself
    /// and is left out of screenshots and screen sharing.
    Refract,
    /// Smoked glass with no screen capture (shows up in screenshots).
    Frosted,
}

impl Glass {
    pub fn label(self) -> &'static str {
        match self {
            Glass::Refract => "refract",
            Glass::Frosted => "frosted",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IpcConfig {
    pub host: String,
    pub port: u16,
}

impl Default for IpcConfig {
    fn default() -> Self {
        Self { host: "127.0.0.1".into(), port: 8765 }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoggingConfig {
    pub level: String,
    pub dir: String,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self { level: "info".into(), dir: "logs".into() }
    }
}

/// Find config.toml: explicit path, then $AADI_CONFIG, then the current folder
/// and its parents, then the folders above the executable (target/debug -> repo).
pub fn find_config(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        if !path.is_file() {
            bail!("config file not found: {}", path.display());
        }
        return Ok(path.to_path_buf());
    }
    if let Ok(env_path) = std::env::var("AADI_CONFIG") {
        let path = PathBuf::from(env_path.trim());
        if !path.is_file() {
            bail!("AADI_CONFIG points to a missing file: {}", path.display());
        }
        return Ok(path);
    }
    let mut roots = vec![std::env::current_dir()?];
    if let Ok(exe) = std::env::current_exe() {
        roots.push(exe);
    }
    for root in roots {
        for dir in root.ancestors() {
            let candidate = dir.join(CONFIG_FILENAME);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    bail!("could not find {CONFIG_FILENAME}; run from the project folder, pass --config, or set AADI_CONFIG")
}

pub fn load(explicit: Option<&Path>) -> Result<(Config, PathBuf)> {
    let path = find_config(explicit)?;
    let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let config: Config = toml::from_str(&text).with_context(|| format!("invalid settings in {}", path.display()))?;
    Ok((config, path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_config_parses() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(CONFIG_FILENAME);
        let (config, _) = load(Some(&path)).expect("repo config.toml should parse");
        assert_eq!(config.audio.mic_sample_rate, 16_000);
        assert_eq!(config.audio.tts_sample_rate, 24_000);
        assert_eq!(config.ipc.port, 8765);
        assert!(!config.activation.hotkey.is_empty());
    }

    #[test]
    fn modes_parse_from_toml_and_flags() {
        let c: Config = toml::from_str("[activation]\nmode = \"wake_word\"\n").unwrap();
        assert_eq!(c.activation.mode, Mode::WakeWord);
        assert_eq!("always-on".parse::<Mode>(), Ok(Mode::AlwaysOn));
        assert!("sometimes".parse::<Mode>().is_err());
        assert!(toml::from_str::<Config>("[activation]\nmode = \"sometimes\"\n").is_err());
    }

    #[test]
    fn python_only_sections_are_ignored_but_typos_in_ours_are_not() {
        let ok: Config = toml::from_str("[llm]\nprovider = \"groq\"\n[audio]\ninput_device = \"USB\"\n").unwrap();
        assert_eq!(ok.audio.input_device, "USB");
        assert!(toml::from_str::<Config>("[audio]\ninput_devise = \"USB\"\n").is_err());
    }
}
