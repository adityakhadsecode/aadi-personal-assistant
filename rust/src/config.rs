//! The parts of `config.toml` that aadi-core reads. Sections that only the
//! Python side uses (llm, speech, ...) are ignored here.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;

pub const CONFIG_FILENAME: &str = "config.toml";

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Config {
    pub audio: AudioConfig,
    pub vad: VadConfig,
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
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: String::new(),
            output_device: String::new(),
            mic_sample_rate: 16_000,
            tts_sample_rate: 24_000,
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
    }

    #[test]
    fn python_only_sections_are_ignored_but_typos_in_ours_are_not() {
        let ok: Config = toml::from_str("[llm]\nprovider = \"groq\"\n[audio]\ninput_device = \"USB\"\n").unwrap();
        assert_eq!(ok.audio.input_device, "USB");
        assert!(toml::from_str::<Config>("[audio]\ninput_devise = \"USB\"\n").is_err());
    }
}
