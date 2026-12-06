//! The settings window's model: read the editable values from config.toml,
//! write them back without losing comments or anything else in the file, and
//! keep the provider's API key in `.env` (never in config.toml).

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as Json};
use toml_edit::{DocumentMut, Item, Value};

pub const PROVIDERS: [&str; 4] = ["groq", "openai", "anthropic", "custom"];
const MODES: [&str; 3] = ["push_to_talk", "always_on", "wake_word"];
const BACKENDS: [&str; 2] = ["direct", "hermes"];
const GLASS: [&str; 2] = ["refract", "frosted"];

/// What the settings window edits. Strings are trimmed; empty device = Windows default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Values {
    pub mode: String,
    pub hotkey: String,
    pub mute_hotkey: String,
    pub wake_word: String,
    pub sounds: bool,
    pub barge_in: bool,
    pub aec: bool,
    pub input_device: String,
    pub output_device: String,
    pub stt_model: String,
    pub tts_model: String,
    pub voice: String,
    pub speed: f64,
    pub backend: String,
    pub provider: String,
    pub model: String,
    pub notch: bool,
    pub glass: String,
    pub tray: bool,
}

pub struct Settings {
    pub config_path: PathBuf,
    doc: DocumentMut,
}

fn get<'a>(doc: &'a DocumentMut, path: &[&str]) -> Option<&'a Item> {
    let mut item = doc.as_item();
    for key in path {
        item = item.get(key)?;
    }
    Some(item)
}

fn get_str(doc: &DocumentMut, path: &[&str], default: &str) -> String {
    get(doc, path).and_then(Item::as_str).unwrap_or(default).to_string()
}

fn get_bool(doc: &DocumentMut, path: &[&str], default: bool) -> bool {
    get(doc, path).and_then(Item::as_bool).unwrap_or(default)
}

fn get_f64(doc: &DocumentMut, path: &[&str], default: f64) -> f64 {
    get(doc, path)
        .and_then(|i| i.as_float().or_else(|| i.as_integer().map(|n| n as f64)))
        .unwrap_or(default)
}

/// Set a value, keeping the comment after it (`mode = "x"   # ...`).
fn set(doc: &mut DocumentMut, path: &[&str], new: Value) {
    let (last, tables) = path.split_last().expect("a non-empty path");
    let mut item = doc.as_item_mut();
    for key in tables {
        if item.get(key).is_none() {
            item[key] = toml_edit::table();
        }
        item = &mut item[key];
    }
    match item.get_mut(last).and_then(Item::as_value_mut) {
        Some(old) => {
            let decor = old.decor().clone();
            *old = new;
            *old.decor_mut() = decor;
        }
        None => item[last] = Item::Value(new),
    }
}

fn one_line(what: &str, s: &str) -> Result<String> {
    let s = s.trim();
    if s.contains(['\n', '\r']) {
        bail!("{what} must be one line");
    }
    Ok(s.to_string())
}

fn one_of(what: &str, s: &str, allowed: &[&str]) -> Result<String> {
    if allowed.contains(&s) {
        Ok(s.to_string())
    } else {
        bail!("{what} must be one of {}", allowed.join(", "))
    }
}

impl Settings {
    pub fn load(config_path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(config_path).with_context(|| format!("reading {}", config_path.display()))?;
        let doc = text.parse::<DocumentMut>().with_context(|| format!("parsing {}", config_path.display()))?;
        Ok(Self { config_path: config_path.to_path_buf(), doc })
    }

    pub fn env_path(&self) -> PathBuf {
        self.config_path.parent().unwrap_or(Path::new(".")).join(".env")
    }

    pub fn values(&self) -> Values {
        let d = &self.doc;
        let provider = get_str(d, &["llm", "provider"], "groq");
        Values {
            mode: get_str(d, &["activation", "mode"], "push_to_talk"),
            hotkey: get_str(d, &["activation", "hotkey"], "ctrl+alt+a"),
            mute_hotkey: get_str(d, &["activation", "mute_hotkey"], "ctrl+alt+m"),
            wake_word: get_str(d, &["activation", "wake_word"], "hey aadi"),
            sounds: get_bool(d, &["activation", "sounds"], true),
            barge_in: get_bool(d, &["vad", "barge_in"], true),
            aec: get_bool(d, &["audio", "aec"], true),
            input_device: get_str(d, &["audio", "input_device"], ""),
            output_device: get_str(d, &["audio", "output_device"], ""),
            stt_model: get_str(d, &["speech", "stt", "model"], "nemo-parakeet-tdt-0.6b-v3"),
            tts_model: get_str(d, &["speech", "tts", "model"], "hf://gradium/phonon-31m-en"),
            voice: get_str(d, &["speech", "tts", "voice"], "Easton"),
            speed: get_f64(d, &["speech", "tts", "speed"], 0.0),
            backend: get_str(d, &["agent", "backend"], "direct"),
            model: get_str(d, &["llm", &provider, "model"], ""),
            provider,
            notch: get_bool(d, &["ui", "notch"], true),
            glass: get_str(d, &["ui", "glass"], "refract"),
            tray: get_bool(d, &["ui", "tray"], true),
        }
    }

    /// Model and key variable of each provider, so the window can switch between them.
    pub fn providers(&self) -> Json {
        let mut out = serde_json::Map::new();
        for p in PROVIDERS {
            let default_env = format!("{}_API_KEY", if p == "custom" { "CUSTOM_LLM" } else { p }).to_uppercase();
            let env = get_str(&self.doc, &["llm", p, "api_key_env"], &default_env);
            out.insert(
                p.into(),
                json!({
                    "model": get_str(&self.doc, &["llm", p, "model"], ""),
                    "key_env": env,
                    "key_set": key_is_set(&self.env_path(), &env),
                }),
            );
        }
        Json::Object(out)
    }

    /// Check and store new values. Returns the labels of what changed.
    pub fn apply(&mut self, v: &Values) -> Result<Vec<&'static str>> {
        let before = self.values();
        let mode = one_of("listening mode", &v.mode, &MODES)?;
        let backend = one_of("agent", &v.backend, &BACKENDS)?;
        let provider = one_of("provider", &v.provider, &PROVIDERS)?;
        let glass = one_of("glass", &v.glass, &GLASS)?;
        if !(-1.0..=1.0).contains(&v.speed) {
            bail!("speed must be between -1 and 1");
        }
        let hotkey = one_line("talk key", &v.hotkey)?;
        if hotkey.is_empty() {
            bail!("the talk key can't be empty");
        }
        let stt_model = one_line("speech-to-text model", &v.stt_model)?;
        if stt_model.is_empty() {
            bail!("speech-to-text model can't be empty");
        }
        let tts_model = one_line("text-to-speech model", &v.tts_model)?;
        if tts_model.is_empty() {
            bail!("text-to-speech model can't be empty");
        }
        let d = &mut self.doc;
        set(d, &["activation", "mode"], mode.into());
        set(d, &["activation", "hotkey"], hotkey.into());
        set(d, &["activation", "mute_hotkey"], one_line("mute key", &v.mute_hotkey)?.into());
        set(d, &["activation", "wake_word"], one_line("wake word", &v.wake_word)?.to_lowercase().into());
        set(d, &["activation", "sounds"], v.sounds.into());
        set(d, &["vad", "barge_in"], v.barge_in.into());
        set(d, &["audio", "aec"], v.aec.into());
        set(d, &["audio", "input_device"], one_line("microphone", &v.input_device)?.into());
        set(d, &["audio", "output_device"], one_line("speaker", &v.output_device)?.into());
        set(d, &["speech", "stt", "model"], stt_model.into());
        set(d, &["speech", "tts", "model"], tts_model.into());
        set(d, &["speech", "tts", "voice"], one_line("voice", &v.voice)?.into());
        set(d, &["speech", "tts", "speed"], ((v.speed * 100.0).round() / 100.0).into());
        set(d, &["agent", "backend"], backend.into());
        set(d, &["llm", "provider"], provider.clone().into());
        set(d, &["llm", &provider, "model"], one_line("model", &v.model)?.into());
        set(d, &["ui", "notch"], v.notch.into());
        set(d, &["ui", "glass"], glass.into());
        set(d, &["ui", "tray"], v.tray.into());
        let after = self.values();
        Ok(changed(&before, &after))
    }

    pub fn save(&self) -> Result<()> {
        write_atomic(&self.config_path, &self.doc.to_string())
    }
}

/// Labels of what changed (used for live hot-reload routing and status text).
fn changed(a: &Values, b: &Values) -> Vec<&'static str> {
    let mut out = Vec::new();
    let mut check = |differs: bool, label: &'static str| {
        if differs {
            out.push(label);
        }
    };
    check(a.mode != b.mode, "listening mode");
    check(a.hotkey != b.hotkey || a.mute_hotkey != b.mute_hotkey, "keys");
    check(a.wake_word != b.wake_word, "wake word");
    check(a.sounds != b.sounds, "sounds");
    check(a.barge_in != b.barge_in, "interruptions");
    check(a.input_device != b.input_device || a.output_device != b.output_device || a.aec != b.aec, "devices");
    check(a.stt_model != b.stt_model, "STT model");
    check(a.tts_model != b.tts_model, "TTS model");
    check(a.voice != b.voice || a.speed != b.speed, "voice");
    check(a.backend != b.backend || a.provider != b.provider || a.model != b.model, "model");
    check(a.notch != b.notch || a.glass != b.glass, "notch");
    check(a.tray != b.tray, "tray");
    out
}

fn write_atomic(path: &Path, text: &str) -> Result<()> {
    let tmp = path.with_extension("toml.saving");
    std::fs::write(&tmp, text).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))
}

fn env_var_name_ok(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Whether `.env` (or the environment) has a non-empty value for `name`.
pub fn key_is_set(env_path: &Path, name: &str) -> bool {
    if std::env::var(name).is_ok_and(|v| !v.trim().is_empty()) {
        return true;
    }
    let Ok(text) = std::fs::read_to_string(env_path) else {
        return false;
    };
    text.lines().any(|line| {
        line.trim_start()
            .strip_prefix(name)
            .and_then(|rest| rest.trim_start().strip_prefix('='))
            .is_some_and(|v| !v.trim().trim_matches(['"', '\'']).is_empty())
    })
}

/// Put `name=value` in `.env`, replacing an existing line for it. The value is
/// never logged.
pub fn set_key(env_path: &Path, name: &str, value: &str) -> Result<()> {
    if !env_var_name_ok(name) {
        bail!("bad key variable name {name:?}");
    }
    let value = value.trim();
    if value.is_empty() || value.contains(['\n', '\r', ' ', '"', '\'']) {
        bail!("that doesn't look like an API key");
    }
    let text = std::fs::read_to_string(env_path).unwrap_or_default();
    let mut found = false;
    let mut lines: Vec<String> = text
        .lines()
        .map(|line| {
            let is_it = line.trim_start().strip_prefix(name).is_some_and(|rest| rest.trim_start().starts_with('='));
            if is_it && !found {
                found = true;
                format!("{name}={value}")
            } else {
                line.to_string()
            }
        })
        .collect();
    if !found {
        lines.push(format!("{name}={value}"));
    }
    let mut out = lines.join("\n");
    out.push('\n');
    let tmp = env_path.with_extension("env.saving");
    std::fs::write(&tmp, out).context("writing .env")?;
    std::fs::rename(&tmp, env_path).context("replacing .env")
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"# Aadi
[llm]
provider = "groq"

[llm.groq]
model = "openai/gpt-oss-20b"
api_key_env = "GROQ_API_KEY"

[activation]
mode = "push_to_talk"      # how Aadi listens
hotkey = "ctrl+alt+a"

[speech.tts]
voice = "Easton"
speed = 0.0                # -1..1
"#;

    fn settings(dir: &Path) -> Settings {
        let path = dir.join("config.toml");
        std::fs::write(&path, CONFIG).unwrap();
        Settings::load(&path).unwrap()
    }

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("aadi-settings-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_values_with_defaults_for_missing_keys() {
        let dir = tmp("read");
        let v = settings(&dir).values();
        assert_eq!((v.mode.as_str(), v.voice.as_str(), v.model.as_str()), ("push_to_talk", "Easton", "openai/gpt-oss-20b"));
        assert_eq!((v.notch, v.glass.as_str(), v.backend.as_str(), v.speed), (true, "refract", "direct", 0.0));
    }

    #[test]
    fn writes_values_back_keeping_comments_and_other_keys() {
        let dir = tmp("write");
        let mut s = settings(&dir);
        let mut v = s.values();
        v.mode = "wake_word".into();
        v.voice = " Harper ".into();
        v.speed = -0.25;
        v.stt_model = "nemo-parakeet-ctc-0.6b".into();
        v.tts_model = "hf://gradium/phonon-40m-en".into();
        v.glass = "frosted".into();
        v.provider = "anthropic".into();
        v.model = "claude-haiku-5-5".into();
        let changed = s.apply(&v).unwrap();
        assert_eq!(changed, ["listening mode", "STT model", "TTS model", "voice", "model", "notch"]);
        s.save().unwrap();

        let text = std::fs::read_to_string(dir.join("config.toml")).unwrap();
        assert!(text.contains(r#"mode = "wake_word"      # how Aadi listens"#), "{text}");
        assert!(text.contains(r#"voice = "Harper""#) && text.contains("speed = -0.25                # -1..1"), "{text}");
        assert!(text.contains(r#"model = "nemo-parakeet-ctc-0.6b""#) && text.contains(r#"model = "hf://gradium/phonon-40m-en""#), "{text}");
        assert!(text.contains("api_key_env = \"GROQ_API_KEY\""), "other keys stay");
        assert!(text.contains("[llm.anthropic]") && text.contains(r#"model = "claude-haiku-5-5""#), "{text}");
        assert!(text.contains("[ui]") && text.contains(r#"glass = "frosted""#), "{text}");
        let again = Settings::load(&dir.join("config.toml")).unwrap().values();
        assert_eq!((again.mode.as_str(), again.provider.as_str(), again.model.as_str()), ("wake_word", "anthropic", "claude-haiku-5-5"));
    }

    #[test]
    fn rejects_bad_values_without_writing() {
        let dir = tmp("bad");
        let mut s = settings(&dir);
        for bad in [
            Values { mode: "sometimes".into(), ..s.values() },
            Values { speed: 3.0, ..s.values() },
            Values { hotkey: " ".into(), ..s.values() },
            Values { voice: "a\nb".into(), ..s.values() },
        ] {
            assert!(s.apply(&bad).is_err(), "{bad:?}");
        }
        assert_eq!(std::fs::read_to_string(dir.join("config.toml")).unwrap(), CONFIG);
    }

    #[test]
    fn api_key_goes_to_env_replacing_the_old_line() {
        let dir = tmp("env");
        let env = dir.join(".env");
        std::fs::write(&env, "# keys\nGROQ_API_KEY=\nOPENAI_API_KEY=sk-old\n").unwrap();
        assert!(!key_is_set(&env, "GROQ_API_KEY_FOR_TEST_ONLY"));
        set_key(&env, "OPENAI_API_KEY", "sk-new").unwrap();
        set_key(&env, "AADI_TEST_ONLY_KEY", "abc123").unwrap();
        let text = std::fs::read_to_string(&env).unwrap();
        assert_eq!(text, "# keys\nGROQ_API_KEY=\nOPENAI_API_KEY=sk-new\nAADI_TEST_ONLY_KEY=abc123\n");
        assert!(key_is_set(&env, "AADI_TEST_ONLY_KEY"));
        assert!(set_key(&env, "BAD NAME", "x").is_err());
        assert!(set_key(&env, "OPENAI_API_KEY", "two words").is_err());
    }
}
