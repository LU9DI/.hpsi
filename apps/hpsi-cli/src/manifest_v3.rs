//! `hpsi manifest-verify`: verification of an architecture manifest version 3.
//!
//! The version 1/2 CLI is untouched: v3 is a separate dialect with its own exit
//! codes (contract §11), where 2 means "not verifiable" and is therefore distinct
//! from 1, "verified and refused". Mixing the two into one subcommand would have
//! made `inspect` change behaviour for v2 documents, which §13.3 forbids.

use hpsi_ops::manifest_v3::{Source, verify};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: hpsi manifest-verify <document.json> --source <weights.safetensors> [--config <config.json>]";

pub fn command(args: &[String]) -> ExitCode {
    match run(args) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("hpsi: {message}");
            ExitCode::from(2)
        }
    }
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    let mut document: Option<PathBuf> = None;
    let mut source: Option<PathBuf> = None;
    let mut config: Option<PathBuf> = None;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--source" => {
                index += 1;
                source = Some(PathBuf::from(
                    args.get(index).ok_or_else(|| USAGE.to_owned())?,
                ));
            }
            "--config" => {
                index += 1;
                config = Some(PathBuf::from(
                    args.get(index).ok_or_else(|| USAGE.to_owned())?,
                ));
            }
            "--help" | "-h" => return Err(USAGE.to_owned()),
            flag if flag.starts_with("--") => {
                return Err(format!("unknown flag `{flag}`\n{USAGE}"));
            }
            value => {
                if document.is_some() {
                    return Err(format!("unexpected argument `{value}`\n{USAGE}"));
                }
                document = Some(PathBuf::from(value));
            }
        }
        index += 1;
    }
    let document = document.ok_or_else(|| USAGE.to_owned())?;
    let source = source.ok_or_else(|| format!("--source is required\n{USAGE}"))?;

    // The document limit is enforced while reading, before any decoding (§8).
    // An oversized document still produces the schema line and exit 2 rather
    // than an error message with no report.
    let limit = hpsi_ops::manifest_v3::MAX_DOCUMENT_BYTES;
    let bytes = match hpsi_ops::manifest_v3::read_bounded(&document, limit) {
        Ok(bytes) => bytes,
        Err(message) if message.contains("exceeds") => {
            let size = std::fs::metadata(&document)
                .map(|metadata| metadata.len() as usize)
                .unwrap_or(limit + 1);
            let report = hpsi_ops::manifest_v3::oversized_report(size);
            for line in report.render() {
                println!("{line}");
            }
            return Ok(ExitCode::from(report.exit_code()));
        }
        Err(message) => return Err(message),
    };
    let config_bytes = match config.as_deref() {
        Some(path) => Some(hpsi_ops::manifest_v3::read_bounded(path, 1024 * 1024)?),
        None => None,
    };
    let source = Source::open(&source)?;
    let report = verify(&bytes, &source, config_bytes.as_deref());
    for line in report.render() {
        println!("{line}");
    }
    Ok(ExitCode::from(report.exit_code()))
}
