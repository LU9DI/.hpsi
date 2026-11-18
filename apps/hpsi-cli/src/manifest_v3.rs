//! `hpsi manifest-verify`: verification of an architecture manifest version 3.
//!
//! The version 1/2 CLI is untouched: v3 is a separate dialect with its own exit
//! codes (contract §11), where 2 means "not verifiable" and is therefore distinct
//! from 1, "verified and refused". Mixing the two into one subcommand would have
//! made `inspect` change behaviour for v2 documents, which §13.3 forbids.
//!
//! Two sources are accepted (P0-4Q §13): `--source` verifies a Safetensors file,
//! which is the historical mode, and `--container` verifies an HPSI v0.1 artifact
//! and adds the `binding` plane, the `--binding` mode and the two aggregate lines
//! of §9.4. Exactly one of the two is required, and `--binding` is an error of use
//! with `--source`: a Safetensors file has no declaration to demand, and accepting
//! the flag in silence would suggest it did something.

use hpsi_ops::manifest_v3::{BindingMode, ContainerSource, Source, verify, verify_container};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: hpsi manifest-verify <document.json> (--source <weights.safetensors> | --container <model.hpsi>) [--config <config.json>] [--binding optional|required]";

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
    let mut container: Option<PathBuf> = None;
    let mut config: Option<PathBuf> = None;
    let mut binding: Option<BindingMode> = None;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--source" => {
                index += 1;
                source = Some(PathBuf::from(
                    args.get(index).ok_or_else(|| USAGE.to_owned())?,
                ));
            }
            "--container" => {
                index += 1;
                container = Some(PathBuf::from(
                    args.get(index).ok_or_else(|| USAGE.to_owned())?,
                ));
            }
            "--config" => {
                index += 1;
                config = Some(PathBuf::from(
                    args.get(index).ok_or_else(|| USAGE.to_owned())?,
                ));
            }
            "--binding" => {
                index += 1;
                let token = args.get(index).ok_or_else(|| USAGE.to_owned())?;
                binding = Some(BindingMode::parse(token).ok_or_else(|| {
                    format!("--binding takes `optional` or `required`, not `{token}`\n{USAGE}")
                })?);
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

    // §13: `--source` and `--container` are mutually exclusive and exactly one is
    // required. Neither, or both, is an error of use with no report at all.
    match (&source, &container) {
        (Some(_), Some(_)) => {
            return Err(format!(
                "--source and --container are mutually exclusive\n{USAGE}"
            ));
        }
        (None, None) => {
            return Err(format!(
                "one of --source or --container is required\n{USAGE}"
            ));
        }
        _ => {}
    }
    // §13: `--binding` only exists with `--container`. A Safetensors source has no
    // declaration, so accepting the flag there would be a lie about what ran.
    if binding.is_some() && container.is_none() {
        return Err(format!("--binding requires --container\n{USAGE}"));
    }
    let mode = binding.unwrap_or(BindingMode::Optional);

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
    let report = match (source, container) {
        (Some(path), None) => {
            let source = Source::open(&path)?;
            verify(&bytes, &source, config_bytes.as_deref())
        }
        (None, Some(path)) => {
            let container = ContainerSource::open(&path)?;
            verify_container(&bytes, &container, config_bytes.as_deref(), mode)
        }
        _ => unreachable!("mode was resolved above"),
    };
    for line in report.render() {
        println!("{line}");
    }
    Ok(ExitCode::from(report.exit_code()))
}
