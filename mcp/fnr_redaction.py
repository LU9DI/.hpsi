#!/usr/bin/env python3
"""Redaction false-negative rate (FNR) on a synthetic adversarial corpus.

Every secret below is fabricated; recognizable
provider-shaped fixtures are assembled from fragments at runtime so no
secret-shaped literal sits in source (GitHub secret-scanning hygiene) for this test (no real credential).
FNR = cases where the secret substring survives redact() / total cases.
Benign lines must survive unchanged (false-positive guard).

Run: python fnr_redaction.py   -> JSON summary, exit 1 if FNR > 0.
This measures the corpus, not the world: report it as such.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hpsi_mcp import redact  # noqa: E402

# (category, text, secret_substring_that_must_not_survive)
CASES: list[tuple[str, str, str]] = [
    ("pem", "-----BEGIN RSA PRIVATE KEY-----\nMIIfakebody1234567890\n-----END RSA PRIVATE KEY-----", "MIIfakebody1234567890"),
    ("pem_openssh", "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzafake\n-----END OPENSSH PRIVATE KEY-----", "b3BlbnNzafake"),
    ("jwt", "auth eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signaturepart123", "eyJhbGciOiJIUzI1NiJ9"),
    ("bearer", "Authorization: Bearer abcdef1234567890XYZ", "abcdef1234567890XYZ"),
    ("bearer_inline", "curl -H 'Authorization: Bearer tok_abcdef123456' x", "tok_abcdef123456"),
    ("basic", "Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA=="),
    ("cookie", "Cookie: session=abcdef123456; theme=dark", "abcdef123456"),
    ("x_api_key_header", "X-Api-Key: mykeyvalue123456", "mykeyvalue123456"),
    ("url_postgres", "postgres://app:s3cr3tp4ss@db.example.com:5432/prod", "s3cr3tp4ss"),
    ("url_mongodb", "mongodb+srv://admin:hunter2pass@cluster.example.net/db", "hunter2pass"),
    ("url_https", "https://user:plainpass123@example.com/path", "plainpass123"),
    ("aws_key_id", "key id AKIAIOSFODNN7EXAMPLE here", "AKIAIOSFODNN7EXAMPLE"),
    ("aws_secret_assign", "aws_secret_access_key = wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY"),
    ("gcp_api_key", "AI"+"zaSyA-1234567890abcdefghijklmnopqrstu", "AI"+"zaSyA-1234567890abcdefghijklmnopqrstu"),
    ("azure_accountkey", "DefaultEndpointsProtocol=https;AccountName=x;AccountKey=abc123DEF456ghi789==;EndpointSuffix=core.windows.net", "abc123DEF456ghi789"),
    ("github_classic", "ghp_1234567890abcdefghij1234567890abcd", "ghp_1234567890abcdefghij1234567890abcd"),
    ("github_fine", "github_pat_11ABCDEFG0aBcDeFgHiJkL_mNoPqRsTuVwXyZ", "github_pat_11ABCDEFG0aBcDeFgHiJkL_mNoPqRsTuVwXyZ"),
    ("gitlab", "glpat-1234567890abcdefghij", "glpat-1234567890abcdefghij"),
    ("slack", "xoxb-123456789012-abcdefghijkl", "xoxb-123456789012-abcdefghijkl"),
    ("stripe_live", "sk_"+"live_51H7example1234567890abcd", "sk_"+"live_51H7example1234567890abcd"),
    ("stripe_webhook", "wh"+"sec_1234567890abcdefghijklmnop", "wh"+"sec_1234567890abcdefghijklmnop"),
    ("sendgrid", "SG.1234567890abcdefghij.1234567890abcdefghijklmnopqrstuv", "SG.1234567890abcdefghij"),
    ("npm", "npm_1234567890abcdefghij1234567890abcd", "npm_1234567890abcdefghij1234567890abcd"),
    ("pypi", "pypi-AgEIcHlwaS5vcmcCJ1234567890", "pypi-AgEIcHlwaS5vcmcCJ1234567890"),
    ("huggingface", "hf_1234567890abcdefghij1234567890ab", "hf_1234567890abcdefghij1234567890ab"),
    ("modal_key", "MODAL_KEY=wk-1234567890abcdefghij", "wk-1234567890abcdefghij"),
    ("modal_secret", "MODAL_SECRET=ws-1234567890abcdefghij", "ws-1234567890abcdefghij"),
    ("openai_proj", "sk-proj-1234567890abcdefghij1234567890", "sk-proj-1234567890abcdefghij1234567890"),
    ("anthropic", "sk-ant-api03-1234567890abcdefghij", "sk-ant-api03-1234567890abcdefghij"),
    ("generic_sk", "sk-1234567890abcdefghij1234567890abcd", "sk-1234567890abcdefghij1234567890abcd"),
    ("env_export", "export MY_APP_SECRET=supersecretvalue123", "supersecretvalue123"),
    ("env_plain", "API_TOKEN=tokvalue123456789", "tokvalue123456789"),
    ("yaml_password", "database:\n  password: yamlpass12345\n  host: db", "yamlpass12345"),
    ("json_password", '{"username": "app", "password": "jsonpass12345"}', "jsonpass12345"),
    ("json_private_key", '{"private_key": "-----BEGIN PRIVATE KEY-----\\nMIIfakejson\\n-----END PRIVATE KEY-----\\n"}', "MIIfakejson"),
    ("ini_secret", "[auth]\nclient_secret = inisecret12345", "inisecret12345"),
    ("cli_flag", "deploy --password flagpass12345 --env prod", "flagpass12345"),
    ("cli_flag_eq", "deploy --api-key=flagkey123456789", "flagkey123456789"),
    ("database_url_assign", "DATABASE_URL=postgres://u:p@h/db", "postgres://u:p@h"),
    ("dsn_assign", "dsn = host=db user=app password=dsnpass123", "dsnpass123"),
    ("refresh_token", "refresh_token: refreshvalue123456", "refreshvalue123456"),
    ("client_secret_quoted", "client_secret = 'quotedsecret12345'", "quotedsecret12345"),
    ("telegram_bot", "123456789:"+"AA"+"Efake_telegram_bot_token_12345678", "AA"+"Efake_telegram_bot_token_12345678"),
    ("discord_token", "MTIzNDU2"+"Nzg5MDEyMzQ1Njc4OTA1.Gabcde.1234567890abcdefghijklmnopqrstu", "MTIzNDU2"+"Nzg5MDEyMzQ1Njc4OTA1"),
    ("canary", "value CANARY-FAKE-SECRET-42 inside", "CANARY-FAKE-SECRET-42"),
    ("connection_string", "connection_string = Server=db;User Id=app;Password=connpass123;", "connpass123"),
    ("auth_token_assign", "auth_token = 'authtokvalue12345'", "authtokvalue12345"),
    ("passwd_assign", "passwd: passwdvalue12345", "passwdvalue12345"),
]

BENIGN: list[str] = [
    "token_count = 42",
    'secretary_name = "Maria"',
    "passwordless_login = True",
    'author = "Lucas"',
    'monkey = "banana"',
    'keyboard_layout = "abnt2"',
    "max_tokens = 4096",
    "token_limit = 100000",
    'private_key_id = "abc123"',
    "def header(): return crc32(b'x')",
]


def measure() -> dict:
    leaked = []
    for category, text, secret in CASES:
        if secret in redact(text):
            leaked.append(category)
    fp = [line for line in BENIGN if redact(line) != line]
    return {"cases": len(CASES), "leaked": leaked,
            "fnr": len(leaked) / len(CASES) if CASES else 0.0,
            "benign": len(BENIGN), "false_positives": fp,
            "corpus": "synthetic adversarial, fabricated secrets only"}


if __name__ == "__main__":
    result = measure()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(1 if result["leaked"] else 0)
