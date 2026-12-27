from live_transcript.redact import is_excluded, redact_text

# Fake values shaped like real secrets. None of them is a live credential.
FAKE_CF_TOKEN = "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3zA5bC7d"  # 40 chars, mixed case + digits
FAKE_ANTHROPIC = "sk-ant-api03-" + "x1Y2z3" * 8
FAKE_GITHUB = "ghp_" + "A1b2C3d4E5" * 4
FAKE_AWS = "AKIA" + "ABCDEFGHIJ234567"
FAKE_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"


def test_known_token_shapes_are_redacted():
    for secret in (FAKE_CF_TOKEN, FAKE_ANTHROPIC, FAKE_GITHUB, FAKE_AWS, FAKE_JWT):
        text, count = redact_text(f"before {secret} after")
        assert secret not in text, secret
        assert "[REDACTED]" in text
        assert count >= 1
        assert text.startswith("before ") and text.endswith(" after")


def test_assignment_keeps_name_hides_value():
    text, count = redact_text("ANTHROPIC_API_KEY=hunter2value\npassword: correct-horse")
    assert "hunter2value" not in text
    assert "correct-horse" not in text
    assert "ANTHROPIC_API_KEY=" in text
    assert "password:" in text
    assert count == 2


def test_bearer_header_is_redacted():
    text, _ = redact_text("Authorization: Bearer abc.def.ghi-123")
    assert "abc.def.ghi-123" not in text


def test_private_key_block_is_redacted():
    block = "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAAB3NzaC1yc2EAAAADAQABAAABAQ\n-----END OPENSSH PRIVATE KEY-----"
    text, count = redact_text(f"key:\n{block}\nend")
    assert "AAAAB3NzaC1yc2E" not in text
    assert count >= 1


def test_ordinary_ids_and_hebrew_survive():
    account_id = "cc59132f4b2e04d1c80187c74a5beffc"  # 32 lowercase hex, an id, not a secret
    sha = "5ae1346b0c9d8e7f6a5b4c3d2e1f0a9b8c7d6e5f"  # 40 lowercase hex git sha
    hebrew = "הלקוח שאל על חוק ה-WAF בדומיין example.com"
    original = f"{account_id} {sha} {hebrew} uuid 966c5839-9307-48d8-9c21-2fa15eae56d8"
    text, count = redact_text(original)
    assert text == original
    assert count == 0


def test_exclusion_by_process_and_title():
    rules = {"processes": ["Bitwarden.exe", "KeePassXC.exe"], "title_contains": [".dev.vars", "API Tokens"]}
    assert is_excluded("bitwarden.exe", "Vault", rules)
    assert is_excluded("code.exe", ".dev.vars - personal-agent - VS Code", rules)
    assert is_excluded("chrome.exe", "api tokens | Cloudflare", rules)
    assert not is_excluded("chrome.exe", "Security Events | Cloudflare", rules)
