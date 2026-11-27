import os
import stat

from transcribe_mcp.config import connector_url, load_settings


def test_secret_generated_and_persisted(tmp_path):
    env = {"DATA_DIR": str(tmp_path)}
    a = load_settings(env)
    b = load_settings(env)
    assert a.connector_secret == b.connector_secret
    assert len(a.connector_secret) >= 40
    assert all(c.isalnum() or c in "-_" for c in a.connector_secret)
    mode = stat.S_IMODE(os.stat(tmp_path / "secret").st_mode)
    assert mode == 0o600


def test_secret_env_overrides(tmp_path):
    s = load_settings({"DATA_DIR": str(tmp_path), "CONNECTOR_SECRET": "abc123"})
    assert s.connector_secret == "abc123"


def test_connector_url(tmp_path):
    s = load_settings({"DATA_DIR": str(tmp_path), "CONNECTOR_SECRET": "xyz",
                       "PUBLIC_BASE_URL": "https://example.ts.net/"})
    assert connector_url(s) == "https://example.ts.net/xyz/mcp"


def test_defaults(tmp_path):
    s = load_settings({"DATA_DIR": str(tmp_path)})
    assert s.public_base_url == "https://soybean-wsl.taila3fd19.ts.net"
    assert s.port == 8765
    assert s.part_chars == 25000
    assert s.upload_token_ttl_s == 7200
    assert s.max_upload_bytes == 2 * 1024**3
    assert s.retention_days == 30
    assert s.long_poll_s == 100.0
    assert s.language == "en"


def test_host_defaults_to_all_interfaces_and_can_be_local(tmp_path):
    assert load_settings({"DATA_DIR": str(tmp_path)}).host == "0.0.0.0"
    assert load_settings({"DATA_DIR": str(tmp_path), "HOST": "127.0.0.1"}).host == "127.0.0.1"
