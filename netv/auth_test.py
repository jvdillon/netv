"""Tests for auth.py."""

from __future__ import annotations

from pathlib import Path

import hashlib
import hmac
import json
import re
import time

from starlette.requests import Request

import pytest

from netv import auth, cache, testing


class TestPasswordHashing:
    def test_hash_password_creates_salt(self):
        hashed = auth._hash_password("mypassword")
        # Each hash records its cost, so a stronger default can replace it later.
        scheme, rounds, salt, key = hashed.split("$")
        assert (scheme, rounds) == ("pbkdf2_sha256", "600000")
        assert len(salt) == 32  # 16 bytes hex.
        assert len(key) == 64  # 32 bytes hex.
        cheap = auth._hash_password("mypassword", salt, rounds=1000)
        assert cheap.split("$")[:3] == ["pbkdf2_sha256", "1000", salt]
        assert auth._verify_hashed_password("mypassword", cheap)
        assert not auth._verify_hashed_password("other", cheap)

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "nodelimiter",
            "pbkdf2_sha256$x$salt$00",
            "md5$1000$salt$00",
            "a$b$c",
            "s$1$a$b$c",
            "aa:bb:cc",
            "AA:BB",
        ],
    )
    def test_unknown_hash_formats_never_verify(self, bad: str):
        assert not auth._verify_hashed_password("pw", bad)

    def test_an_unknown_name_never_verifies(self):
        # Even before any account exists.
        assert not auth.verify_password("nobody", "pw")
        auth.create_user("alice", "pw")
        assert not auth.verify_password("nobody", "pw")

    def test_a_password_from_before_costs_were_recorded_used_100000_rounds(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # The real KDF, which tests otherwise swap for a one-round one: the old cost
        # is part of the old format.
        monkeypatch.setattr(auth, "hashlib", hashlib)
        salt = "a" * 32
        key = hashlib.pbkdf2_hmac("sha256", b"pw", salt.encode(), 100_000).hex()
        assert auth._verify_hashed_password("pw", f"{salt}:{key}")
        assert not auth._verify_hashed_password("px", f"{salt}:{key}")

    def test_a_password_from_before_costs_were_recorded_upgrades_at_sign_in(self):
        # As 0.6 stored it: salt and key, at 100,000 rounds.
        salt = "a" * 32
        # Through auth's own KDF, which tests swap for a one-round one.
        key = auth.hashlib.pbkdf2_hmac("sha256", b"pw", salt.encode(), 100_000).hex()
        auth.create_user("alice", "other")
        settings = json.loads(cache.SERVER_SETTINGS_FILE.read_text())
        settings["users"]["alice"]["password"] = f"{salt}:{key}"
        cache.SERVER_SETTINGS_FILE.write_text(json.dumps(settings))
        assert not auth.verify_password("alice", "wrong")
        assert (
            json.loads(cache.SERVER_SETTINGS_FILE.read_text())["users"]["alice"]["password"]
            == f"{salt}:{key}"
        )
        assert auth.verify_password("alice", "pw")
        stored = json.loads(cache.SERVER_SETTINGS_FILE.read_text())["users"]["alice"]["password"]
        assert stored.startswith("pbkdf2_sha256$600000$")
        assert auth.verify_password("alice", "pw")
        # A current hash is left alone.
        assert (
            json.loads(cache.SERVER_SETTINGS_FILE.read_text())["users"]["alice"]["password"]
            == stored
        )

    def test_hash_password_with_salt_deterministic(self):
        salt = "a" * 32
        h1 = auth._hash_password("test", salt)
        h2 = auth._hash_password("test", salt)
        assert h1 == h2

    def test_verify_hashed_password_correct(self):
        hashed = auth._hash_password("secret")
        assert auth._verify_hashed_password("secret", hashed)

    def test_verify_hashed_password_wrong(self):
        hashed = auth._hash_password("secret")
        assert not auth._verify_hashed_password("wrong", hashed)


class TestUserManagement:
    def test_is_setup_required_no_users(self):
        assert auth.is_setup_required()

    def test_create_user_and_verify(self):
        auth.create_user("admin", "password123")
        assert not auth.is_setup_required()
        assert auth.verify_password("admin", "password123")
        assert not auth.verify_password("admin", "wrongpass")
        assert not auth.verify_password("nobody", "password123")

    def test_second_user_not_admin_and_usernames(self):
        auth.create_user("alice", "pw")
        auth.create_user("bob", "pw")
        assert auth.get_all_usernames() == ["alice", "bob"]
        assert auth.is_admin("alice")
        assert not auth.is_admin("bob")
        assert not auth.is_admin("nobody")
        assert (cache.USERS_DIR / "bob").is_dir()

    def test_invalid_stored_hash_rejected(self):
        assert not auth._verify_hashed_password("pw", "nocolon")


class TestDeleteUser:
    def test_no_settings_file(self):
        assert not auth.delete_user("alice")

    def test_unknown_user(self):
        auth.create_user("alice", "pw")
        assert not auth.delete_user("bob")

    def test_the_last_admin_cannot_be_deleted_while_others_remain(self):
        auth.create_user("alice", "pw")
        auth.create_user("kid", "pw")
        auth.set_lan_only("kid", lan_only=True)
        # Promoting whoever is left could hand a LAN-only account the keys.
        with pytest.raises(auth.LastAdminError):
            auth.delete_user("alice")
        assert auth.get_all_usernames() == ["alice", "kid"]
        assert not auth.is_admin("kid")

    def test_delete_scrubs_sources(self):
        auth.create_user("alice", "pw")
        auth.create_user("bob", "pw", admin=True)
        auth.create_user("carol", "pw")
        f = cache.SERVER_SETTINGS_FILE
        settings = json.loads(f.read_text())
        settings["sources"] = [
            {"name": "a", "users": ["alice", "bob"]},
            {"name": "b", "users": ["bob"]},
            {"name": "c"},
            {"name": "d", "users": "alice"},
            "not-a-source",
        ]
        f.write_text(json.dumps(settings))
        assert auth.delete_user("alice")
        assert auth.get_all_usernames() == ["bob", "carol"]
        assert auth.is_admin("bob")
        assert not auth.is_admin("carol")
        sources = json.loads(f.read_text())["sources"]
        assert sources[0]["users"] == ["bob"]
        assert sources[1]["users"] == ["bob"]
        assert "users" not in sources[2]
        assert sources[3]["users"] == "alice"

    def test_delete_ignores_malformed_sources(self):
        auth.create_user("alice", "pw")
        auth.create_user("bob", "pw", admin=True)
        f = cache.SERVER_SETTINGS_FILE
        settings = json.loads(f.read_text())
        settings["sources"] = {"alice": True}
        f.write_text(json.dumps(settings))
        assert auth.delete_user("alice")
        assert json.loads(f.read_text())["sources"] == {"alice": True}

    def test_delete_last_user(self):
        auth.create_user("alice", "pw")
        assert auth.delete_user("alice")
        assert auth.is_setup_required()


class TestChangePassword:
    def test_no_settings_file(self):
        assert not auth.change_password("alice", "new")

    def test_unknown_user(self):
        auth.create_user("alice", "pw")
        assert not auth.change_password("bob", "new")

    def test_changes_password(self):
        auth.create_user("alice", "pw")
        assert auth.change_password("alice", "new")
        assert auth.verify_password("alice", "new")
        assert not auth.verify_password("alice", "pw")

    def test_current_password_must_match(self):
        auth.create_user("alice", "pw")
        assert not auth.change_password("alice", "new", current_password="wrong")
        # Still "pw": the rejected change wrote nothing.
        assert auth.change_password("alice", "new", current_password="pw")


class TestSetAdmin:
    def test_no_settings_file(self):
        assert not auth.set_admin("alice", True)

    def test_unknown_user(self):
        auth.create_user("alice", "pw")
        assert not auth.set_admin("bob", True)

    def test_grant_and_revoke(self):
        auth.create_user("alice", "pw")
        auth.create_user("bob", "pw")
        assert auth.set_admin("bob", True)
        assert auth.is_admin("bob")
        assert auth.set_admin("alice", False)
        assert not auth.is_admin("alice")

    def test_the_last_admin_cannot_be_revoked(self):
        auth.create_user("alice", "pw")
        auth.create_user("bob", "pw")
        with pytest.raises(auth.LastAdminError):
            auth.set_admin("alice", False)
        assert auth.is_admin("alice")
        assert not auth.is_admin("bob")


class TestUserLimits:
    def test_defaults(self):
        auth.create_user("alice", "pw")
        assert auth.get_user_limits("alice") == {
            "max_streams_per_source": {},
            "unavailable_groups": [],
        }
        assert auth.get_user_limits("nobody") == {
            "max_streams_per_source": {},
            "unavailable_groups": [],
        }

    def test_no_settings_file(self):
        assert not auth.set_user_limits("alice", {"s": 1})

    def test_unknown_user(self):
        auth.create_user("alice", "pw")
        assert not auth.set_user_limits("bob", {"s": 1})

    def test_set_and_preserve(self):
        auth.create_user("alice", "pw")
        assert auth.set_user_limits("alice", {"s": 2}, ["Adult"])
        assert auth.set_user_limits("alice")
        assert auth.get_user_limits("alice") == {
            "max_streams_per_source": {"s": 2},
            "unavailable_groups": ["Adult"],
        }
        assert auth.set_user_limits("alice", unavailable_groups=[])
        assert auth.get_users_with_admin() == [
            {
                "username": "alice",
                "admin": True,
                "max_streams_per_source": {"s": 2},
                "unavailable_groups": [],
                "lan_only": False,
            },
        ]


class TestTokens:
    def test_create_and_verify_token(self):
        token = auth.create_token({"sub": "admin"})
        result = auth.verify_token(token)
        assert result is not None
        assert result["sub"] == "admin"
        assert "exp" in result

    def test_token_without_subject_rejected(self):
        settings_file = auth._get_settings_file()
        auth._get_secret_key()
        data = b'{"exp":4102444800}'
        secret = json.loads(settings_file.read_text())["secret_key"]
        sig = hmac.new(secret.encode(), data, hashlib.sha256).hexdigest()
        assert auth.verify_token(f"{data.hex()}.{sig}") is None

    def test_token_format(self):
        token = auth.create_token({"sub": "tester"})
        assert "." in token
        _, sig = token.split(".")
        assert len(sig) == 64  # sha256 hex.

    def test_invalid_token_rejected(self):
        assert auth.verify_token("invalid") is None
        assert auth.verify_token("abc.def") is None
        assert auth.verify_token("") is None

    def test_tampered_token_rejected(self):
        token = auth.create_token({"sub": "admin"})
        # Tamper with signature.
        data, _ = token.split(".")
        tampered = f"{data}.{'0' * 64}"
        assert auth.verify_token(tampered) is None

    def test_expired_token_rejected(self):
        # Create token with expired time.
        token = auth.create_token({"sub": "admin"}, expiry_seconds=-1)
        assert auth.verify_token(token) is None

    @pytest.mark.parametrize("bad", ["00." + "é" * 64, "zz." + "0" * 64, "." + "0" * 64])
    def test_malformed_token_rejected_not_raised(self, bad: str):
        assert auth.verify_token(bad) is None

    def test_sessions_end_with_the_password_or_the_account(self):
        auth.create_user("alice", "pw")
        session = auth.create_token({"sub": "alice"})
        claims = auth.session_user(session, "8.8.8.8")
        assert claims is not None and claims["sub"] == "alice"
        # A new password signs every earlier session out, a stolen one included.
        assert auth.change_password("alice", "new")
        assert auth.session_user(session, "8.8.8.8") is None
        fresh = auth.create_token({"sub": "alice"})
        assert auth.session_user(fresh, "8.8.8.8") is not None
        # Nor does a deleted account's session work, even once its name is reused.
        auth.create_user("bob", "pw", admin=True)
        assert auth.delete_user("alice")
        assert auth.session_user(fresh, "8.8.8.8") is None
        auth.create_user("alice", "new")
        assert auth.session_user(fresh, "8.8.8.8") is None
        # A LAN-only account's session works only at home.
        auth.set_lan_only("alice", lan_only=True)
        home = auth.create_token({"sub": "alice"})
        assert auth.session_user(home, "192.168.1.5") is not None
        assert auth.session_user(home, "8.8.8.8") is None
        assert auth.session_user("garbage", "192.168.1.5") is None
        # A token signed for a name before its account existed marks no password.
        early = auth.create_token({"sub": "carol"})
        auth.create_user("carol", "pw")
        assert auth.session_user(early, "8.8.8.8") is None


class TestUrlSignatures:
    def test_logo_url_signature_verifies_only_its_url(self):
        sig = auth.logo_url_signature("http://x/a.png")
        assert auth.verify_logo_url_signature("http://x/a.png", sig)
        assert not auth.verify_logo_url_signature("http://x/b.png", sig)

    @pytest.mark.parametrize("bad", ["", "0" * 63, "A" * 64, "é" * 64])
    def test_logo_url_signature_rejects_malformed(self, bad: str):
        assert not auth.verify_logo_url_signature("http://x/a.png", bad)

    def test_stream_refs_hide_their_url_and_name_their_user(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        auth.create_user("ann", "pw")
        url = "http://provider/live/someone/s3cret/1.m3u8"
        ref = auth.stream_ref("ann", url, source_id="")
        # A browser holds only the ref: no provider, account, or password in it.
        assert not {"provider", "someone", "s3cret", "http"} & set(re.split(r"[^a-z0-9]", ref))
        assert "s3cret" not in ref
        assert auth.stream_ref_target(ref) == ("ann", url, False, "")
        # Whether the stream is on the home network rides along, for its relay; so does
        # the source that listed it, which a client cannot claim.
        home = auth.stream_ref("ann", url, source_id="s1", lan=True)
        assert auth.stream_ref_target(home) == ("ann", url, True, "s1")
        # One issuer makes many refs, reading the account once.
        issue = auth.stream_ref_issuer("ann", lan=False)
        assert auth.stream_ref_target(issue(url, "s1")) == ("ann", url, False, "s1")
        # Forged, mangled, or another server's refs name nothing.
        for bad in (
            "",
            "x",
            ref[:-2],
            ref + "x",
            "é" * 40,
            ref.replace(ref[10], "A" if ref[10] != "A" else "B", 1),
        ):
            assert auth.stream_ref_target(bad) is None, bad
        # A ref lasts as long as a session.
        now = time.time()
        monkeypatch.setattr(time, "time", lambda: now + 86_400 * 7 - 60)
        assert auth.stream_ref_target(ref) == ("ann", url, False, "")
        monkeypatch.setattr(time, "time", lambda: now + 86_400 * 7 + 60)
        assert auth.stream_ref_target(ref) is None

    def test_stream_refs_end_with_the_password_or_the_account(self):
        auth.create_user("ann", "pw")
        auth.create_user("bob", "pw", admin=True)
        url = "http://provider/1.ts"
        ref = auth.stream_ref("ann", url, source_id="")
        # A shared link stops when its owner changes the password, like a session.
        assert auth.change_password("ann", "new")
        assert auth.stream_ref_target(ref) is None
        ref = auth.stream_ref("ann", url, source_id="")
        # Nor does a deleted account's link come back when its name is reused.
        assert auth.delete_user("ann")
        assert auth.stream_ref_target(ref) is None
        auth.create_user("ann", "new")
        assert auth.stream_ref_target(ref) is None
        # A ref for no account names nothing.
        assert auth.stream_ref_target(auth.stream_ref("ghost", url, source_id="")) is None
        # Nor does one in an earlier release's shape, left open in a page.
        for shape in (
            b'["bob","http://provider/1.ts"]',
            b'["bob","http://provider/1.ts","",false]',
        ):
            assert auth.stream_ref_target(auth._stream_cipher().encrypt(shape).decode()) is None


class TestSecretKey:
    def test_get_secret_key_generates_and_persists(self):
        key1 = auth._get_secret_key()
        assert len(key1) == 64  # 32 bytes hex.

        # Should return same key.
        key2 = auth._get_secret_key()
        assert key1 == key2

        # Should be persisted (uses _get_settings_file which returns legacy if server doesn't exist)
        settings_file = auth._get_settings_file()
        settings = json.loads(settings_file.read_text())
        assert settings["secret_key"] == key1

    def test_get_secret_key_reads_settings_once(self):
        key = auth._get_secret_key()
        auth._get_settings_file().write_text("{}")
        assert auth._get_secret_key() == key


def test_a_lan_only_user_is_allowed_only_from_private_addresses():
    # Before any account exists there is no one to limit.
    assert not auth._get_settings_file().exists()
    assert not auth.set_lan_only("kid", lan_only=True)
    auth.create_user("admin", "pw")
    auth.create_user("kid", "pw")
    # Anyone not marked LAN-only is allowed from anywhere.
    assert auth.allowed_from("kid", "8.8.8.8")
    assert auth.set_lan_only("kid", lan_only=True)
    assert not auth.set_lan_only("ghost", lan_only=True)
    for home in (
        "192.168.1.5",
        "10.0.0.2",
        "172.16.4.4",
        "127.0.0.1",
        "::1",
        "fd00::7",
        "fe80::1",
        "169.254.3.3",
        "::ffff:192.168.1.9",
    ):
        assert auth.allowed_from("kid", home), home
    # CGNAT (100.64/10) is a carrier's network, not the home's; Teredo (2001::/32)
    # and 6to4 (2002::/16) tunnels and benchmark nets (198.18/15) are routed from
    # anywhere, though Python calls them private.
    for away in (
        "8.8.8.8",
        "2001:4860::8888",
        "100.64.0.1",
        "::ffff:8.8.8.8",
        "2001::1",
        "2002:808:808::1",
        "198.18.0.1",
        "testclient",
        "",
    ):
        assert not auth.allowed_from("kid", away), away
        assert not auth.is_home_address(away), away
    assert auth.is_home_address("192.168.1.5") and auth.is_home_address("::ffff:10.0.0.1")
    assert auth.allowed_from("admin", "8.8.8.8")
    # An account that no longer exists is allowed nowhere.
    assert not auth.allowed_from("ghost", "192.168.1.5")
    # An admin may name the home network exactly, so a proxy on this host (whose
    # every request arrives from 127.0.0.1) is not home.
    assert auth.set_home_networks(["192.168.1.0/24", "fd00::/8"])
    assert auth.home_networks() == ["192.168.1.0/24", "fd00::/8"]
    assert auth.allowed_from("kid", "192.168.1.5") and auth.allowed_from("kid", "fd00::7")
    for away in ("127.0.0.1", "10.0.0.2", "192.168.2.1", "::ffff:127.0.0.1"):
        assert not auth.allowed_from("kid", away), away
    assert not auth.set_home_networks(["192.168.1.0/24", "not a network"])
    assert auth.home_networks() == ["192.168.1.0/24", "fd00::/8"]
    # None named: the private, loopback, link-local, and unique-local ranges.
    assert auth.set_home_networks([])
    assert auth.allowed_from("kid", "127.0.0.1") and auth.allowed_from("kid", "10.0.0.2")
    assert [u["lan_only"] for u in auth.get_users_with_admin()] == [False, True]
    assert auth.set_lan_only("kid", lan_only=False)
    assert auth.allowed_from("kid", "8.8.8.8")


def test_auth_keeps_its_records_where_cache_keeps_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(cache, "SERVER_SETTINGS_FILE", tmp_path / "moved.json")
    auth.create_user("alice", "pw")
    assert "alice" in json.loads((tmp_path / "moved.json").read_text())["users"]
    assert (cache.USERS_DIR / "alice").is_dir()


def test_a_sign_in_that_upgrades_a_hash_keeps_writes_made_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
):
    auth.create_user("alice", "pw")
    settings = json.loads(cache.SERVER_SETTINGS_FILE.read_text())
    settings["users"]["alice"]["password"] = auth._hash_password("pw", "a" * 32, rounds=1)
    cache.SERVER_SETTINGS_FILE.write_text(json.dumps(settings))
    hash_password = auth._hash_password

    def slow_hash(password: str, salt: str | None = None, *, rounds: int = 600_000) -> str:
        # The admin saves a setting while the sign-in hashes the password anew.
        if salt is None:
            saved = cache.load_server_settings()
            saved["transcode_mode"] = "always"
            cache.save_server_settings(saved)
        return hash_password(password, salt, rounds=rounds)

    monkeypatch.setattr(auth, "_hash_password", slow_hash)
    assert auth.verify_password("alice", "pw")
    assert cache.load_server_settings()["transcode_mode"] == "always"
    stored = json.loads(cache.SERVER_SETTINGS_FILE.read_text())["users"]["alice"]["password"]
    assert stored.startswith("pbkdf2_sha256$600000$")


def test_a_sign_in_never_upgrades_over_a_password_changed_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
):
    auth.create_user("alice", "pw")
    settings = json.loads(cache.SERVER_SETTINGS_FILE.read_text())
    settings["users"]["alice"]["password"] = auth._hash_password("pw", "a" * 32, rounds=1)
    cache.SERVER_SETTINGS_FILE.write_text(json.dumps(settings))
    hash_password = auth._hash_password

    def racing_hash(password: str, salt: str | None = None, *, rounds: int = 600_000) -> str:
        if salt is None and password == "pw":
            monkeypatch.setattr(auth, "_hash_password", hash_password)
            assert auth.change_password("alice", "new")
        return hash_password(password, salt, rounds=rounds)

    monkeypatch.setattr(auth, "_hash_password", racing_hash)
    assert auth.verify_password("alice", "pw")
    assert auth.verify_password("alice", "new")
    assert not auth.verify_password("alice", "pw")


def test_restrictions_block_live_channels_alike_everywhere():
    auth.create_user("admin", "pw")
    auth.create_user("kid", "pw")
    cache.save_server_settings(
        {
            **cache.load_server_settings(),
            "sources": [
                {"id": "mine", "name": "M", "type": "m3u", "url": "http://m"},
                {"id": "theirs", "name": "T", "type": "m3u", "url": "http://t", "users": []},
            ],
        },
    )
    assert auth.set_user_limits("kid", unavailable_groups=["cat:7"])
    kid = auth.unavailable_groups("kid")
    # A source not assigned to the user is blocked whole; an admin is assigned every one.
    assert kid == {"cat:7", "source:theirs", "movies:theirs", "series:theirs"}
    assert auth.unavailable_groups("admin") == set()
    assert auth.live_allowed("mine", ["1"], kid)
    assert auth.live_allowed("mine", [], kid)
    assert not auth.live_allowed("mine", ["1", "7"], kid)
    assert not auth.live_allowed("theirs", [], kid)


def test_user_writes_keep_unrelated_settings():
    settings_file = auth._get_settings_file()
    settings_file.write_text(json.dumps({"transcode_mode": "always", "future": {"x": [1]}}))
    auth.create_user("alice", "pw")
    auth.set_user_limits("alice", {"s": 1})
    auth._get_secret_key()
    saved = json.loads(settings_file.read_text())
    assert saved["transcode_mode"] == "always"
    assert saved["future"] == {"x": [1]}
    assert saved["users"]["alice"]["max_streams_per_source"] == {"s": 1}


def test_user_writes_keep_unknown_record_keys():
    auth.create_user("alice", "pw")
    auth.create_user("bob", "pw")
    auth.set_user_limits("alice", {"s": 1})
    settings_file = auth._get_settings_file()
    settings = json.loads(settings_file.read_text())
    settings["users"]["alice"]["theme"] = "dark"
    settings["users"]["alice"]["max_streams_per_source"] = {"s": 1}
    settings_file.write_text(json.dumps(settings))
    auth.change_password("alice", "new")
    auth.set_admin("bob", True)
    auth.delete_user("bob")
    alice = json.loads(settings_file.read_text())["users"]["alice"]
    assert alice["theme"] == "dark"
    assert alice["max_streams_per_source"] == {"s": 1}
    assert auth.verify_password("alice", "new")
    assert list(json.loads(settings_file.read_text())["users"]) == ["alice"]


def test_login_guard_limits_an_address_until_it_signs_in(monkeypatch: pytest.MonkeyPatch):
    testing.install_clock(monkeypatch, testing.FakeClock(now=1000.0), auth)
    guard = auth.LoginGuard(max_client_failures=2)
    for _ in range(2):
        assert not guard.blocked("192.168.1.2", "u")
        guard.record("192.168.1.2", "u", valid=False)
    assert guard.blocked("192.168.1.2", "u")
    assert not guard.blocked("192.168.1.3", "u")
    # A sign-in clears its address's typos.
    guard.record("192.168.1.2", "u", valid=True)
    assert not guard.blocked("192.168.1.2", "u")


def test_login_guard_limits_an_account_guessed_from_away(monkeypatch: pytest.MonkeyPatch):
    testing.install_clock(monkeypatch, testing.FakeClock(now=1000.0), auth)
    guard = auth.LoginGuard(max_account_failures=2)
    # Guesses from many addresses add up against the account they target.
    for address in ("1.1.1.1", "2.2.2.2"):
        guard.record(address, "u", valid=False)
    assert guard.blocked("3.3.3.3", "u")
    # No one locks everyone out: other accounts, and this one at home, sign in.
    assert not guard.blocked("3.3.3.3", "v")
    assert not guard.blocked("192.168.1.5", "u")
    # Nor do failures at home count against an account.
    for _ in range(3):
        guard.record("192.168.1.6", "v", valid=False)
    assert not guard.blocked("5.5.5.5", "v")


def test_login_guard_forgets_failures_outside_its_window(monkeypatch: pytest.MonkeyPatch):
    clock = testing.FakeClock(now=1000.0)
    testing.install_clock(monkeypatch, clock, auth)
    guard = auth.LoginGuard(window_sec=300, max_client_failures=1, max_account_failures=1)
    guard.record("1.1.1.1", "u", valid=False)
    clock.now += 299
    assert guard.blocked("1.1.1.1", "u")
    clock.now += 1
    assert not guard.blocked("1.1.1.1", "u")
    assert (guard._clients, guard._accounts) == ({}, {})


def test_login_guard_keeps_failures_for_at_most_max_keys(monkeypatch: pytest.MonkeyPatch):
    clock = testing.FakeClock(now=1000.0)
    testing.install_clock(monkeypatch, clock, auth)
    guard = auth.LoginGuard(max_keys=1)
    for address in ("1.1.1.1", "2.2.2.2", "2.2.2.2"):
        guard.record(address, "u", valid=False)
        clock.now += 1
    # The stalest address goes; the account's count goes on.
    assert guard._clients == {"2.2.2.2": [1001.0, 1002.0]}
    assert guard._accounts == {"u": [1000.0, 1001.0, 1002.0]}


@pytest.mark.parametrize(("client", "address"), [(None, ""), (("8.8.8.8", 1), "8.8.8.8")])
def test_client_address_is_empty_without_a_client(
    client: tuple[str, int] | None,
    address: str,
):
    assert auth.client_address(Request({"type": "http", "client": client})) == address


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
