import contextlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from starlette.testclient import TestClient

import plex_mcp_server as server
from modules import mcp, media, playlist, safety
from modules import server as server_tools

SECRET = "plex-secret-token-value"
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-03-26", "capabilities": {},
    "clientInfo": {"name": "hardening-test", "version": "1"}}}


async def call(name, arguments):
    content, _ = await mcp.call_tool(name, arguments)
    return content[0].text


class SafetyHelperTests(unittest.TestCase):
    def test_env_flag_rejects_ambiguous_values(self):
        for value, expected in (("true", True), ("1", True), ("YES", True), ("false", False), ("", False)):
            with self.subTest(value=value), patch.dict(os.environ, {"FLAG": value}):
                self.assertEqual(safety.env_flag("FLAG"), expected)
        with patch.dict(os.environ, {"FLAG": "enabled"}), self.assertRaises(ValueError):
            safety.env_flag("FLAG")

    def test_redact_and_strip_token(self):
        with patch.dict(os.environ, {"PLEX_TOKEN": SECRET}):
            text = safety.redact(f"500 for url: http://plex/x?a=1&X-Plex-Token=other-users-token {SECRET}")
        self.assertNotIn(SECRET, text)
        self.assertNotIn("other-users-token", text)
        self.assertEqual(safety.strip_token(f"http://plex/thumb/1?X-Plex-Token={SECRET}&w=2"),
                         "http://plex/thumb/1?w=2")

    def test_local_paths_are_disabled_then_confined(self):
        with patch.dict(os.environ, {"MCP_LOCAL_FILES_DIR": ""}), self.assertRaises(ValueError):
            safety.resolve_local_path("poster.png")
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"MCP_LOCAL_FILES_DIR": root}):
            inside = os.path.join(root, "poster.png")
            open(inside, "wb").close()
            self.assertEqual(safety.resolve_local_path("poster.png"), os.path.realpath(inside))
            for escape in ("../outside.png", "/etc/passwd", os.path.join(root, "..", "x")):
                with self.subTest(path=escape), self.assertRaises(ValueError):
                    safety.resolve_local_path(escape, must_exist=False)
        self.assertEqual(safety.safe_filename("../../etc/cron.d/x"), "_.._etc_cron.d_x")

    def test_only_http_urls_are_accepted(self):
        self.assertEqual(safety.check_remote_url("https://example.test/a.png"), "https://example.test/a.png")
        for url in ("file:///etc/passwd", "ftp://example.test/a", "example.test/a.png", ""):
            with self.subTest(url=url), self.assertRaises(ValueError):
                safety.check_remote_url(url)


class ToolHardeningTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_keeps_token_out_of_url_and_errors(self):
        response = MagicMock()
        response.raise_for_status.side_effect = Exception(
            f"500 Server Error for url: http://plex/library/search?X-Plex-Token={SECRET}")
        env = {"PLEX_URL": "http://plex", "PLEX_TOKEN": SECRET}
        with patch.dict(os.environ, env), patch("requests.get", return_value=response) as get:
            text = await call("media_search", {"query": "thor"})
        self.assertNotIn(SECRET, get.call_args.args[0])
        self.assertEqual(get.call_args.kwargs["headers"]["X-Plex-Token"], SECRET)
        self.assertNotIn(SECRET, text)
        self.assertIn(safety.REDACTED, text)

    async def test_artwork_url_has_no_token(self):
        item = SimpleNamespace(title="Thor", thumbUrl=f"http://plex/thumb/1?X-Plex-Token={SECRET}",
                               posters=lambda: [])
        with patch.object(media, "connect_to_plex") as connect:
            connect.return_value.fetchItem.return_value = item
            text = await call("media_get_artwork", {"media_id": 1, "output_format": "url"})
        self.assertEqual(json.loads(text)["poster"]["url"], "http://plex/thumb/1")

    async def test_artwork_cannot_be_written_outside_the_allowed_directory(self):
        item = SimpleNamespace(title="../../evil", thumbUrl="http://plex/thumb/1", posters=lambda: [])
        image = MagicMock(status_code=200, content=b"image")
        with tempfile.TemporaryDirectory() as root, patch.object(media, "connect_to_plex") as connect, \
                patch("requests.get", return_value=image):
            connect.return_value.fetchItem.return_value = item
            arguments = {"media_id": 1, "output_format": "file_path", "output_dir": "/tmp"}
            with patch.dict(os.environ, {"MCP_LOCAL_FILES_DIR": ""}):
                self.assertIn("disabled", await call("media_get_artwork", arguments))
            with patch.dict(os.environ, {"MCP_LOCAL_FILES_DIR": root}):
                self.assertIn("outside", await call("media_get_artwork", arguments))
                saved = json.loads(await call("media_get_artwork", dict(arguments, output_dir=".")))
                self.assertEqual(os.path.dirname(saved["poster"]["path"]), os.path.realpath(root))
                self.assertEqual(os.listdir(root), [os.path.basename(saved["poster"]["path"])])

    async def test_media_delete_is_opt_in(self):
        with patch.dict(os.environ, {"MCP_ALLOW_MEDIA_DELETE": ""}), patch.object(media, "connect_to_plex") as connect:
            self.assertIn("disabled", await call("media_delete", {"media_id": 1}))
            connect.assert_not_called()
        with patch.dict(os.environ, {"MCP_ALLOW_MEDIA_DELETE": "true"}), patch.object(media, "connect_to_plex") as connect:
            connect.return_value.fetchItem.return_value = MagicMock(title="Thor", type="movie", media=[])
            self.assertTrue(json.loads(await call("media_delete", {"media_id": 1}))["deleted"])

    async def test_butler_task_name_cannot_address_other_endpoints(self):
        with patch.object(server_tools, "connect_to_plex") as connect, \
                patch.object(server_tools.requests, "post") as post:
            connect.return_value._baseurl, connect.return_value._token = "http://plex", SECRET
            for name in ("../library/sections/1/emptyTrash", "Backup?x=1", ""):
                self.assertIn("Invalid", await call("server_run_butler_task", {"task_name": name}))
            post.assert_not_called()
            post.return_value = MagicMock(status_code=200, text="")
            await call("server_run_butler_task", {"task_name": "BackupDatabase"})
            self.assertEqual(post.call_args.args[0], "http://plex/butler/BackupDatabase")
            self.assertNotIn("verify", post.call_args.kwargs)

    async def test_playlist_poster_never_fetches_or_reads_for_the_caller(self):
        target = MagicMock(ratingKey="42", title="Mix")
        with patch.object(playlist, "connect_to_plex") as connect, \
                patch.object(playlist, "_playlist_by_id", return_value=target), \
                patch.object(playlist.requests, "get") as get, \
                patch.dict(os.environ, {"MCP_LOCAL_FILES_DIR": ""}):
            await call("playlist_upload_poster", {"playlist_id": 42, "poster_url": "http://10.0.0.1:8080/"})
            get.assert_not_called()
            target.uploadPoster.assert_called_once_with(url="http://10.0.0.1:8080/")
            for arguments in ({"poster_url": "file:///etc/passwd"}, {"poster_filepath": "/etc/passwd"}):
                self.assertIn("error", json.loads(await call(
                    "playlist_upload_poster", dict(arguments, playlist_id=42))))
            self.assertEqual(target.uploadPoster.call_count, 1)
            connect.assert_called()


class NetworkAuthTests(unittest.TestCase):
    def setUp(self):
        config = patch.object(server, "oauth_config", SimpleNamespace(enabled=False, server_url=""))
        config.start()
        self.addCleanup(config.stop)

    def test_static_token_is_required_on_every_endpoint(self):
        headers = {"Accept": "application/json, text/event-stream"}
        with patch.dict(os.environ, {"MCP_AUTH_TOKEN": "a-long-shared-secret"}), \
                TestClient(server.create_streamable_http_app(server.mcp._mcp_server),
                           base_url="http://localhost") as client:
            self.assertEqual(client.post("/mcp", headers=headers, json=INIT).status_code, 401)
            self.assertEqual(client.get("/sse").status_code, 401)
            wrong = dict(headers, Authorization="Bearer a-long-shared-secreT")
            self.assertEqual(client.post("/mcp", headers=wrong, json=INIT).status_code, 401)
            right = dict(headers, Authorization="Bearer a-long-shared-secret")
            self.assertEqual(client.post("/mcp", headers=right, json=INIT).status_code, 200)

    def run_main(self, env, *flags):
        with patch.dict(os.environ, env, clear=True), patch("sys.argv", ["plex-mcp-server", *flags]), \
                patch.object(server, "init_environment", return_value=False), \
                patch.object(server.oauth_config, "reload", create=True), \
                patch.object(server, "create_starlette_app"), \
                patch.object(server, "create_streamable_http_app"), \
                patch.object(server.uvicorn, "run") as run, patch.object(server.mcp, "run"), \
                contextlib.redirect_stderr(io.StringIO()) as stderr:
            try:
                server.main()
            except SystemExit as error:
                return error.code, run, stderr.getvalue()
            return 0, run, stderr.getvalue()

    def test_refuses_to_listen_beyond_loopback_without_authentication(self):
        code, run, message = self.run_main({}, "--host", "0.0.0.0")
        self.assertEqual(code, 2)
        self.assertIn("MCP_AUTH_TOKEN", message)
        run.assert_not_called()
        for env in ({"MCP_AUTH_TOKEN": "a-long-shared-secret"}, {"MCP_ALLOW_UNAUTHENTICATED": "true"}):
            with self.subTest(env=env):
                code, run, _ = self.run_main(env, "--host", "0.0.0.0")
                self.assertEqual(code, 0)
                self.assertEqual(run.call_args.kwargs["host"], "0.0.0.0")
        code, run, _ = self.run_main({})
        self.assertEqual((code, run.call_args.kwargs["host"]), (0, "127.0.0.1"))
        self.assertEqual(self.run_main({}, "--host", "0.0.0.0", "--transport", "stdio")[0], 0)

    def test_mistyped_switches_and_short_tokens_stop_startup(self):
        for env in ({"MCP_OAUTH_ENABLED": "enabled"}, {"MCP_ALLOW_UNAUTHENTICATED": "sure"},
                    {"MCP_AUTH_TOKEN": "short"}):
            with self.subTest(env=env):
                code, run, _ = self.run_main(env)
                self.assertEqual(code, 2)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
