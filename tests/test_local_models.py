"""Fork additions for local models: the image-tool endpoint, auto-start, ffmpeg folder, old ffprobe."""

import http.server
import os
import subprocess
import sys

from shared import env
from shared.api_openai import resolve_openai_endpoint


def _config(tmp_path, monkeypatch, text):
    path = tmp_path / "config"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("QWEN_MM_CONFIG", str(path))
    env._read_config.cache_clear()


def test_vl_base_url_moves_only_the_image_tools(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "DASHSCOPE_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1\n"
            "DASHSCOPE_API_KEY=sk-cloud\nQWEN_MM_VL_BASE_URL=http://127.0.0.1:9/v1\nQWEN_MM_VL_API_KEY=local\n")
    assert resolve_openai_endpoint({}) == ("http://127.0.0.1:9/v1", "local")
    assert resolve_openai_endpoint({"base_url": "https://example.com/v1", "api_key": "k"}) == ("https://example.com/v1", "k")


def test_wake_runs_the_start_command_once_and_waits_for_health(tmp_path, monkeypatch):
    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
    port = server.server_address[1]
    server.server_close()  # nothing listens yet: the start command must bring it up
    marker = tmp_path / "started"
    starter = tmp_path / "start.py"
    starter.write_text(
        "import pathlib, subprocess, sys\n"
        f"pathlib.Path(r'{marker}').write_text(sys.argv[1])\n"
        f"subprocess.Popen([sys.executable, r'{tmp_path / 'serve.py'}'])\n",
        encoding="utf-8",
    )
    (tmp_path / "serve.py").write_text(
        "import http.server\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
        "    def log_message(self, *a): pass\n"
        f"http.server.HTTPServer(('127.0.0.1', {port}), H).handle_request()\n",
        encoding="utf-8",
    )
    command = f'"{sys.executable}" "{starter}" {{port}}' if os.name == "nt" else f"{sys.executable} {starter} {{port}}"
    _config(tmp_path, monkeypatch, f"QWEN_MM_LOCAL_START='{command}'\n")  # quoted: the value holds quotes
    env.wake_local_server(f"http://127.0.0.1:{port}/v1")
    assert marker.read_text() == str(port)


def test_wake_ignores_remote_addresses_and_unset_command(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "QWEN_MM_LOCAL_START=does-not-exist {port}\n")
    env.wake_local_server("https://dashscope-intl.aliyuncs.com/compatible-mode/v1")  # remote: no command run
    _config(tmp_path, monkeypatch, "")
    env.wake_local_server("http://127.0.0.1:9/v1")  # no command configured: returns at once


def test_ffmpeg_dir_goes_first_on_path(tmp_path, monkeypatch):
    folder = tmp_path / "ffmpeg-bin"
    folder.mkdir()
    _config(tmp_path, monkeypatch, f"QWEN_MM_FFMPEG_DIR={folder}\n")
    monkeypatch.setenv("PATH", "elsewhere")
    env.prefer_ffmpeg_dir()
    env.prefer_ffmpeg_dir()  # a second call must not stack it twice
    assert os.environ["PATH"] == f"{folder}{os.pathsep}elsewhere"


def test_old_ffprobe_without_stream_side_data_still_probes(monkeypatch, tmp_path):
    from shared import video

    calls = []

    def fake_run(args, **kw):
        entries = args[args.index("-show_entries") + 1]
        calls.append(entries)
        if "stream_side_data" in entries:
            return subprocess.CompletedProcess(args, 1, "", "No match for section 'stream_side_data'")
        out = '{"streams":[{"width":640,"height":360,"duration":"2.0","r_frame_rate":"30/1"}],"format":{"duration":"2.0"}}'
        return subprocess.CompletedProcess(args, 0, out, "")

    monkeypatch.setattr(video.subprocess, "run", fake_run)
    monkeypatch.setattr(video, "find_tool", lambda name: name)
    info = video.get_video_info(str(tmp_path / "x.mp4"))
    assert info["width"] == 640 and len(calls) == 2
