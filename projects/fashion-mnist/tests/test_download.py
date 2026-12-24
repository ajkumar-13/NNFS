"""The downloader, against a stand-in for the network: nothing here opens a connection."""

import email.message
import http.client
import io
import ssl
import urllib.error
import urllib.request
import urllib.response

import pytest

from fashion_mnist import data
from fashion_mnist import download as download_module
from fashion_mnist.data import load_fashion_mnist, sha256_of
from fashion_mnist.download import MIRROR, DownloadError, download
from helpers import FIXTURE_DIR, FIXTURE_FILES

BASE = "https://example.invalid/fashion-mnist/"


class Body(io.BytesIO):
    """A response that delivers its bytes and ends."""

    status = 200


class FakeServer:
    """Serves the fixture files by URL and records what was asked for."""

    def __init__(self, overrides=None, failure=None):
        self.overrides = overrides or {}
        self.failure = failure
        self.requests = []

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.requests.append((url, timeout))
        if self.failure is not None:
            raise self.failure
        name = url.rsplit("/", 1)[1]
        body = self.overrides.get(name, (FIXTURE_DIR / name).read_bytes())
        return Body(body)


@pytest.fixture(autouse=True)
def _no_pause(monkeypatch):
    monkeypatch.setattr(download_module, "PAUSE_SECONDS", 0)


def names(directory):
    return sorted(path.name for path in directory.iterdir())


def test_download_fetches_all_four_files_and_they_load(tmp_path):
    server = FakeServer()
    messages = []
    target = tmp_path / "cache"
    paths = download(target, BASE, FIXTURE_FILES, opener=server, log=messages.append)

    assert [path.name for path in paths] == [spec.name for spec in FIXTURE_FILES.values()]
    assert names(target) == sorted(spec.name for spec in FIXTURE_FILES.values())
    for spec in FIXTURE_FILES.values():
        assert sha256_of(target / spec.name) == spec.sha256
    assert [url for url, _ in server.requests] == [
        BASE + spec.name for spec in FIXTURE_FILES.values()
    ]
    assert all(timeout == download_module.TIMEOUT_SECONDS for _, timeout in server.requests)
    assert sum("checksum ok" in message for message in messages) == 4
    assert len(load_fashion_mnist(target, FIXTURE_FILES)[0]) == 12


class BrokenBody(Body):
    """A response that delivers its bytes and then fails as a dead connection does."""

    def read(self, size=-1):
        chunk = super().read(size)
        if not chunk:
            raise TimeoutError("The read operation timed out")
        return chunk


class UnsteadyServer:
    """Sends ``step`` bytes for each request and breaks off; ``ranges`` says if it can resume."""

    def __init__(self, step, ranges=True, grow=0):
        self.step, self.ranges, self.grow = step, ranges, grow
        self.starts = []

    def __call__(self, request, timeout=None):
        body = (FIXTURE_DIR / request.full_url.rsplit("/", 1)[1]).read_bytes()
        asked = request.get_header("Range")
        start = int(asked.removeprefix("bytes=").removesuffix("-")) if asked else 0
        self.starts.append(start)
        begin = start if self.ranges else 0
        response = BrokenBody(body[begin : begin + self.step])
        response.status = 206 if asked and self.ranges else 200
        self.step += self.grow
        return response


def only(key):
    return {key: FIXTURE_FILES[key]}


def test_download_continues_where_the_connection_broke(tmp_path):
    server = UnsteadyServer(step=400)
    messages = []
    (path,) = download(tmp_path, BASE, only("train_images"), opener=server, log=messages.append)
    assert sha256_of(path) == FIXTURE_FILES["train_images"].sha256
    assert server.starts == list(range(0, FIXTURE_FILES["train_images"].size, 400))
    assert any("interrupted at 400 bytes" in message for message in messages)


def test_download_starts_again_when_the_server_cannot_resume(tmp_path):
    server = UnsteadyServer(step=900, ranges=False, grow=900)
    (path,) = download(tmp_path, BASE, only("train_images"), opener=server, log=lambda _: None)
    assert sha256_of(path) == FIXTURE_FILES["train_images"].sha256
    assert server.starts[:2] == [0, 900]


def test_download_gives_up_when_nothing_new_arrives(tmp_path):
    server = UnsteadyServer(step=0)
    with pytest.raises(DownloadError, match=r"could not fetch .*timed out"):
        download(tmp_path, BASE, only("train_images"), opener=server, log=lambda _: None)
    assert len(server.starts) == download_module.MAX_FAILURES
    assert names(tmp_path) == []


def test_download_does_not_repeat_a_request_that_the_server_refused(tmp_path):
    refusal = urllib.error.HTTPError(BASE, 404, "Not Found", None, None)
    server = FakeServer(failure=refusal)
    with pytest.raises(DownloadError, match="404"):
        download(tmp_path, BASE, FIXTURE_FILES, opener=server, log=lambda _: None)
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "failure",
    [
        ssl.SSLEOFError("EOF occurred in violation of protocol"),
        OSError("network is unreachable"),
        urllib.error.HTTPError(BASE, 503, "Service Unavailable", None, None),
    ],
)
def test_download_tries_again_after_a_passing_failure(tmp_path, failure):
    server = FakeServer()
    attempts = []

    def opener(request, timeout=None):
        attempts.append(request)
        if len(attempts) < 3:
            raise failure
        return server(request, timeout)

    download(tmp_path, BASE, only("train_images"), opener=opener, log=lambda _: None)
    assert len(attempts) == 3


def test_download_stops_when_the_disk_is_full(tmp_path, monkeypatch):
    class FullDisk(io.BytesIO):
        def write(self, data):
            raise OSError("No space left on device")

    monkeypatch.setattr(download_module, "open", lambda *_: FullDisk(), raising=False)
    server = FakeServer()
    with pytest.raises(DownloadError, match=r"could not write .*No space left"):
        download(tmp_path, BASE, only("train_images"), opener=server, log=lambda _: None)
    assert len(server.requests) == 1


def test_download_reports_progress_on_large_files(tmp_path, monkeypatch):
    monkeypatch.setattr(download_module, "PROGRESS_FROM_BYTES", 100)
    monkeypatch.setattr(download_module, "CHUNK_BYTES", 100)
    messages = []
    download(tmp_path, BASE, only("train_images"), opener=FakeServer(), log=messages.append)
    percent = [int(m.split()[0]) for m in messages if m.endswith("percent")]
    assert percent == sorted(set(percent))
    assert percent[-1] == 100


def test_download_leaves_present_files_alone(tmp_path):
    download(tmp_path, BASE, FIXTURE_FILES, opener=FakeServer(), log=lambda _: None)
    server = FakeServer()
    messages = []
    download(tmp_path, BASE, FIXTURE_FILES, opener=server, log=messages.append)
    assert server.requests == []
    assert all("already present, checksum ok" in message for message in messages)


def test_download_adds_the_missing_slash_to_the_base_url(tmp_path):
    server = FakeServer()
    download(tmp_path, BASE.rstrip("/"), FIXTURE_FILES, opener=server, log=lambda _: None)
    assert server.requests[0][0] == BASE + "train-images-idx3-ubyte.gz"


def test_download_discards_a_file_with_the_wrong_checksum(tmp_path):
    name = "train-labels-idx1-ubyte.gz"
    tampered = bytes(FIXTURE_FILES["train_labels"].size)
    server = FakeServer(overrides={name: tampered})
    with pytest.raises(DownloadError, match=r"has SHA-256 .* the file was not kept"):
        download(tmp_path, BASE, FIXTURE_FILES, opener=server, log=lambda _: None)
    assert names(tmp_path) == ["train-images-idx3-ubyte.gz"]


def test_download_stops_when_more_bytes_arrive_than_expected(tmp_path):
    name = "train-images-idx3-ubyte.gz"
    server = FakeServer(overrides={name: bytes(200_000)})
    with pytest.raises(DownloadError, match="sent more than the expected 1,316 bytes"):
        download(tmp_path, BASE, FIXTURE_FILES, opener=server, log=lambda _: None)
    assert names(tmp_path) == []


def test_download_rejects_a_short_file(tmp_path):
    name = "train-images-idx3-ubyte.gz"
    server = FakeServer(overrides={name: b"short"})
    with pytest.raises(DownloadError, match="sent 5 bytes, expected 1,316"):
        download(tmp_path, BASE, FIXTURE_FILES, opener=server, log=lambda _: None)
    assert names(tmp_path) == []


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("no route to host"),
        TimeoutError("timed out"),
        ConnectionResetError("reset by peer"),
        http.client.IncompleteRead(b"partial"),
    ],
)
def test_download_reports_a_network_failure(tmp_path, failure):
    server = FakeServer(failure=failure)
    with pytest.raises(
        DownloadError, match=r"could not fetch https://example.invalid/fashion-mnist/"
    ):
        download(tmp_path, BASE, FIXTURE_FILES, opener=server, log=lambda _: None)
    assert names(tmp_path) == []


def test_download_refuses_to_replace_an_unexpected_file(tmp_path):
    path = tmp_path / "train-images-idx3-ubyte.gz"
    path.write_bytes(b"something the user put here")
    server = FakeServer()
    with pytest.raises(DownloadError, match="exists but is not the expected file"):
        download(tmp_path, BASE, FIXTURE_FILES, opener=server, log=lambda _: None)
    assert path.read_bytes() == b"something the user put here"
    assert server.requests == []


@pytest.mark.parametrize(
    "url", ["http://example.invalid/fashion-mnist/", "file:///tmp/mnist/", "mnist/"]
)
def test_download_accepts_https_only(tmp_path, url):
    with pytest.raises(DownloadError, match="must start with https://"):
        download(tmp_path / "cache", url, FIXTURE_FILES, opener=FakeServer())
    assert not (tmp_path / "cache").exists()


def test_download_defaults_to_the_real_file_list_and_opener(tmp_path, monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(data, "FASHION_MNIST_FILES", dict(FIXTURE_FILES))
    monkeypatch.setattr(download_module, "open_https", server)
    download(tmp_path, log=lambda _: None)
    assert server.requests[0][0] == MIRROR + "train-images-idx3-ubyte.gz"
    assert len(names(tmp_path)) == 4


class Redirecting(urllib.request.HTTPSHandler):
    """Answers every https request with a redirect to ``target``, and ``target`` with a file."""

    target = ""

    def https_open(self, request):
        headers = email.message.Message()
        if request.full_url == self.target:
            response = urllib.response.addinfourl(io.BytesIO(b"file"), headers, self.target, 200)
            response.msg = "OK"
            return response
        headers["Location"] = self.target
        response = urllib.response.addinfourl(io.BytesIO(), headers, request.full_url, 302)
        response.msg = "Found"
        return response


@pytest.fixture
def redirect_to(monkeypatch):
    real = urllib.request.build_opener

    def build(target):
        handler = type("To", (Redirecting,), {"target": target})
        monkeypatch.setattr(urllib.request, "build_opener", lambda *rest: real(handler, *rest))

    return build


@pytest.mark.parametrize("target", ["http://example.invalid/x", "ftp://example.invalid/x"])
def test_a_redirect_away_from_https_is_refused(tmp_path, redirect_to, target):
    redirect_to(target)
    with pytest.raises(DownloadError, match=f"redirects to {target}, which is not https"):
        download(tmp_path, BASE, FIXTURE_FILES, log=lambda _: None)
    assert names(tmp_path) == []


def test_a_redirect_to_another_https_address_is_followed(redirect_to):
    redirect_to("https://elsewhere.invalid/x")
    response = download_module.open_https(urllib.request.Request(BASE), timeout=5)
    assert response.read() == b"file"


def test_the_mirror_is_https():
    assert MIRROR.startswith("https://")
    assert MIRROR.endswith("/")


def test_main_downloads_and_reports_success(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "FASHION_MNIST_FILES", dict(FIXTURE_FILES))
    monkeypatch.setattr(download_module, "open_https", FakeServer())
    assert download_module.main(["--data-dir", str(tmp_path / "cache")]) == 0
    output = capsys.readouterr().out
    assert "all four files present and checked" in output
    assert len(names(tmp_path / "cache")) == 4


def test_main_reports_a_failure_on_stderr_with_status_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "FASHION_MNIST_FILES", dict(FIXTURE_FILES))
    monkeypatch.setattr(
        download_module, "open_https", FakeServer(failure=urllib.error.URLError("offline"))
    )
    assert download_module.main(["--data-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "error: could not fetch" in captured.err
    assert "all four files" not in captured.out


def test_main_rejects_a_base_url_that_is_not_https(tmp_path, capsys):
    status = download_module.main(
        ["--data-dir", str(tmp_path), "--base-url", "http://example.invalid/"]
    )
    assert status == 1
    assert "must start with https://" in capsys.readouterr().err
