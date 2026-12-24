"""The downloader, against a stand-in for the network: nothing here opens a connection."""

import email.message
import http.client
import io
import ssl
import urllib.error
import urllib.request
import urllib.response

import pytest

from california_housing_regression import data
from california_housing_regression import download as download_module
from california_housing_regression.data import load_california_housing, sha256_of
from california_housing_regression.download import ARCHIVE_URL, DownloadError, download
from helpers import FIXTURE_ARCHIVE, FIXTURE_DIR

URL = "https://example.invalid/files/cal_housing"
FIXTURE_BYTES = (FIXTURE_DIR / FIXTURE_ARCHIVE.name).read_bytes()


class Body(io.BytesIO):
    """A response that delivers its bytes and ends."""

    status = 200


class FakeServer:
    """Serves the fixture archive, or other bytes, and records what was asked for."""

    def __init__(self, body=FIXTURE_BYTES, failure=None):
        self.body = body
        self.failure = failure
        self.requests = []

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.requests.append((url, timeout))
        if self.failure is not None:
            raise self.failure
        return Body(self.body)


@pytest.fixture(autouse=True)
def _no_pause(monkeypatch):
    monkeypatch.setattr(download_module, "PAUSE_SECONDS", 0)


def names(directory):
    return sorted(path.name for path in directory.iterdir())


def test_download_fetches_the_archive_and_it_loads(tmp_path):
    server = FakeServer()
    messages = []
    target = tmp_path / "cache"
    path = download(target, URL, FIXTURE_ARCHIVE, opener=server, log=messages.append)

    assert path == target / "cal_housing.tgz"
    assert names(target) == ["cal_housing.tgz"]
    assert sha256_of(path) == FIXTURE_ARCHIVE.sha256
    assert server.requests == [(URL, download_module.TIMEOUT_SECONDS)]
    assert messages == [
        f"  cal_housing.tgz: downloading {FIXTURE_ARCHIVE.size:,} bytes",
        "  cal_housing.tgz: checksum ok",
    ]
    assert len(load_california_housing(target, archive=FIXTURE_ARCHIVE).X_train) == 32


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
        body = FIXTURE_BYTES
        asked = request.get_header("Range")
        start = int(asked.removeprefix("bytes=").removesuffix("-")) if asked else 0
        self.starts.append(start)
        begin = start if self.ranges else 0
        response = BrokenBody(body[begin : begin + self.step])
        response.status = 206 if asked and self.ranges else 200
        self.step += self.grow
        return response


def test_download_continues_where_the_connection_broke(tmp_path):
    server = UnsteadyServer(step=400)
    messages = []
    path = download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=messages.append)
    assert sha256_of(path) == FIXTURE_ARCHIVE.sha256
    assert server.starts == list(range(0, FIXTURE_ARCHIVE.size, 400))
    assert any("interrupted at 400 bytes" in message for message in messages)


def test_download_starts_again_when_the_server_cannot_resume(tmp_path):
    server = UnsteadyServer(step=900, ranges=False, grow=900)
    path = download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=lambda _: None)
    assert sha256_of(path) == FIXTURE_ARCHIVE.sha256
    assert server.starts[:2] == [0, 900]


def test_download_gives_up_when_nothing_new_arrives(tmp_path):
    server = UnsteadyServer(step=0)
    with pytest.raises(DownloadError, match=r"could not fetch .*timed out"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=lambda _: None)
    assert len(server.starts) == download_module.MAX_FAILURES
    assert names(tmp_path) == []


def test_download_does_not_repeat_a_request_that_the_server_refused(tmp_path):
    refusal = urllib.error.HTTPError(URL, 404, "Not Found", None, None)
    server = FakeServer(failure=refusal)
    with pytest.raises(DownloadError, match="404"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=lambda _: None)
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "failure",
    [
        ssl.SSLEOFError("EOF occurred in violation of protocol"),
        OSError("network is unreachable"),
        urllib.error.HTTPError(URL, 503, "Service Unavailable", None, None),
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

    download(tmp_path, URL, FIXTURE_ARCHIVE, opener=opener, log=lambda _: None)
    assert len(attempts) == 3


def test_download_stops_when_the_disk_is_full(tmp_path, monkeypatch):
    class FullDisk(io.BytesIO):
        def write(self, data):
            raise OSError("No space left on device")

    monkeypatch.setattr(download_module, "open", lambda *_: FullDisk(), raising=False)
    server = FakeServer()
    with pytest.raises(DownloadError, match=r"could not write .*No space left"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=lambda _: None)
    assert len(server.requests) == 1


def test_download_reports_progress_on_large_files(tmp_path, monkeypatch):
    monkeypatch.setattr(download_module, "PROGRESS_FROM_BYTES", 100)
    monkeypatch.setattr(download_module, "CHUNK_BYTES", 100)
    messages = []
    download(tmp_path, URL, FIXTURE_ARCHIVE, opener=FakeServer(), log=messages.append)
    percent = [int(m.split()[0]) for m in messages if m.endswith("percent")]
    assert percent == sorted(set(percent))
    assert percent[-1] == 100


def test_download_leaves_a_present_archive_alone(tmp_path):
    download(tmp_path, URL, FIXTURE_ARCHIVE, opener=FakeServer(), log=lambda _: None)
    server = FakeServer()
    messages = []
    download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=messages.append)
    assert server.requests == []
    assert messages == ["  cal_housing.tgz: already present, checksum ok"]


def test_download_discards_a_file_with_the_wrong_checksum(tmp_path):
    server = FakeServer(body=bytes(FIXTURE_ARCHIVE.size))
    with pytest.raises(DownloadError, match=r"has SHA-256 .* the file was not kept"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=lambda _: None)
    assert names(tmp_path) == []


def test_download_stops_when_more_bytes_arrive_than_expected(tmp_path):
    server = FakeServer(body=bytes(200_000))
    with pytest.raises(DownloadError, match="sent more than the expected"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=lambda _: None)
    assert names(tmp_path) == []


def test_download_rejects_a_short_file(tmp_path):
    server = FakeServer(body=b"short")
    with pytest.raises(DownloadError, match="sent 5 bytes, expected"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=lambda _: None)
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
    with pytest.raises(DownloadError, match=r"could not fetch https://example.invalid/files/"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=lambda _: None)
    assert names(tmp_path) == []


def test_download_refuses_to_replace_an_unexpected_file(tmp_path):
    path = tmp_path / "cal_housing.tgz"
    path.write_bytes(b"something the user put here")
    server = FakeServer()
    with pytest.raises(DownloadError, match="exists but is not the expected file"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, opener=server, log=lambda _: None)
    assert path.read_bytes() == b"something the user put here"
    assert server.requests == []


@pytest.mark.parametrize("url", ["http://example.invalid/a.tgz", "file:///tmp/a.tgz", "a.tgz"])
def test_download_accepts_https_only(tmp_path, url):
    with pytest.raises(DownloadError, match="must start with https://"):
        download(tmp_path / "cache", url, FIXTURE_ARCHIVE, opener=FakeServer())
    assert not (tmp_path / "cache").exists()


def test_download_defaults_to_the_real_record_and_open_https(tmp_path, monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(data, "ARCHIVE", FIXTURE_ARCHIVE)
    monkeypatch.setattr(download_module, "open_https", server)
    download(tmp_path, log=lambda _: None)
    assert server.requests[0][0] == ARCHIVE_URL
    assert names(tmp_path) == ["cal_housing.tgz"]


class RedirectingSite(urllib.request.HTTPSHandler):
    """Answers every https request with a redirect to ``target``."""

    target = ""

    def https_open(self, request):
        headers = email.message.Message()
        headers["Location"] = self.target
        answer = urllib.response.addinfourl(io.BytesIO(b""), headers, request.full_url, 302)
        answer.msg = "Found"
        return answer


@pytest.mark.parametrize("target", ["http://example.invalid/a.tgz", "ftp://example.invalid/a.tgz"])
def test_a_redirect_to_another_scheme_is_refused(tmp_path, monkeypatch, target):
    monkeypatch.undo()  # the real opener is needed, and it meets only the site above
    monkeypatch.setattr(RedirectingSite, "target", target)
    build = urllib.request.build_opener
    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *handlers: build(*handlers, RedirectingSite)
    )
    with pytest.raises(DownloadError, match="which is not https; stopped"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, log=lambda _: None)
    assert names(tmp_path) == []


def test_a_redirect_to_another_https_address_is_followed():
    request = urllib.request.Request(URL)
    other = "https://storage.invalid/a.tgz"
    followed = download_module._HttpsRedirects().redirect_request(
        request, io.BytesIO(), 302, "Found", {}, other
    )
    assert followed.full_url == other


def test_the_default_address_is_https():
    assert ARCHIVE_URL.startswith("https://")


def test_main_downloads_and_reports_success(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "ARCHIVE", FIXTURE_ARCHIVE)
    monkeypatch.setattr(download_module, "open_https", FakeServer())
    assert download_module.main(["--data-dir", str(tmp_path / "cache")]) == 0
    output = capsys.readouterr().out
    assert f"California housing into {tmp_path / 'cache'}" in output
    assert "the archive is present and checked" in output
    assert names(tmp_path / "cache") == ["cal_housing.tgz"]


def test_main_passes_the_address_through(tmp_path, monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(data, "ARCHIVE", FIXTURE_ARCHIVE)
    monkeypatch.setattr(download_module, "open_https", server)
    assert download_module.main(["--data-dir", str(tmp_path), "--url", URL]) == 0
    assert server.requests[0][0] == URL


def test_main_reports_a_failure_on_stderr_with_status_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "ARCHIVE", FIXTURE_ARCHIVE)
    monkeypatch.setattr(
        download_module, "open_https", FakeServer(failure=TimeoutError("timed out"))
    )
    assert download_module.main(["--data-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: could not fetch https://")
    assert "the archive is present and checked" not in captured.out


def test_main_rejects_an_address_that_is_not_https(tmp_path, capsys):
    assert download_module.main(["--data-dir", str(tmp_path), "--url", "http://x.invalid/a"]) == 1
    assert "must start with https://" in capsys.readouterr().err


def test_the_real_network_is_closed_in_tests(tmp_path):
    with pytest.raises(AssertionError, match="tried to open a network connection"):
        download(tmp_path, URL, FIXTURE_ARCHIVE, log=lambda _: None)
    assert names(tmp_path) == []
