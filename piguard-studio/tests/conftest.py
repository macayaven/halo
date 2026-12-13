"""Shared fixtures for Studio's browser regressions."""

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest


@pytest.fixture(scope="module")
def studio_sandbox_image(request):
    use_image = getattr(request, "param", None)
    if use_image is False:
        return None
    image = os.environ.get("PIGUARD_SANDBOX_IMAGE")
    if use_image and not image:
        pytest.skip("Set PIGUARD_SANDBOX_IMAGE to an approved local Python image ID")
    return image


@pytest.fixture(scope="module")
def studio_kit():
    return None


@pytest.fixture(scope="module")
def studio_url(tmp_path_factory: pytest.TempPathFactory, studio_sandbox_image, studio_kit):
    state_dir = tmp_path_factory.mktemp("workbench-browser")
    db_path = state_dir / "verifier.sqlite"
    server_socket = socket.socket()
    server_socket.bind(("127.0.0.1", 0))
    server_socket.listen()
    port = server_socket.getsockname()[1]
    command = """
import socket
import sys
from pathlib import Path

import uvicorn
import verifier_engine

verifier_engine._DEFAULT_DB_PATH = Path(sys.argv[1])
from app import app

server_socket = socket.socket(fileno=int(sys.argv[2]))
uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[server_socket])
"""
    fd = server_socket.fileno()
    process = subprocess.Popen(
        [sys.executable, "-c", command, str(db_path), str(fd)],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **{key: os.environ[key] for key in ("PATH", "HOME", "SYSTEMROOT") if key in os.environ},
            **({"PIGUARD_SANDBOX_IMAGE": studio_sandbox_image} if studio_sandbox_image else {}),
            **({"PIGUARD_KIT": studio_kit} if studio_kit else {}),
            "PIGUARD_VISITOR_DB_PATH": str(state_dir / "owners.sqlite"),
        },
        pass_fds=(fd,),
    )
    server_socket.close()
    url = f"http://127.0.0.1:{port}"

    try:
        for _ in range(100):
            if process.poll() is not None:
                pytest.fail("Loopback Studio server exited during startup")
            try:
                with urlopen(f"{url}/api/health", timeout=0.1) as response:
                    assert response.status == 200
                break
            except (TimeoutError, URLError):
                time.sleep(0.05)
        else:
            pytest.fail("Loopback Studio server did not start")
        yield url
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture
def page():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as driver:
        chromium = driver.chromium.launch(
            executable_path=os.environ.get("PIGUARD_TEST_CHROMIUM"),
        )
        with chromium.new_page() as page:
            yield page
        chromium.close()


@pytest.fixture
def hardware_3d_page():
    executable = os.environ.get("PIGUARD_TEST_3D_CHROMIUM")
    if not executable:
        pytest.skip("Set PIGUARD_TEST_3D_CHROMIUM to an accelerated local Chromium executable")
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(
            executable_path=executable,
            args=["--use-angle=metal"] if sys.platform == "darwin" else [],
            proxy={"server": "http://127.0.0.1:9", "bypass": "127.0.0.1"},
        )
        with browser.new_page(viewport={"width": 1440, "height": 1000}) as page:
            yield page
        browser.close()


@pytest.fixture(scope="module")
def pdf_text_reader():
    executable = shutil.which("pdftotext")
    if not executable:
        pytest.skip("PDF text checks require Poppler's pdftotext executable")
    return executable
