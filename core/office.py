"""LibreOffice on the server (no cloud, no Microsoft Office): the report's PDF and pictures Word stores as EMF/WMF."""
import glob
import os
import shutil
import subprocess
import tempfile

PLACES = (r"C:\Program Files\LibreOffice\program\soffice.exe", r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
          "/usr/bin/soffice", "/opt/libreoffice*/program/soffice")


def soffice(configured=None):
    """Path of soffice: the one given (or the LIBREOFFICE environment variable), else the PATH, else the usual
    install folders. None when it isn't installed."""
    configured = configured or os.environ.get("LIBREOFFICE")
    found = configured or shutil.which("soffice") or shutil.which("libreoffice")
    if found:
        return found
    for pattern in PLACES:
        hits = glob.glob(pattern)
        if hits:
            return hits[0]
    return None


def convert(files, to, timeout=180, configured=None):
    """{name: bytes} -> {name: converted bytes} in one LibreOffice run (names without the new extension).
    Files it couldn't convert are left out. Raises FileNotFoundError when LibreOffice isn't installed."""
    exe = soffice(configured)
    if not exe:
        raise FileNotFoundError("LibreOffice isn't installed (report.libreoffice in config/agent.yml)")
    with tempfile.TemporaryDirectory(prefix="uc108_office_") as tmp:
        src, out = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        os.makedirs(src)
        for name, data in files.items():
            with open(os.path.join(src, name), "wb") as f:
                f.write(data)
        profile = "file:///" + os.path.join(tmp, "profile").replace("\\", "/").lstrip("/")   # runs alongside an open LibreOffice
        subprocess.run([exe, f"-env:UserInstallation={profile}", "--headless", "--convert-to", to, "--outdir", out,
                        *[os.path.join(src, n) for n in files]], capture_output=True, timeout=timeout)
        result = {}
        for name in files:
            path = os.path.join(out, os.path.splitext(name)[0] + "." + to.split(":")[0])
            if os.path.exists(path):
                with open(path, "rb") as f:
                    result[name] = f.read()
        return result
