import hashlib
import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import bridge
import colab_t3 as cli


def write_install(folder, version, manifest=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for relative in bridge.REQUIRED_INSTALL_FILES:
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative == "colab_t3.py":
            path.write_text(f'VERSION = "{version}"\n', encoding="utf-8")
        elif relative.endswith(".json"):
            path.write_text("[]\n", encoding="utf-8")
        else:
            path.write_bytes(("fixture-" + relative).encode("utf-8"))
    if manifest:
        files = {}
        for relative in bridge.REQUIRED_INSTALL_FILES:
            data = (folder / relative).read_bytes()
            files[relative] = {"size": len(data),
                               "sha256": hashlib.sha256(data).hexdigest()}
        (folder / bridge.MANIFEST_NAME).write_text(
            json.dumps({"schema": 1, "files": files}), encoding="utf-8")
    return folder


def package_bytes(version="2.0.0", manifest=True, include=None):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "Colab-Bridge"
        write_install(folder, version, manifest=manifest)
        if include is not None:
            for relative in list(folder.rglob("*")):
                if relative.is_file() and relative.name not in include:
                    relative.unlink()
        buf = io.BytesIO()
        with ZipFile(buf, "w") as archive:
            for path in folder.rglob("*"):
                if path.is_file():
                    archive.write(path, "Colab-Bridge/" + path.relative_to(folder).as_posix())
    return buf.getvalue()


def release_for(raw, version="2.0.0"):
    name = "Colab-Bridge-Windows-x64.zip"
    url = f"https://github.com/{bridge.REPO}/releases/download/v{version}/{name}"
    asset = {"name": name, "browser_download_url": url,
             "digest": "sha256:" + hashlib.sha256(raw).hexdigest(), "size": len(raw)}
    return {"tag_name": f"v{version}", "assets": [asset]}


def catalog_urlopen(gguf=None, safetensors=None):
    gguf = Path("catalog.json").read_bytes() if gguf is None else gguf
    safetensors = (Path("catalog_safetensors.json").read_bytes()
                   if safetensors is None else safetensors)

    def open_url(url, **kwargs):
        return io.BytesIO(safetensors if url.endswith("catalog_safetensors.json") else gguf)
    return open_url


class Features(unittest.TestCase):
    def test_update_keeps_only_verified_installation(self):
        raw = package_bytes()
        release = release_for(raw)
        asset = release["assets"][0]
        asset["digest"] = "sha256:wrong"
        with tempfile.TemporaryDirectory() as home, patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            with self.assertRaises(ValueError):
                bridge.download(release)
            asset["digest"] = "sha256:" + hashlib.sha256(raw).hexdigest()
            with patch.object(ZipFile, "extractall", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    bridge.download(release)
            self.assertEqual(list(Path(home).iterdir()), [])
            root = bridge.download(release)
            self.assertEqual((root / "Colab-Bridge.exe").read_bytes(),
                             b"fixture-Colab-Bridge.exe")
            self.assertEqual({p.name for p in root.parent.iterdir()},
                             {"Colab-Bridge", bridge.STAGING_MARKER})

    def test_download_validates_size_limits_and_deadline(self):
        raw = package_bytes()
        release = release_for(raw)
        asset = release["assets"][0]
        with tempfile.TemporaryDirectory() as home, patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            missing = dict(asset)
            missing.pop("size")
            with self.assertRaises(ValueError):
                bridge.download({"tag_name": "v2.0.0", "assets": [missing]})
            with self.assertRaises(ValueError):
                bridge.download({"tag_name": "v2.0.0", "assets": [dict(asset, size=0)]})
            with self.assertRaises(ValueError):
                bridge.download({"tag_name": "v2.0.0", "assets": [
                    dict(asset, size=bridge.MAX_DOWNLOAD_BYTES + 1)]})
            with self.assertRaises(ValueError):
                bridge.download({"tag_name": "v2.0.0", "assets": [
                    dict(asset, size=len(raw) + 1)]})
            with patch.object(bridge, "MAX_DOWNLOAD_SECONDS", -1):
                with self.assertRaises(ValueError):
                    bridge.download(release)
            with patch.object(bridge, "MAX_ZIP_ENTRIES", 1):
                with self.assertRaises(ValueError):
                    bridge.download(release)
            with patch.object(bridge, "MAX_UNCOMPRESSED_BYTES", 1):
                with self.assertRaises(ValueError):
                    bridge.download(release)
            with patch.object(bridge, "MAX_COMPRESSION_RATIO", 0.01):
                with self.assertRaises(ValueError):
                    bridge.download(release)
            self.assertEqual(list(Path(home).iterdir()), [])

    def test_broken_install_is_rejected_and_repaired(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root:
            home, root = Path(home), Path(root)
            extracted = write_install(home / "ColabBridge-test" / "Colab-Bridge", "2.0.0", manifest=True)
            bridge._mark_staging(extracted.parent)
            # Falta runtime/pythonw.exe en una instalacion existente: no es valida.
            broken = write_install(root / "2.0.0" / "Colab-Bridge", "2.0.0", manifest=True)
            (broken / "runtime" / "pythonw.exe").unlink()
            self.assertFalse(bridge._valid_install(broken, "2.0.0"))
            with patch.object(bridge, "download", return_value=extracted) as download:
                executable = bridge.install({"tag_name": "v2.0.0"}, root=root)
            download.assert_called_once()
            self.assertEqual(executable, root / "2.0.0" / "Colab-Bridge" / "Colab-Bridge.exe")
            self.assertTrue((executable.parent / "runtime" / "pythonw.exe").is_file())

    def test_manifest_hashes_verify_extract_and_install(self):
        raw = package_bytes(manifest=True)
        release = release_for(raw)
        with tempfile.TemporaryDirectory() as home, patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            root = bridge.download(release)
            self.assertTrue(bridge._verify_package(root))
            tampered = root / "runtime" / "pythonw.exe"
            tampered.write_bytes(tampered.read_bytes() + b"!")
            self.assertFalse(bridge._verify_package(root))
            self.assertFalse(bridge._valid_install(root, "2.0.0"))
            self.assertEqual(len(list(Path(home).iterdir())), 1)

    def test_install_verifies_version_and_cleans_staging(self):
        raw = package_bytes()
        release = release_for(raw)
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root, \
                patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            stale = Path(root) / "2.0.0" / ".2.0.0-orphan"
            stale.mkdir(parents=True)
            (stale / "partial").write_bytes(b"x")
            bridge._mark_staging(stale)
            user_old = Path(root) / "2.0.0" / ".2.0.0-user"
            user_old.mkdir(parents=True)
            (user_old / "keep").write_bytes(b"keep")
            unrelated = Path(root) / "2.0.0" / ".no-tocar"
            unrelated.mkdir(parents=True)
            executable = bridge.install(release, root=Path(root))
            self.assertEqual(executable, Path(root) / "2.0.0" / "Colab-Bridge" / "Colab-Bridge.exe")
            self.assertFalse(stale.exists())
            self.assertTrue(user_old.is_dir())
            self.assertTrue(unrelated.is_dir())
            self.assertTrue(executable.is_file())
            self.assertEqual(list(Path(home).iterdir()), [])
            with patch.object(bridge, "download", side_effect=AssertionError("download repeated")):
                self.assertEqual(bridge.install(release, root=Path(root)), executable)

    def test_install_recovers_incomplete_and_keeps_rollback(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root:
            home, root = Path(home), Path(root)
            extracted = write_install(home / "ColabBridge-test" / "Colab-Bridge", "2.0.0", manifest=True)
            bridge._mark_staging(extracted.parent)
            for version, manifest in (("1.0.0", False), ("1.5.0", True)):
                write_install(root / version / "Colab-Bridge", version, manifest=manifest)
            incomplete = root / "2.0.0" / "Colab-Bridge"
            incomplete.mkdir(parents=True)
            (incomplete / "partial").write_bytes(b"partial")
            with patch.object(bridge, "download", return_value=extracted):
                with self.assertRaisesRegex(ValueError, "no se reconoce"):
                    bridge.install({"tag_name": "v2.0.0"}, root=root)
            # Un destino sin marcador ni instalacion reconocible no se borra.
            self.assertTrue((incomplete / "partial").is_file())
            self.assertTrue((root / "1.0.0" / "Colab-Bridge").is_dir())
            # Si el usuario lo retira, la instalacion continua y conserva el rollback.
            (incomplete / "partial").unlink()
            incomplete.rmdir()
            extracted = write_install(home / "ColabBridge-test2" / "Colab-Bridge", "2.0.0", manifest=True)
            bridge._mark_staging(extracted.parent)
            with patch.object(bridge, "download", return_value=extracted):
                executable = bridge.install({"tag_name": "v2.0.0"}, root=root)
            self.assertEqual(executable, root / "2.0.0" / "Colab-Bridge" / "Colab-Bridge.exe")
            self.assertEqual(executable.read_bytes(), b"fixture-Colab-Bridge.exe")
            self.assertTrue((root / "1.5.0" / "Colab-Bridge" / "Colab-Bridge.exe").is_file())
            self.assertFalse((root / "1.0.0").exists())
            self.assertEqual(list(home.iterdir()), [])
            self.assertEqual(list((root / "2.0.0").iterdir()), [root / "2.0.0" / "Colab-Bridge"])

    def test_install_cleans_staging_after_copy_failure(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root:
            home, root = Path(home), Path(root)
            extracted = write_install(home / "ColabBridge-test" / "Colab-Bridge", "2.0.0", manifest=True)
            bridge._mark_staging(extracted.parent)
            with patch.object(bridge, "download", return_value=extracted), \
                    patch.object(bridge.shutil, "copytree", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    bridge.install({"tag_name": "v2.0.0"}, root=root)
            self.assertFalse((root / "2.0.0" / "Colab-Bridge").exists())
            self.assertEqual(list((root / "2.0.0").iterdir()), [])
            self.assertEqual(list(home.iterdir()), [])

    def test_install_rejects_wrong_package_version(self):
        raw = package_bytes(version="1.0.0")
        release = release_for(raw, version="2.0.0")
        asset = release["assets"][0]
        asset["digest"] = "sha256:" + hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root, \
                patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            with self.assertRaises(ValueError):
                bridge.install(release, root=Path(root))
            self.assertFalse((Path(root) / "2.0.0").exists())
            self.assertEqual(list(Path(home).iterdir()), [])

    def test_running_version_survives_rollback_cleanup(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for version in ("1.0.0", "1.2.0", "1.5.0", "2.0.0"):
                write_install(root / version / "Colab-Bridge", version)
            with patch.object(bridge, "_running_install_version", return_value="1.2.0"):
                bridge._cleanup_old_installs(root, "2.0.0", "1.5.0")
            self.assertTrue((root / "1.2.0").is_dir())  # version en ejecucion
            self.assertTrue((root / "1.5.0").is_dir())  # rollback anterior
            self.assertTrue((root / "2.0.0").is_dir())
            self.assertFalse((root / "1.0.0").exists())

    def test_cleanup_preserves_unrecognized_folders_and_user_files(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write_install(root / "1.0.0" / "Colab-Bridge", "1.0.0")
            (root / "1.0.0" / "notas.txt").write_text("usuario", encoding="utf-8")
            (root / "1.2.0").mkdir()
            (root / "1.2.0" / "mio.txt").write_text("usuario", encoding="utf-8")
            write_install(root / "1.5.0" / "Colab-Bridge", "1.5.0")
            bridge._cleanup_old_installs(root, "2.0.0", "1.5.0")
            self.assertFalse((root / "1.0.0" / "Colab-Bridge").exists())
            self.assertTrue((root / "1.0.0" / "notas.txt").is_file())
            self.assertTrue((root / "1.2.0" / "mio.txt").is_file())
            self.assertTrue((root / "1.5.0" / "Colab-Bridge" / "Colab-Bridge.exe").is_file())

    def test_install_holds_mutex_during_cleanup_and_download(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root:
            home, root = Path(home), Path(root)
            extracted = write_install(home / "ColabBridge-test" / "Colab-Bridge", "2.0.0", manifest=True)
            bridge._mark_staging(extracted.parent)
            acquired, release = threading.Event(), threading.Event()

            def holder():
                with cli.file_lock(root / ".install.lock", timeout=1):
                    acquired.set()
                    release.wait(timeout=5)

            thread = threading.Thread(target=holder)
            thread.start()
            try:
                self.assertTrue(acquired.wait(timeout=2))
                with patch.object(bridge, "INSTALL_LOCK_TIMEOUT", 0.1), \
                        patch.object(bridge, "download", side_effect=AssertionError("no debe descargar")):
                    with self.assertRaises(cli.ToolError):
                        bridge.install({"tag_name": "v2.0.0"}, root=root)
            finally:
                release.set()
                thread.join(timeout=5)
            with patch.object(bridge, "download", return_value=extracted):
                executable = bridge.install({"tag_name": "v2.0.0"}, root=root)
            self.assertEqual(executable, root / "2.0.0" / "Colab-Bridge" / "Colab-Bridge.exe")

    def test_manifest_required_for_new_packages_but_legacy_install_ok(self):
        import shutil
        sandbox = Path(tempfile.mkdtemp(prefix="cb-legacy-"))
        self.addCleanup(lambda: shutil.rmtree(sandbox, ignore_errors=True))
        legacy = write_install(sandbox / "Colab-Bridge", "1.4.9", manifest=False)
        self.assertTrue(bridge._valid_install(legacy, "1.4.9"))
        self.assertFalse(bridge._verify_package(legacy, require_manifest=True))
        # Una version nueva sin manifiesto ya no es valida.
        sandbox2 = Path(tempfile.mkdtemp(prefix="cb-new-"))
        self.addCleanup(lambda: shutil.rmtree(sandbox2, ignore_errors=True))
        new_missing = write_install(sandbox2 / "Colab-Bridge", "2.0.0", manifest=False)
        self.assertFalse(bridge._valid_install(new_missing, "2.0.0"))
        raw = package_bytes(version="2.0.0", manifest=False)
        release = release_for(raw)
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root, \
                patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)):
            with self.assertRaises(ValueError):
                bridge.download(release, root=Path(root))
            self.assertEqual(list(Path(home).iterdir()), [])
        sandbox3 = Path(tempfile.mkdtemp(prefix="cb-ext-"))
        self.addCleanup(lambda: shutil.rmtree(sandbox3, ignore_errors=True))
        extracted = write_install(sandbox3 / "Colab-Bridge", "2.0.0", manifest=False)
        with tempfile.TemporaryDirectory() as root, \
                patch.object(bridge, "download", return_value=extracted):
            with self.assertRaises(ValueError):
                bridge.install({"tag_name": "v2.0.0"}, root=Path(root))
            self.assertFalse((Path(root) / "2.0.0" / "Colab-Bridge").exists())

    def test_download_cleans_old_staging_and_checks_free_space(self):
        with tempfile.TemporaryDirectory() as home:
            home = Path(home)
            old = home / "ColabBridge-copia"
            old.mkdir()
            (old / "notas.txt").write_bytes(b"usuario")
            os.utime(old, (1, 1))
            legacy_own = home / "ColabBridge-old"
            legacy_own.mkdir()
            (legacy_own / "partial").write_bytes(b"x")
            os.utime(legacy_own, (1, 1))
            own_old = home / "ColabBridge-own-old"
            own_old.mkdir()
            (own_old / "partial").write_bytes(b"x")
            bridge._mark_staging(own_old)
            os.utime(own_old, (1, 1))
            fresh = home / "ColabBridge-fresh"
            fresh.mkdir()
            bridge._mark_staging(fresh)
            with patch.object(Path, "home", return_value=home):
                bridge._cleanup_download_staging()
            self.assertEqual((old / "notas.txt").read_bytes(), b"usuario")
            self.assertTrue(legacy_own.is_dir())
            self.assertFalse(own_old.exists())
            self.assertTrue(fresh.is_dir())
        release = release_for(package_bytes())
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root, \
                patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "_free_bytes", return_value=None):
            with self.assertRaises(ValueError) as caught:
                bridge.download(release, root=Path(root))
            self.assertIn("No se pudo comprobar el espacio libre", str(caught.exception))
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as root, \
                patch.object(Path, "home", return_value=Path(home)), \
                patch.object(bridge, "_free_bytes", side_effect=[10**12, 10**12, 0]):
            with self.assertRaises(ValueError):
                bridge.download(release, root=Path(root))

    def test_catalog_pair_rollback_and_dir_fsync(self):
        original = Path("catalog.json").read_bytes()
        st_original = Path("catalog_safetensors.json").read_bytes()
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "catalog.json"
            st_dest = dest.parent / "catalog_safetensors.json"
            with patch.object(bridge, "urlopen", side_effect=catalog_urlopen()):
                bridge.sync_catalog(dest)
            self.assertEqual(dest.read_bytes(), original)
            # Falla el segundo replace: el primero se restaura y no queda pareja mixta.
            real_replace = os.replace
            calls = {"n": 0}
            def flaky_replace(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("busy")
                return real_replace(src, dst)
            with patch.object(bridge, "urlopen",
                              side_effect=catalog_urlopen(original + b" ",
                                                          st_original + b" ")), \
                    patch.object(bridge.os, "replace", side_effect=flaky_replace):
                with self.assertRaises(OSError):
                    bridge.sync_catalog(dest)
            self.assertEqual(dest.read_bytes(), original)
            self.assertEqual(st_dest.read_bytes(), st_original)
            self.assertEqual({p.name for p in dest.parent.iterdir()},
                             {"catalog.json", "catalog_safetensors.json"})
            with patch.object(bridge, "urlopen", side_effect=catalog_urlopen(original + b" ")), \
                    patch.object(bridge, "_fsync_dir") as fsync_dir:
                bridge.sync_catalog(dest)
            self.assertTrue(fsync_dir.called)

    def test_shortcuts_and_restart_script(self):
        captured = {}
        with tempfile.TemporaryDirectory() as folder:
            link = Path(folder) / "Mi Colab renombrado.lnk"
            link.write_bytes(b"fixture")
            executable = Path(folder) / "new" / "Colab-Bridge.exe"
            def fake_run(command, **kwargs):
                captured["command"] = command
                script = command[-1]
                import re as _re
                match = _re.search(r"Get-Content -LiteralPath '((?:[^']|'')*)'", script)
                self.assertIsNotNone(match)
                list_path = Path(match.group(1).replace("''", "'"))
                captured["links"] = json.loads(list_path.read_text(encoding="utf-8"))
                return type("Result", (), {"stdout": "1\n"})()
            with patch.object(bridge.subprocess, "run", side_effect=fake_run):
                updated = bridge.update_shortcuts(executable, [link])
            self.assertEqual(updated, 1)
            command = captured["command"]
            self.assertEqual(command[:4], ["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden"])
            self.assertIn("TargetPath", command[-1])
            self.assertIn(str(executable), command[-1])
            self.assertEqual(captured["links"], [str(link)])
            self.assertLess(len(command[-1]), 2000)
            self.assertIn("StartsWith", command[-1])
            self.assertEqual(command[-1].count("{"), command[-1].count("}"))
            restart = bridge.restart_script(executable, 42)
            self.assertIn("Wait-Process -Id 42", restart)
            self.assertIn("Start-Process", restart)

    def test_shortcuts_use_real_desktop_and_match_any_install(self):
        with tempfile.TemporaryDirectory() as folder:
            desktop = Path(folder) / "OneDrive" / "Desktop"
            desktop.mkdir(parents=True)
            link = desktop / "Otro nombre.lnk"
            link.write_bytes(b"fixture")
            executable = Path(folder) / "manual" / "Colab-Bridge.exe"
            def fake_run(command, **kwargs):
                script = command[-1]
                import re as _re
                match = _re.search(r"Get-Content -LiteralPath '((?:[^']|'')*)'", script)
                list_path = Path(match.group(1).replace("''", "'"))
                captured_links = json.loads(list_path.read_text(encoding="utf-8"))
                self.assertEqual(captured_links, [str(link)])
                self.assertIn("GetFileName", script)
                self.assertNotIn("ColabBridge.*", script)
                return type("Result", (), {"stdout": "0\n"})()
            with patch.dict(os.environ, {"APPDATA": str(Path(folder) / "AppData")}), \
                    patch.object(bridge, "_desktop_folder", return_value=desktop), \
                    patch.object(bridge.subprocess, "run", side_effect=fake_run) as run:
                self.assertEqual(bridge.update_shortcuts(executable), 0)
            self.assertEqual(run.call_count, 1)

    def test_shortcuts_failure_does_not_raise(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as folder:
            link = Path(folder) / "a.lnk"
            link.write_bytes(b"fixture")
            executable = Path(folder) / "Colab-Bridge.exe"
            err = io.StringIO()
            with patch.object(bridge.subprocess, "run", side_effect=OSError("powershell missing")), \
                    contextlib.redirect_stderr(err):
                self.assertEqual(bridge.update_shortcuts(executable, [link]), 0)
            self.assertIn("powershell missing", bridge.LAST_SHORTCUT_ERROR)
            self.assertIn("accesos directos", err.getvalue())

    def test_usage(self):
        self.assertIn("5.0 h", bridge.usage("Current balance: 10 compute units\nUsage rate: 2.00/hr"))
        self.assertNotIn("h de saldo",bridge.usage("Current balance: 10\nUsage rate: 0.00/hr"))
        self.assertEqual(bridge.usage("offline"),"")

    def test_catalog(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "catalog.json"
            original = Path("catalog.json").read_bytes()
            st_original = Path("catalog_safetensors.json").read_bytes()
            opener = catalog_urlopen()
            with patch.object(bridge, "urlopen", side_effect=opener):
                self.assertGreater(bridge.sync_catalog(dest), 0)
            self.assertEqual(dest.read_bytes(), original)
            self.assertEqual((dest.parent / "catalog_safetensors.json").read_bytes(), st_original)
            with patch.object(bridge, "urlopen", side_effect=opener), \
                    patch("os.replace") as swap:
                bridge.sync_catalog(dest)
                swap.assert_not_called()
            with patch.object(bridge, "urlopen", side_effect=catalog_urlopen(original + b" ")), \
                    patch("os.replace", side_effect=OSError("busy")):
                with self.assertRaises(OSError):
                    bridge.sync_catalog(dest)
            self.assertEqual(set(dest.parent.iterdir()),
                             {dest, dest.parent / "catalog_safetensors.json"})
            self.assertEqual(dest.read_bytes(), original)
            malicious = [["name", "../bad-GGUF", "General", 1, 2, 3, 4096]]
            with patch.object(bridge, "urlopen",
                              side_effect=catalog_urlopen(json.dumps(malicious).encode())):
                with self.assertRaises(ValueError):
                    bridge.sync_catalog(dest)
            self.assertEqual(dest.read_bytes(), original)

    def test_catalog_validation_extras_truncation_and_safetensors(self):
        original = Path("catalog.json").read_bytes()
        st_original = Path("catalog_safetensors.json").read_bytes()
        self.assertTrue(bridge._valid_gguf_rows(json.loads(original)))
        self.assertTrue(bridge._valid_safetensors_rows(json.loads(st_original)))
        base = json.loads(original)
        bad_rows = []
        row = list(base[0])
        row[9] = 123  # nombre de archivo no valido
        bad_rows.append([row])
        row = list(base[0])
        row[4] = row[3] - 1  # q6 <= q4
        bad_rows.append([row])
        row = list(base[0])
        row[7] = "../evil.gguf"
        bad_rows.append([row])
        row = list(base[0])
        row[11] = 1.5  # license no str
        bad_rows.append([row])
        row = list(base[0])
        row[12] = "quizas"  # gated no valido
        bad_rows.append([row])
        row = list(base[0])
        row[4] = row[3] + 1  # q6 y archivo explicito a la vez
        row[8] = "Qwen4-35B-A3B-Cyber-Q6_K.gguf"
        bad_rows.append([row])
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "catalog.json"
            for rows in bad_rows:
                with patch.object(bridge, "urlopen",
                                  side_effect=catalog_urlopen(json.dumps(rows).encode())):
                    with self.assertRaises(ValueError):
                        bridge.sync_catalog(dest)
            oversized = b"[" + b" " * bridge.CATALOG_MAX_BYTES + b"]"
            with patch.object(bridge, "urlopen",
                              side_effect=catalog_urlopen(oversized)):
                with self.assertRaises(ValueError):
                    bridge.sync_catalog(dest)
            bad_st = json.loads(st_original)
            bad_st[0]["files"] = ["../evil.safetensors"]
            with patch.object(bridge, "urlopen", side_effect=catalog_urlopen(
                    original, json.dumps(bad_st).encode())):
                with self.assertRaises(ValueError):
                    bridge.sync_catalog(dest)
            self.assertFalse(dest.exists())

    def test_connection_details_show_real_limits_and_capabilities(self):
        details = bridge.connection_details({
            "context": 131072, "output": 16384, "mmproj_file": "mmproj.gguf",
            "vision_ok": True, "tools_ok": True}, "en")
        self.assertEqual(details["context"], 131072)
        self.assertTrue(details["vision"] and details["tools"])
        self.assertIn("131,072", details["text"])
        self.assertIn("Vision: yes", details["text"])
        unverified = bridge.connection_details({
            "context": 32768, "output": 8192, "mmproj_file": "mmproj.gguf",
            "vision": True, "vision_ok": False}, "en")
        self.assertFalse(unverified["vision"])
        self.assertIn("Vision: no", unverified["text"])
        galician = bridge.connection_details({
            "context": 32768, "output": 8192, "vision_ok": True, "tools_ok": True}, "gl")
        self.assertIn("Saída máxima: 8,192", galician["text"])
        self.assertIn("Ferramentas: si", galician["text"])
        self.assertIn("Visión: si", galician["text"])
        for client in ("Cline", "Continue", "Open WebUI"):
            self.assertIn("Connection", bridge.client_text(client, "en"))
            self.assertIn("Conexión", bridge.client_text(client, "es"))

    @unittest.skipUnless(os.name == "nt", "junction solo en Windows")
    def test_cleanup_does_not_follow_ntfs_junctions(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            sentinel = base / "sentinel"
            sentinel.mkdir()
            (sentinel / "keep.txt").write_text("keep", encoding="utf-8")
            old = write_install(base / "root" / "1.0.0" / "Colab-Bridge", "1.0.0")
            link = old / "junction"
            made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(sentinel)],
                                  capture_output=True, text=True)
            if made.returncode != 0:
                self.skipTest("no se pudo crear junction NTFS")
            write_install(base / "root" / "2.0.0" / "Colab-Bridge", "2.0.0")
            with patch.object(bridge, "_running_install_version", return_value=None):
                bridge._cleanup_old_installs(base / "root", "2.0.0", None)
            self.assertFalse(old.exists())
            self.assertTrue((sentinel / "keep.txt").is_file())

    def test_release(self):
        with patch.object(bridge,"urlopen",return_value=io.BytesIO(b'{"tag_name":"v1.2.1"}')) :
            self.assertTrue(bridge.latest("1.2.0"))
        with patch.object(bridge,"urlopen",return_value=io.BytesIO(b'{"tag_name":"v1.1.0"}')):
            self.assertIsNone(bridge.latest("1.2.0"))

    def test_catalog_and_release_redirects_stay_https_in_expected_host(self):
        handler = bridge._SafeRedirectHandler(bridge.RAW_CATALOG_HOSTS)
        base = bridge.Request("https://raw.githubusercontent.com/org/repo/main/catalog.json")
        self.assertIsNone(handler.redirect_request(
            base, None, 302, "", {}, "http://raw.githubusercontent.com/org/repo/main/catalog.json"))
        self.assertIsNone(handler.redirect_request(
            base, None, 302, "", {}, "https://evil.example/catalog.json"))
        self.assertIsNotNone(handler.redirect_request(
            base, None, 302, "", {}, "https://raw.githubusercontent.com/org/repo/main/other.json"))
        for bad, hosts in (("http://raw.githubusercontent.com/x", bridge.RAW_CATALOG_HOSTS),
                           ("https://evil.example/x", bridge.RAW_CATALOG_HOSTS),
                           ("https://raw.githubusercontent.com/x", bridge.RELEASE_API_HOSTS)):
            with self.assertRaises(ValueError):
                bridge.urlopen(bad, allowed_hosts=hosts)

    def test_vault(self):
        vault=Mock()
        vault.get_password.return_value="fixture"
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,COLAB_T3_HOME=folder),patch.dict("sys.modules",keyring=vault):
            cli.save_state({"secure": True,"session": "test","api_key": "fixture"})
            self.assertNotIn("fixture",cli.state_path().read_text())
            self.assertEqual(cli.load_state()["api_key"],"fixture")

    def test_reconnect_never_reserves(self):
        state={"active": True,"api_key": "fixture","tunnel_mode": "ssh","session": "test"}
        with patch.object(cli,"load_state",return_value=state),patch.object(cli,"ensure_colab_cli"),patch.object(cli,"get_sessions",return_value={}),patch.object(cli,"grab_gpu") as reserve:
            self.assertRaises(cli.ToolError,cli.cmd_reconnect,None)
            reserve.assert_not_called()
