from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE_PATH = Path(__file__).with_name("production_supervisor.py")
SPEC = importlib.util.spec_from_file_location("production_supervisor", MODULE_PATH)
assert SPEC and SPEC.loader
supervisor_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = supervisor_module
SPEC.loader.exec_module(supervisor_module)


class SupervisorStopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        pid_dir = root / "run"
        pid_dir.mkdir()
        config = {
            "engine": {
                "exe": str(root / "ninfer-serve.exe"),
                "model": str(root / "model.ninfer"),
                "port": 8082,
                "stats_port": 18092,
            },
            "proxy": {
                "script": str(root / "keepalive_proxy.py"),
                "listen_port": 8081,
            },
            "paths": {
                "log_dir": str(root / "logs"),
                "pid_dir": str(pid_dir),
                "status_file": str(root / "status.json"),
            },
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        self.supervisor = supervisor_module.Supervisor(config_path)
        self.supervisor.supervisor_pid_file.write_text("100\n", encoding="ascii")
        self.supervisor.proxy_pid_file.write_text("300\n", encoding="ascii")
        self.supervisor.engine_pid_file.write_text("200\n", encoding="ascii")
        self.alive = {100, 200, 300}
        self.stop_order: list[int] = []
        self.fail_pids: set[int] = set()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def identity(self, pid: int) -> supervisor_module.ProcessIdentity:
        if pid == 100:
            image = "C:\\Python314\\python.exe"
            command = "python.exe production_supervisor.py run --config config.json"
        elif pid == 300:
            image = "C:\\Python314\\python.exe"
            command = "python.exe keepalive_proxy.py 8081 8082"
        else:
            image = "I:\\engine\\ninfer-serve.exe"
            command = "ninfer-serve.exe model.ninfer --port 8082"
        return supervisor_module.ProcessIdentity(pid, image, command, pid * 1000)

    def stop_pid(self, pid: int | None, *args, **kwargs) -> bool:
        self.assertIsNotNone(pid)
        self.stop_order.append(int(pid))
        if pid in self.fail_pids:
            return False
        self.alive.discard(int(pid))
        return True

    def patches(self):
        return (
            patch.object(supervisor_module, "process_alive", side_effect=lambda pid: pid in self.alive),
            patch.object(supervisor_module, "process_identity", side_effect=lambda pid: self.identity(pid) if pid in self.alive else None),
            patch.object(supervisor_module, "stop_pid", side_effect=self.stop_pid),
            patch.object(supervisor_module, "port_open", return_value=False),
            patch.object(supervisor_module, "find_supervisor_pids", return_value=[]),
        )

    def test_run_does_not_treat_itself_as_an_existing_supervisor(self) -> None:
        with (
            patch.object(supervisor_module, "read_pid", return_value=None),
            patch.object(supervisor_module, "find_supervisor_pids", return_value=[os.getpid()]),
            patch.object(supervisor_module, "process_alive", return_value=True),
            patch.object(self.supervisor, "_cleanup_stale", side_effect=RuntimeError("cleanup reached")),
        ):
            with self.assertRaisesRegex(RuntimeError, "cleanup reached"):
                self.supervisor.run()

    def test_status_verification_accepts_forward_slash_config_path(self) -> None:
        self.supervisor.status_file.write_text(
            json.dumps({"supervisor_pid": 100, "config_sha256": supervisor_module.config_hash(self.supervisor.config)}),
            encoding="utf-8",
        )
        script = str(MODULE_PATH.resolve()).replace("\\", "/")
        config = str(self.supervisor.config_path).replace("\\", "/")
        identity = supervisor_module.ProcessIdentity(
            100,
            "C:\\Python314\\python.exe",
            f"python.exe -u {script} run --config {config}",
            1,
        )
        with patch.object(supervisor_module, "process_identity", return_value=identity):
            self.assertTrue(self.supervisor._status_file_verified())

    def test_supervisor_scan_filters_other_projects_and_accepts_forward_slashes(self) -> None:
        script = str(MODULE_PATH.resolve()).replace("\\", "/")
        identities = {
            100: supervisor_module.ProcessIdentity(100, "python.exe", f"python.exe -u {script} run --config {script}", 1),
            101: supervisor_module.ProcessIdentity(101, "python.exe", "python.exe -u C:/other/production_supervisor.py run --config C:/other/config.json", 1),
        }
        with (
            patch.object(supervisor_module.subprocess, "check_output", return_value="100\n101\n"),
            patch.object(supervisor_module, "process_identity", side_effect=lambda pid: identities.get(pid)),
        ):
            self.assertEqual(supervisor_module.find_supervisor_pids(), [100])

    def test_stops_supervisor_before_proxy_and_engine(self) -> None:
        alive, identity, stop_pid, port_open, find_supervisors = self.patches()
        with alive, identity, stop_pid, port_open, find_supervisors, patch.object(self.supervisor, "_publish") as publish:
            self.assertEqual(self.supervisor.stop(), 0)
        self.assertEqual(self.stop_order, [100, 300, 200])
        publish.assert_called_once_with("stopped")
        self.assertFalse(self.supervisor.supervisor_pid_file.exists())
        self.assertFalse(self.supervisor.proxy_pid_file.exists())
        self.assertFalse(self.supervisor.engine_pid_file.exists())

    def test_replacement_child_written_during_shutdown_is_cleaned(self) -> None:
        original_stop = self.stop_pid

        def replacing_stop(pid: int | None, *args, **kwargs) -> bool:
            result = original_stop(pid, *args, **kwargs)
            if pid == 100:
                self.alive.discard(200)
                self.alive.add(201)
                self.supervisor.engine_pid_file.write_text("201\n", encoding="ascii")
            return result

        alive, identity, stop_pid, port_open, find_supervisors = self.patches()
        with alive, identity, patch.object(supervisor_module, "stop_pid", side_effect=replacing_stop), port_open, find_supervisors:
            self.assertEqual(self.supervisor.stop(), 0)
        self.assertEqual(self.stop_order, [100, 300, 201])
        self.assertFalse(self.supervisor.engine_pid_file.exists())

    def test_supervisor_identity_mismatch_refuses_all_kills(self) -> None:
        def wrong_identity(pid: int) -> supervisor_module.ProcessIdentity:
            value = self.identity(pid)
            if pid == 100:
                return supervisor_module.ProcessIdentity(pid, "C:\\other\\other.exe", value.command, value.creation_time)
            return value

        alive, _, stop_pid, port_open, find_supervisors = self.patches()
        with alive, patch.object(supervisor_module, "process_identity", side_effect=wrong_identity), stop_pid, port_open, find_supervisors, patch.object(self.supervisor, "_publish") as publish:
            with self.assertRaises(RuntimeError):
                self.supervisor.stop()
        self.assertEqual(self.stop_order, [])
        publish.assert_called_once_with("stop_failed")
        self.assertTrue(self.supervisor.supervisor_pid_file.exists())
        self.assertTrue(self.supervisor.proxy_pid_file.exists())
        self.assertTrue(self.supervisor.engine_pid_file.exists())

    def test_supervisor_stop_failure_preserves_tracking(self) -> None:
        self.fail_pids.add(100)
        alive, identity, stop_pid, port_open, find_supervisors = self.patches()
        with alive, identity, stop_pid, port_open, find_supervisors, patch.object(self.supervisor, "_publish") as publish:
            with self.assertRaises(RuntimeError):
                self.supervisor.stop()
        self.assertEqual(self.stop_order, [100])
        publish.assert_called_once_with("stop_failed")
        self.assertTrue(self.supervisor.supervisor_pid_file.exists())
        self.assertTrue(self.supervisor.proxy_pid_file.exists())
        self.assertTrue(self.supervisor.engine_pid_file.exists())

    def test_child_stop_failure_preserves_both_child_pid_files(self) -> None:
        self.fail_pids.add(200)
        alive, identity, stop_pid, port_open, find_supervisors = self.patches()
        with alive, identity, stop_pid, port_open, find_supervisors, patch.object(self.supervisor, "_publish") as publish:
            with self.assertRaises(RuntimeError):
                self.supervisor.stop()
        self.assertEqual(self.stop_order, [100, 300, 200])
        publish.assert_called_once_with("stop_failed")
        self.assertTrue(self.supervisor.proxy_pid_file.exists())
        self.assertTrue(self.supervisor.engine_pid_file.exists())


if __name__ == "__main__":
    unittest.main()
