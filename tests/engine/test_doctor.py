"""``oasr doctor``, the stale-extension warning and the server's log bridge.

The three things a first-time user had no way to see: whether the machine has
what the JIT needs, whether a pulled checkout is still running last month's
extensions, and what the engine is doing while a cold start compiles kernels.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time

import pytest

from oasr import _logging, doctor


class TestStaleExtensions:
    """``git pull`` updates the sources and nothing rebuilds the extensions."""

    def _checkout(self, tmp_path, monkeypatch, *, source_age_s: float):
        pkg = tmp_path / "oasr"
        pkg.mkdir()
        (tmp_path / "CMakeLists.txt").write_text("project(oasr)\n")
        for sub in ("rust/crates/oasr-serve/src", "csrc/pybind"):
            (tmp_path / sub).mkdir(parents=True)
        rs = tmp_path / "rust/crates/oasr-serve/src/lib.rs"
        cc = tmp_path / "csrc/pybind/pybind_main.cpp"
        rs.write_text("// rust\n")
        cc.write_text("// c++\n")
        now = time.time()
        for lib in (
            pkg / "_C.cpython-312-x86_64-linux-gnu.so",
            pkg / "_core.cpython-312-x86_64-linux-gnu.so",
        ):
            lib.write_bytes(b"\x7fELF")
            os.utime(lib, (now - 100, now - 100))
        for src in (rs, cc, tmp_path / "CMakeLists.txt"):
            os.utime(src, (now - 100 - source_age_s, now - 100 - source_age_s))
        monkeypatch.setattr(doctor, "_PACKAGE_DIR", pkg)
        return rs, cc

    def test_sources_older_than_the_build_are_fine(self, tmp_path, monkeypatch):
        self._checkout(tmp_path, monkeypatch, source_age_s=60)
        assert doctor.stale_extensions() == []

    def test_a_newer_rust_source_marks_core_and_only_core(self, tmp_path, monkeypatch):
        rs, _ = self._checkout(tmp_path, monkeypatch, source_age_s=60)
        os.utime(rs, None)  # touched now: after the build
        (stale,) = doctor.stale_extensions()
        assert stale.name == "oasr._core" and stale.status == doctor.WARN
        assert "older than its sources" in stale.detail and "pip install" in stale.fix

    def test_a_newer_cxx_source_marks_c(self, tmp_path, monkeypatch):
        _, cc = self._checkout(tmp_path, monkeypatch, source_age_s=60)
        os.utime(cc, None)
        assert [c.name for c in doctor.stale_extensions()] == ["oasr._C"]

    def test_an_installed_package_has_nothing_to_compare(self, tmp_path, monkeypatch):
        (tmp_path / "site-packages/oasr").mkdir(parents=True)
        monkeypatch.setattr(doctor, "_PACKAGE_DIR", tmp_path / "site-packages/oasr")
        assert doctor.stale_extensions() == []


class TestTheKernelCache:
    """A compiled kernel is a shared library the server loads as code."""

    @pytest.fixture
    def cache(self, tmp_path, monkeypatch):
        from oasr.jit import env

        root = tmp_path / "jit"
        root.mkdir(mode=0o755)
        monkeypatch.setattr(env, "OASR_JIT_DIR", root)  # read from the environment at import
        return root

    def test_a_cache_only_its_owner_writes_is_fine(self, cache):
        check = doctor._check_jit_cache()
        assert check.status == doctor.OK and str(cache) in check.detail

    def test_one_group_members_write_is_fine_too(self, cache):
        """The container image's: an arbitrary UID in group 0 has to write it."""
        cache.chmod(0o775)
        assert doctor._check_jit_cache().status == doctor.OK

    def test_one_anyone_can_write_is_a_warning(self, cache):
        cache.chmod(0o777)
        check = doctor._check_jit_cache()
        assert check.status == doctor.WARN and "every user" in check.detail
        assert "chmod o-w" in check.fix


class TestTheReport:
    def test_the_toolchain_checks_run_without_touching_a_gpu(self):
        checks = doctor.run_checks(gpu=False)
        names = [c.name for c in checks]
        assert {
            "python",
            "torch",
            "nvcc",
            "c++",
            "ninja",
            "CUTLASS headers",
            "kernel cache",
        } <= set(names)
        assert "driver" not in names and not any(n.startswith("gpu") for n in names)
        assert all(c.status in (doctor.OK, doctor.WARN, doctor.FAIL) for c in checks)

    def test_a_check_that_raises_is_reported_not_propagated(self):
        def boom():
            raise RuntimeError("no such tool")

        (check,) = doctor._guard("nvcc", boom)
        assert check.status == doctor.FAIL and "no such tool" in check.detail

    def test_a_failure_shows_its_fix_and_sets_the_exit_code(self, monkeypatch, capsys):
        broken = [
            doctor.Check("python", doctor.OK, "3.12.3"),
            doctor.Check("nvcc", doctor.FAIL, "not found", "install a CUDA 13 toolkit"),
        ]
        monkeypatch.setattr(doctor, "run_checks", lambda gpu=True: broken)
        assert doctor.main(["--no-gpu"]) == 1
        out = capsys.readouterr().out
        assert "FAIL  nvcc" in out and "fix: install a CUDA 13 toolkit" in out
        assert "1 problem(s) would stop the engine" in out

    def test_a_clean_machine_is_ready(self, monkeypatch, capsys):
        monkeypatch.setattr(
            doctor, "run_checks", lambda gpu=True: [doctor.Check("python", doctor.OK, "3.12")]
        )
        assert doctor.main([]) == 0
        assert capsys.readouterr().out.rstrip().endswith("Ready.")


@contextlib.contextmanager
def _bare_root_logger():
    """The root logger as a fresh process has it.

    Inside the test body, not in a fixture: pytest's own capture handlers are
    attached to the root logger for each phase, and ``configure_*`` leaves a
    root that already has handlers alone -- which is the behaviour under test.
    """
    root = logging.getLogger()
    saved, level = root.handlers[:], root.level
    root.handlers.clear()
    try:
        yield root
    finally:
        root.handlers[:] = saved
        root.setLevel(level)


class TestKernelsBuiltAheadOfTime:
    """A server that may not compile has no compiler to report, and must have its kernels."""

    @pytest.fixture
    def no_providers(self, monkeypatch):
        from oasr.jit import artifacts

        monkeypatch.setattr(artifacts, "providers", lambda: ())

    def test_without_providers_kernels_compile_and_that_is_fine(self, no_providers, monkeypatch):
        monkeypatch.delenv("OASR_DISABLE_JIT", raising=False)
        check = doctor._check_precompiled()
        assert (check.status, check.detail) == (
            doctor.OK,
            "none found: kernels compile on first use",
        )

    def test_a_disabled_jit_with_nothing_precompiled_is_a_failure(self, no_providers, monkeypatch):
        monkeypatch.setenv("OASR_DISABLE_JIT", "1")
        check = doctor._check_precompiled()
        assert check.status == doctor.FAIL and "every kernel would be refused" in check.detail
        assert "python -m oasr.aot" in check.fix

    def test_a_disabled_jit_needs_no_compiler(self, monkeypatch):
        """The image has none; saying so at every start would teach people to skip the report."""

        def probed() -> doctor.Check:
            raise AssertionError("the compiler was looked for")

        monkeypatch.setenv("OASR_DISABLE_JIT", "1")
        check = doctor._unless_jit_disabled("nvcc", probed)()
        assert (check.name, check.status) == ("nvcc", doctor.OK) and "not needed" in check.detail
        monkeypatch.delenv("OASR_DISABLE_JIT")
        with pytest.raises(AssertionError):
            doctor._unless_jit_disabled("nvcc", probed)()


class TestTheServersLogBridge:
    """Python's records used to be dropped (INFO) or reach stderr bare (WARNING)."""

    def test_flags_are_read_in_both_spellings(self):
        argv = ["oasr-server", "--log-level", "debug", "--log-format=json", "--log-level=warn"]
        assert _logging._flag(argv, "--log-level") == "warn"  # the last one wins
        assert _logging._flag(argv, "--log-format") == "json"
        assert _logging._flag(argv, "--missing") is None

    def test_info_reaches_stdout_in_the_servers_text_shape(self, capsys):
        with _bare_root_logger():
            _logging.configure_server_logging(["oasr-server"])
            logging.getLogger("oasr.jit").info("compiling CUDA kernel module %r", "norm")
        line = capsys.readouterr().out.strip()
        assert line.endswith("INFO oasr.jit: compiling CUDA kernel module 'norm'")
        assert line[4] == "-" and line.split()[0].endswith("Z")  # an ISO-8601 UTC timestamp

    def test_the_level_flag_is_honoured(self, capsys):
        with _bare_root_logger():
            _logging.configure_server_logging(["oasr-server", "--log-level", "warn"])
            logging.getLogger("oasr.engine").info("quiet")
            logging.getLogger("oasr.engine").warning("loud")
        assert capsys.readouterr().out.strip().endswith("oasr.engine: loud")

    def test_json_lines_match_the_front_ends_fields(self, capsys):
        with _bare_root_logger():
            _logging.configure_server_logging(["oasr-server", "--log-format", "json"])
            logging.getLogger("oasr.engine").warning("pool at %d%%", 90)
        record = json.loads(capsys.readouterr().out)
        assert record["level"] == "WARNING" and record["target"] == "oasr.engine"
        assert record["fields"] == {"message": "pool at 90%"}

    def test_an_application_that_configured_logging_is_left_alone(self):
        with _bare_root_logger() as root:
            mine = logging.NullHandler()
            root.addHandler(mine)
            _logging.configure_server_logging(["oasr-server"])
            assert root.handlers == [mine]

    def test_a_help_run_configures_nothing(self):
        from oasr._server_cli import _prepare

        with _bare_root_logger() as root:
            _prepare(["oasr-server", "--help"])
            assert root.handlers == []
