import os

import pytest

from scripts import exebench as eb
from tests.conftest import requires_gxx

pytestmark = [pytest.mark.slow, requires_gxx]

_WRAPPER = """\
extern "C" {
#include "placeholder.c"
}

#include <fstream>
#include <nlohmann/json.hpp>
using json = nlohmann::json;

int main(int argc, char** argv) {
    std::ifstream ifs(argv[1]);
    json input_json = json::parse(ifs);
    int x = input_json["x"];
    int result = double_it(x);
    json output_json;
    output_json["result"] = result;
    std::ofstream out_str(argv[2]);
    out_str << output_json;
    return 0;
}
"""


def test_exebench_wrapper_compiles_and_calls_real_function():
    wrapper = eb.Exebench_Wrapper(
        c_deps="int double_it(int x) { return x * 2; }\n",
        func_c_signature="int double_it(int x)",
        cpp_wrapper=_WRAPPER,
    )
    out = wrapper({"x": 21})
    assert out == {"result": 42}


def test_exebench_wrapper_bad_deps_raises_compile_error():
    with pytest.raises(eb.CompileError):
        eb.Exebench_Wrapper(
            c_deps="this is not valid C {{{",
            func_c_signature="int double_it(int x)",
            cpp_wrapper=_WRAPPER,
        )


def test_exebench_wrapper_return_stdout_and_stderr():
    wrapper = eb.Exebench_Wrapper(
        c_deps="int double_it(int x) { return x * 2; }\n",
        func_c_signature="int double_it(int x)",
        cpp_wrapper=_WRAPPER,
    )
    out, stdout, stderr = wrapper({"x": 5}, return_stdout_and_stderr=True)
    assert out == {"result": 10}


def test_exebench_wrapper_output_file_with_dotted_tmpdir(tmp_path, monkeypatch):
    tmpdir = tmp_path / "a.b"
    tmpdir.mkdir()
    monkeypatch.setattr(eb.tempfile, "tempdir", str(tmpdir))
    commands = []
    run_executable = eb._run_executable
    monkeypatch.setattr(eb, "_run_executable", lambda cmd: commands.append(cmd) or run_executable(cmd))
    wrapper = eb.Exebench_Wrapper(
        c_deps="int double_it(int x) { return x * 2; }\n",
        func_c_signature="int double_it(int x)",
        cpp_wrapper=_WRAPPER,
    )
    assert wrapper({"x": 1}) == {"result": 2}
    assert wrapper({"x": 2}) == {"result": 4}
    outputs = [cmd.split()[2] for cmd in commands]
    assert outputs[0] != outputs[1]
    assert all(os.path.dirname(out) == str(tmpdir) for out in outputs)


def test_exebench_wrapper_removes_its_executable(tmp_path, monkeypatch):
    monkeypatch.setattr(eb.tempfile, "tempdir", str(tmp_path))
    wrapper = eb.Exebench_Wrapper(
        c_deps="int double_it(int x) { return x * 2; }\n",
        func_c_signature="int double_it(int x)",
        cpp_wrapper=_WRAPPER,
    )
    assert wrapper({"x": 3}) == {"result": 6}
    del wrapper
    with pytest.raises(eb.CompileError):
        eb.Exebench_Wrapper(
            c_deps="this is not valid C {{{",
            func_c_signature="int double_it(int x)",
            cpp_wrapper=_WRAPPER,
        )
    assert list(tmp_path.iterdir()) == []
