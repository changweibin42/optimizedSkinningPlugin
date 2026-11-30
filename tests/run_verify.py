# -*- coding: utf-8 -*-
r"""Maya 内启动器：用 UTF-8 读入 verify_local_in_maya.py 并执行。

中文 Windows 的 Maya 控制台默认用 GBK 解码，直接 exec(open(...)) 会报
UnicodeDecodeError。这个文件本身不含中文代码，可以安全粘贴。

用法（Maya 脚本编辑器，逐行粘贴）：

    TESTS = r"D:\optimizedSkinningPlugin\ocd-hinge-core-5179456\tests"
    import sys
    sys.path.insert(0, TESTS)
    exec(open(TESTS + r"\run_verify.py", encoding="utf-8").read())
    run_verify()

或一步到位：

    TESTS = r"D:\optimizedSkinningPlugin\ocd-hinge-core-5179456\tests"
    import sys, os
    sys.path.insert(0, TESTS)
    os.environ["REDLINE_TESTS_DIR"] = TESTS
    exec(open(TESTS + r"\run_verify.py", encoding="utf-8").read())
    run_verify()
"""
import os
import sys


def run_verify(tests_dir=None):
    """加载并运行 verify_local()。"""
    cand = tests_dir or os.environ.get("REDLINE_TESTS_DIR", "")
    if not cand:
        cand = os.path.dirname(os.path.abspath(__file__)) \
            if globals().get("__file__") else ""
    if cand and cand not in sys.path:
        sys.path.insert(0, cand)
    os.environ["REDLINE_TESTS_DIR"] = cand

    path = os.path.join(cand, "verify_local_in_maya.py")
    if not os.path.isfile(path):
        raise IOError("not found: %s" % path)
    with open(path, encoding="utf-8") as fh:
        source = fh.read()
    namespace = {"__name__": "redline_verify", "__file__": path}
    exec(compile(source, path, "exec"), namespace)
    namespace["verify_local"]()
    # keep the module so stop_verify() can reach its state
    globals()["_VERIFY_NS"] = namespace
    return namespace


def run_band(tests_dir=None):
    """Load and run the pure-centre band verification."""
    cand = tests_dir or os.environ.get("REDLINE_TESTS_DIR", "")
    if not cand:
        cand = os.path.dirname(os.path.abspath(__file__)) \
            if globals().get("__file__") else ""
    if cand and cand not in sys.path:
        sys.path.insert(0, cand)
    os.environ["REDLINE_TESTS_DIR"] = cand

    path = os.path.join(cand, "verify_band_in_maya.py")
    if not os.path.isfile(path):
        raise IOError("not found: %s" % path)
    with open(path, encoding="utf-8") as fh:
        source = fh.read()
    namespace = {"__name__": "band_verify", "__file__": path}
    exec(compile(source, path, "exec"), namespace)
    namespace["band_verify"]()
    globals()["_BAND_NS"] = namespace
    return namespace


def stop_band():
    """Stop the band verification's idle update."""
    ns = globals().get("_BAND_NS")
    if ns and "band_stop" in ns:
        try:
            ns["band_stop"]()
            return
        except Exception:
            pass
    stop_verify()


def stop_verify():
    """Stop the idle update. Prefers the module's own stop function."""
    ns = globals().get("_VERIFY_NS")
    if ns and "verify_local_stop" in ns:
        try:
            ns["verify_local_stop"]()
            return
        except Exception:
            pass
    import maya.cmds as cmds
    for job in cmds.scriptJob(listJobs=True) or []:
        if "verify_local" in job:
            try:
                cmds.scriptJob(kill=int(job.split(":")[0]), force=True)
            except Exception:
                pass
    print("stopped")
