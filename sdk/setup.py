# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    def run(self):
        super().run()
        sdk_root = Path(__file__).resolve().parent
        src_lib = sdk_root / "lib"
        if src_lib.is_dir():
            dst_lib = Path(self.build_lib) / "pandora_cohere_transcribe" / "_lib"
            if dst_lib.exists():
                shutil.rmtree(dst_lib)
            shutil.copytree(src_lib, dst_lib)
            src_pnpu = sdk_root / "lib/pnpu"
            dst_pnpu = dst_lib / "pnpu"
            if src_pnpu.is_dir() and not dst_pnpu.is_dir():
                shutil.copytree(src_pnpu, dst_pnpu)


setup(cmdclass={"build_py": build_py})
