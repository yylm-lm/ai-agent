# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置：把 Agent Desk 打成一个可双击运行的 exe。

为什么不打成「一个文件」
------------------------
onefile 每次启动都要把几十 MB 解压到临时目录，冷启动 3-8 秒，
杀毒软件也更容易误报。onedir 解压一次、启动快，用户看到的是一个
文件夹 + `AgentDesk.exe`，发版时压成 zip 即可。

关键点
------
1. `web/` 必须作为**数据**打进去（datas），否则界面 404。
2. `evals/` 不打包：那是开发验证用的，不该进发行版。
3. 模型（`.models/`）、数据库、`venv/` 都不打包。
4. `server.py` 通过 `sys._MEIPASS` / exe 所在目录找 `web/`，
   两者都查一遍，源码运行和打包运行都能工作。
"""

import os
import sys

from PyInstaller.utils.hooks import collect_submodules

# spec 文件由 PyInstaller 以 exec 运行，**没有 `__file__`**；
# 项目根目录要用 spec 自带的 SPECPATH（实测 `__file__` 会直接 NameError）。
ROOT = os.path.abspath(SPECPATH)

datas = [
    (os.path.join(ROOT, "web"), "web"),
]

# 这些包靠动态导入，PyInstaller 静态分析容易漏。
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "langchain.agents.middleware",
    "langgraph.checkpoint.sqlite",
    "sqlite_vec",
    "fastembed",
    "onnxruntime",
    "httpx",
]
hiddenimports += collect_submodules("langchain.agents.middleware")

block_cipher = None

a = Analysis(
    [os.path.join(ROOT, "server.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # 明确排除开发期依赖，减小体积
    excludes=[
        "evals", "pytest", "matplotlib", "tkinter", "PyQt5", "PySide6",
        "torch", "transformers",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AgentDesk",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,          # 保留控制台：出错时用户能看到原因
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AgentDesk",
)
