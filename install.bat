@echo off
rem Install everything the pipeline needs into .venv of this folder: double-click this file.
rem Safe to run again: finished steps are skipped or quick. Needs an NVIDIA driver, and Node.js
rem for the 3D viewer. Python 3.12, Visual Studio 2022 Build Tools (C++) and CUDA Toolkit 12.8:
rem when one is missing this offers to install it (1) or shows its download link (2).
rem README.fi.md lists the download links.
setlocal
cd /d "%~dp0"
set "SAM3_COMMIT=5f8e0647a147089f350f6b0feb03985f31cac94f"
rem 3.12.10 is the last 3.12 with a Windows installer; SHA256 of python-3.12.10-amd64.exe
rem (its MD5 matches python.org's release page, signed by the Python Software Foundation)
set "PYSETUP_URL=https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
set "PYSETUP_SHA256=67b5635e80ea51072b87941312d00ec8927c4db9ba18938f7ad2d27b328b95fb"
rem CUDA 12.8.1 network installer: it downloads only the packages named on its command line.
rem SHA256 of cuda_12.8.1_windows_network.exe (its MD5 matches NVIDIA's md5sum.txt, signed by NVIDIA)
set "CUDASETUP_URL=https://developer.download.nvidia.com/compute/cuda/12.8.1/network_installers/cuda_12.8.1_windows_network.exe"
set "CUDASETUP_SHA256=779bee8ff557255c1cf5f36e0230f081675b9bb41e44be38839920cd5209bdeb"
rem What the gsplat build uses of CUDA: the compiler, the runtime, the CCCL headers (thrust, cub)
rem and NVTX. No display driver.
set "CUDA_PACKAGES=nvcc_12.8 cudart_12.8 thrust_12.8 nvtx_12.8"
rem Visual Studio 2022 Build Tools bootstrapper (changes with each VS update: checked by its signature)
set "VSSETUP_URL=https://aka.ms/vs/17/release/vs_BuildTools.exe"
rem Node.js LTS as a zip (no installation), unpacked to tools\node when no Node.js is installed;
rem SHA256 from nodejs.org's SHASUMS256.txt
set "NODE_VERSION=v24.22.2"
set "NODE_URL=https://nodejs.org/dist/v24.22.2/node-v24.22.2-win-x64.zip"
set "NODE_SHA256=ca1bff5d8ead13c9f2ea404a176db46bd430704d5b5113734049fa365e7799e2"
set "PY=.venv\Scripts\python.exe"
echo === Splat segmentation: installation ===
echo Folder: %CD%
echo.
rem Opened inside the ZIP, Windows runs this from a temporary copy that it deletes later
if not "%CD:\AppData\Local\Temp\=%"=="%CD%" goto in_temp

echo [1/7] Checking the required programs
nvidia-smi -L >nul 2>&1
if errorlevel 1 goto no_gpu
call :find_python
if defined BASEPY goto python_ok
echo   Python 3.12 is not installed. Choose:
echo     1 = install Python 3.12.10 now: download 27 MB from python.org and install it for
echo         this Windows user (no administrator rights needed), then continue
echo     2 = install it yourself: shows the download link, then stops
call :ask12
if not "%ANS%"=="1" goto no_python
set "PYSETUP=%TEMP%\python-3.12.10-amd64.exe"
echo   Downloading %PYSETUP_URL%
curl -L --fail -o "%PYSETUP%" "%PYSETUP_URL%"
if errorlevel 1 goto python_failed
certutil -hashfile "%PYSETUP%" SHA256 | findstr /i /x "%PYSETUP_SHA256%" >nul
if errorlevel 1 goto python_bad_file
echo   Installing Python 3.12.10 (a progress window opens, about a minute)
rem /passive: progress bar, no questions. No py launcher (Include_launcher=0): it could take
rem over the py command of a newer Python install manager; this script finds Python by itself.
start "" /wait "%PYSETUP%" /passive InstallAllUsers=0 Include_launcher=0 PrependPath=0 Include_test=0
if errorlevel 1 goto python_failed
del "%PYSETUP%"
call :find_python
if not defined BASEPY goto python_failed
:python_ok
echo   Python 3.12: %BASEPY%
rem vsenv.bat finds CUDA 12.8 and Visual Studio 2022; exit 2 = no CUDA, 3 = no Visual Studio.
rem Each install is offered once; after it vsenv.bat checks again.
set "CUDA_OFFERED="
set "VS_OFFERED="
:check_tools
call scripts\vsenv.bat echo   build tools found
set "RC=%errorlevel%"
if "%RC%"=="0" goto tools_ok
if "%RC%"=="3" if not defined VS_OFFERED goto offer_vs
if "%RC%"=="2" if not defined CUDA_OFFERED goto offer_cuda
goto failed

:offer_vs
set "VS_OFFERED=1"
echo.
echo   Visual Studio 2022 Build Tools are needed to compile gsplat. Choose:
echo     1 = install them now with Microsoft's installer: "Desktop development with C++" and
echo         its recommended parts. Windows asks for administrator rights; it installs for all
echo         users on drive C: (several GB) and shows its own progress window. It can take long.
echo     2 = install them yourself from the link above, then run install.bat again
call :ask12
if not "%ANS%"=="1" goto stop
set "VSSETUP=%TEMP%\vs_BuildTools.exe"
echo   Downloading %VSSETUP_URL%
curl -L --fail -o "%VSSETUP%" "%VSSETUP_URL%"
if errorlevel 1 goto vs_failed
set "SIGFILE=%VSSETUP%"
set "SIGNER=Microsoft Corporation"
call :check_signer
if errorlevel 1 goto vs_bad_file
echo   Installing Visual Studio 2022 Build Tools (answer Windows' question, then wait for the
echo   Visual Studio Installer window to finish)
start "" /wait "%VSSETUP%" --passive --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended
set "RC=%errorlevel%"
del "%VSSETUP%" 2>nul
echo   Visual Studio Installer finished (code %RC%)
rem 3010 and 1641: installed, but Windows must restart before the tools can be used
if "%RC%"=="3010" goto restart_needed
if "%RC%"=="1641" goto restart_needed
goto check_tools

:offer_cuda
set "CUDA_OFFERED=1"
echo.
echo   CUDA Toolkit 12.8 is needed to compile gsplat. Choose:
echo     1 = install it now with NVIDIA's installer, only the parts gsplat needs (compiler,
echo         runtime, headers; no display driver). Windows asks for administrator rights; it
echo         installs for all users in C:\Program Files and shows no window while it works.
echo         Another CUDA version on this PC stays, but CUDA_PATH will point to 12.8.
echo     2 = install it yourself from the link above, then run install.bat again
call :ask12
if not "%ANS%"=="1" goto stop
set "CUDASETUP=%TEMP%\cuda_12.8.1_windows_network.exe"
echo   Downloading %CUDASETUP_URL%
curl -L --fail -o "%CUDASETUP%" "%CUDASETUP_URL%"
if errorlevel 1 goto cuda_failed
certutil -hashfile "%CUDASETUP%" SHA256 | findstr /i /x "%CUDASETUP_SHA256%" >nul
if errorlevel 1 goto cuda_bad_file
echo   Installing CUDA Toolkit 12.8: answer Windows' question, then wait. The installer downloads
echo   its parts and shows nothing until it is done (several minutes).
start "" /wait "%CUDASETUP%" -s -n %CUDA_PACKAGES%
set "RC=%errorlevel%"
del "%CUDASETUP%" 2>nul
echo   CUDA installer finished (code %RC%)
goto check_tools

:tools_ok
rem Node.js (splat-transform makes the 3D viewer's files): the copy in tools\node made by an
rem earlier run, else an installed Node.js, else offer a copy in tools\node (no installation)
set "NO_NODE="
if exist "tools\node\node.exe" goto node_portable
where npm >nul 2>&1
if not errorlevel 1 goto node_ok
echo.
echo   Node.js is not installed. The 3D viewer needs it (segmentation works without). Choose:
echo     1 = download Node.js %NODE_VERSION% (36 MB from nodejs.org) into this folder
echo         (tools\node): nothing is installed in Windows, no administrator rights needed
echo     2 = skip: install Node.js LTS yourself from https://nodejs.org/ and run install.bat again
call :ask12
if not "%ANS%"=="1" goto node_skip
set "NODEZIP=%TEMP%\node-%NODE_VERSION%-win-x64.zip"
echo   Downloading %NODE_URL%
curl -L --fail -o "%NODEZIP%" "%NODE_URL%"
if errorlevel 1 goto node_failed
certutil -hashfile "%NODEZIP%" SHA256 | findstr /i /x "%NODE_SHA256%" >nul
if errorlevel 1 goto node_bad_file
tar -xf "%NODEZIP%" -C tools
if errorlevel 1 goto node_failed
ren "tools\node-%NODE_VERSION%-win-x64" node
if errorlevel 1 goto node_failed
del "%NODEZIP%"
:node_portable
set "PATH=%CD%\tools\node;%PATH%"
echo   Node.js: %CD%\tools\node
goto node_ok
:node_bad_file
echo   ERROR: the downloaded file is not the expected Node.js (checksum differs).
:node_failed
del "%NODEZIP%" 2>nul
echo   Node.js could not be downloaded: install Node.js LTS from https://nodejs.org/ and run
echo   install.bat again. The rest of the installation continues.
:node_skip
set "NO_NODE=1"
:node_ok
echo.

echo [2/7] Python environment (.venv)
if exist "%PY%" goto venv_done
"%BASEPY%" -m venv .venv
if errorlevel 1 goto failed
:venv_done
"%PY%" -m pip install --disable-pip-version-check -q --upgrade pip
echo.

echo [3/7] PyTorch (about 3 GB the first time) and the other packages
"%PY%" -m pip install --disable-pip-version-check torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed
"%PY%" -m pip install --disable-pip-version-check numpy==1.26.4 scipy==1.15.3 opencv-python==4.11.0.86 pillow pycolmap pyyaml tqdm ninja
if errorlevel 1 goto failed
set BUILD_NO_CUDA=1
"%PY%" -m pip install --disable-pip-version-check gsplat==1.5.3
if errorlevel 1 goto failed
set "BUILD_NO_CUDA="
echo.

echo [4/7] SAM 3 code (github.com/facebookresearch/sam3)
if exist "third_party\sam3\pyproject.toml" goto sam3_have
if not exist third_party mkdir third_party
curl -L --fail -o third_party\sam3.zip https://github.com/facebookresearch/sam3/archive/%SAM3_COMMIT%.zip
if errorlevel 1 goto failed
tar -xf third_party\sam3.zip -C third_party
if errorlevel 1 goto failed
ren "third_party\sam3-%SAM3_COMMIT%" sam3
if errorlevel 1 goto failed
del third_party\sam3.zip
:sam3_have
rem triton (used by SAM 3) is Linux-only on PyPI: on Windows its community port triton-windows
"%PY%" -m pip install --disable-pip-version-check -e third_party\sam3 einops psutil pycocotools hydra-core omegaconf "triton-windows>=3.8,<3.9"
if errorlevel 1 goto failed
echo.

echo [5/7] gsplat for this GPU (compiled once, a few minutes)
"%PY%" scripts\patch_gsplat_windows.py
if errorlevel 1 goto failed
"%PY%" -c "import os; from torch.utils.cpp_extension import _get_build_directory as d; raise SystemExit(0 if os.path.exists(os.path.join(d('gsplat_cuda', False), 'gsplat_cuda.pyd')) else 1)"
if not errorlevel 1 goto gsplat_done
call scripts\vsenv.bat "%PY%" scripts\build_gsplat.py
if errorlevel 1 goto failed
goto gsplat_built
:gsplat_done
echo   already compiled
:gsplat_built
echo.

echo [6/7] splat-transform for the 3D viewer (Node.js)
if defined NO_NODE goto node_missing
call npm install --prefix tools\splat-transform --no-fund --no-audit
if errorlevel 1 goto failed
goto node_done
:node_missing
echo   skipped: no Node.js (see the end)
:node_done
echo.

echo [7/7] Check
"%PY%" -c "import torch, sam3; from gsplat.cuda._backend import _C; assert _C is not None, 'gsplat did not load'; print('  PyTorch', torch.__version__, '/ GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 goto failed
if not exist models mkdir models
set "CKPT="
if exist "models\sam3.pt" set "CKPT=models\sam3.pt"
if exist "..\models\sam3.pt" set "CKPT=..\models\sam3.pt"
if defined CKPT echo   SAM 3 checkpoint: %CKPT%
if not defined CKPT echo   SAM 3 checkpoint: not in models\ (see below)

echo.
echo === Installation done ===
if defined CKPT if not defined NO_NODE goto all_ready
echo.
echo Still to do:
if defined CKPT goto todo_node
echo   - Download the SAM 3 model file sam3.pt (3.45 GB):
echo       1. open https://huggingface.co/facebook/sam3, sign in to Hugging Face and request
echo          access with the form (Meta approves requests by hand, it can take a while)
echo       2. when approved: tab "Files and versions", download sam3.pt
echo       3. copy it to %CD%\models\sam3.pt
echo          (or keep it elsewhere and choose it in the app: gear button, Settings)
:todo_node
if not defined NO_NODE goto todo_done
echo   - Node.js for the 3D viewer: run install.bat again and choose 1, or install
echo     Node.js LTS from https://nodejs.org/ and run install.bat again
:todo_done
echo.
:all_ready
echo Start the app with app\start.bat
pause
exit /b 0

:no_python
echo.
echo Install Python 3.12 with its installer (default options are fine), then run install.bat again:
echo %PYSETUP_URL%
echo (3.12.10 is the last 3.12 with a Windows installer; a newer Python may stay alongside it.)
goto stop
:python_bad_file
del "%PYSETUP%" 2>nul
echo ERROR: the downloaded file is not the expected Python installer (checksum differs).
goto no_python
:python_failed
echo ERROR: Python 3.12 could not be installed automatically.
goto no_python
:vs_bad_file
del "%VSSETUP%" 2>nul
echo ERROR: the downloaded file is not Microsoft's signed Visual Studio installer.
:vs_failed
echo ERROR: Visual Studio 2022 Build Tools could not be installed automatically. Install them
echo from https://aka.ms/vs/17/release/vs_BuildTools.exe (tick "Desktop development with C++")
echo and run install.bat again.
goto stop
:cuda_bad_file
del "%CUDASETUP%" 2>nul
echo ERROR: the downloaded file is not the expected CUDA installer (checksum differs).
:cuda_failed
echo ERROR: CUDA Toolkit 12.8 could not be installed automatically. Install it from
echo https://developer.nvidia.com/cuda-12-8-1-download-archive and run install.bat again.
goto stop
:restart_needed
echo.
echo Visual Studio is installed, but Windows must restart before it can be used.
echo Restart Windows, then run install.bat again (finished steps are skipped).
goto stop
:no_gpu
echo ERROR: no NVIDIA GPU or driver found (nvidia-smi does not answer). Install or update the
echo NVIDIA driver from https://www.nvidia.com/drivers and run install.bat again.
goto stop
:in_temp
echo ERROR: install.bat was opened inside the ZIP file, so Windows runs it from a temporary
echo copy that it deletes later. Extract the ZIP first (right-click it, Extract All...), then
echo run install.bat in the extracted folder.
goto stop
:failed
echo.
echo ERROR: the installation stopped at the step above. Read the messages, fix the cause and
echo run install.bat again (finished steps are skipped).
:stop
pause
exit /b 1

rem ANS = 1 or 2 from the keyboard; after five other answers (or no input) it stays empty = 2.
:ask12
set "TRIES=0"
:ask12_again
set /a TRIES+=1
set "ANS="
if %TRIES% gtr 5 exit /b 0
set /p "ANS=  1 or 2: "
if "%ANS%"=="1" exit /b 0
if "%ANS%"=="2" exit /b 0
goto ask12_again

rem errorlevel 0 when SIGFILE has a valid Authenticode signature of the organisation SIGNER
:check_signer
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s = Get-AuthenticodeSignature -LiteralPath $env:SIGFILE; if ($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notlike ('*O=' + $env:SIGNER + ',*')) { exit 1 }"
exit /b %errorlevel%

rem BASEPY = python.exe of a 64-bit Python 3.12, from the registry entries every Python installer
rem writes (PEP 514), else the default folders. Not via py: a Python install manager's py may
rem offer to download a missing version itself.
:find_python
set "BASEPY="
for %%k in (HKCU HKLM) do if not defined BASEPY for /f "skip=2 tokens=2,*" %%a in ('reg query "%%k\Software\Python\PythonCore\3.12\InstallPath" /v ExecutablePath 2^>nul') do set "BASEPY=%%b"
if defined BASEPY if not exist "%BASEPY%" set "BASEPY="
if not defined BASEPY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "BASEPY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined BASEPY if exist "%ProgramFiles%\Python312\python.exe" set "BASEPY=%ProgramFiles%\Python312\python.exe"
if not defined BASEPY exit /b 0
"%BASEPY%" -c "import sys, struct; raise SystemExit(0 if sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
if errorlevel 1 set "BASEPY="
exit /b 0
