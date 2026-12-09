@echo off
rem Run a command inside the Visual Studio 2022 x64 build environment with the CUDA 12.8 toolkit.
rem Needed once: gsplat JIT-compiles its CUDA kernels on first import (torch is cu128).
rem CUDA 13.x does not work here: nvcc 13.3 and MSVC mangle two long gsplat signatures
rem differently and the link fails.
rem
rem Found by itself: CUDA 12.8 (the installer's CUDA_PATH_V12_8, else the default folder), any
rem Visual Studio 2022 edition or the Build Tools with the C++ workload (vswhere), and the GPU
rem architecture (nvidia-smi). A CUDA_HOME or CUDA_PATH already set (often another CUDA version)
rem is ignored; set SEG_CUDA_HOME or TORCH_CUDA_ARCH_LIST before calling to override.
setlocal

set "CUDA_HOME=%SEG_CUDA_HOME%"
if not defined CUDA_HOME if defined CUDA_PATH_V12_8 set "CUDA_HOME=%CUDA_PATH_V12_8%"
if not defined CUDA_HOME set "CUDA_HOME=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
if not exist "%CUDA_HOME%\bin\nvcc.exe" goto no_cuda
set "CUDA_PATH=%CUDA_HOME%"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vs
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -version [17.0^,18.0^) -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto no_vs
if not exist "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" goto no_vs

if defined TORCH_CUDA_ARCH_LIST goto arch_done
for /f "usebackq delims=" %%c in (`nvidia-smi --query-gpu^=compute_cap --format^=csv^,noheader 2^>nul`) do set "TORCH_CUDA_ARCH_LIST=%%c"
if not defined TORCH_CUDA_ARCH_LIST goto no_gpu
:arch_done

set "PATH=%CUDA_HOME%\bin;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
set DISTUTILS_USE_SDK=1
echo build environment: CUDA %CUDA_HOME%, Visual Studio %VSDIR%, GPU architecture %TORCH_CUDA_ARCH_LIST%
%*
exit /b %errorlevel%

:no_cuda
echo ERROR: CUDA Toolkit 12.8 not found ("%CUDA_HOME%\bin\nvcc.exe").
echo Install it from https://developer.nvidia.com/cuda-12-8-1-download-archive
exit /b 2
:no_vs
echo ERROR: Visual Studio 2022 with the C++ workload ("Desktop development with C++") not found.
echo Install the Build Tools for Visual Studio 2022: https://aka.ms/vs/17/release/vs_BuildTools.exe
echo (tick "Desktop development with C++"). CUDA 12.8 does not work with Visual Studio 2026.
exit /b 3
:no_gpu
echo ERROR: no NVIDIA GPU found (nvidia-smi gave no compute capability). Update the NVIDIA driver.
exit /b 4
