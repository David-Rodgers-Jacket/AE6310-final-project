@echo off
setlocal

set "PATH=C:\msys64\ucrt64\bin;C:\msys64\usr\bin;%PATH%"
set "CC=C:\msys64\ucrt64\bin\gcc.exe"
set "CXX=C:\msys64\ucrt64\bin\g++.exe"
set "FC=C:\msys64\ucrt64\bin\gfortran.exe"
set "CMAKE_GENERATOR=Ninja"
set "TEMP=C:\msys64\tmp\codex-amigo"
set "TMP=C:\msys64\tmp\codex-amigo"
set "PIP_BUILD_TRACKER=C:\msys64\tmp\codex-amigo\pip-build-tracker"

where gcc
where g++
where gfortran
where ninja

".\.venv\Scripts\python.exe" -m pip install -e external\amigo -v
