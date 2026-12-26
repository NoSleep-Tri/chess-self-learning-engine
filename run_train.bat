@echo off
REM Khoi tao moi truong MSVC (cl.exe + INCLUDE) cho torch.compile, roi chay train.
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
python "%~dp0train_cycle.py" %*
