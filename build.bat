@echo off

REM D infront of the macro to mean define

set DebugCompilerFlags=-MTd -Od -DSLOW_BUILD=1 -DINTERNAL_BUILD=1
set ReleaseCompilerFlags=-MT -O2 -DSLOW_BUILD=0 -DINTERNAL_BUILD=0

REM -wd4101 for unused variables, c++17 is only for string_view now
set CommonCompilerFlags=-arch:AVX2 -Oi -GR- -fp:precise -nologo -Gm- -EHa- -W4 -WX -wd4101 -wd4505 -wd4201 -wd4100 -wd4189 -FC -Z7 -std:c++17
set CommonLinkerFlags=-opt:ref -incremental:NO user32.lib

IF NOT EXIST ..\build_gpt2 mkdir ..\build_gpt2
pushd ..\build_gpt2

REM optimization switches: -O2, -fp:fast(maybe dont do this)

cl %ReleaseCompilerFlags% %CommonCompilerFlags% -Fmwin32_main.map  "..\GPT2Inference\code\win32_main.cpp" /link %CommonLinkerFlags%
popd
