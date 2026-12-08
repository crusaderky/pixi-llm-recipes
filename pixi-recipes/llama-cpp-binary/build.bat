@echo off
setlocal

:: Installs pre-built llama.cpp release binaries (Windows; Linux is build.sh).
:: VERSION, FORK, ASSET_PREFIX and BACKEND come from recipe.yaml.
::
:: Executables and DLLs go together into %PREFIX%\bin: executables find their
:: DLLs in their own directory, and GGML_BACKEND_DL scans it for ggml-*.dll.

if "%BACKEND%"=="cpu" (
    set "ARCHIVE_POSTFIX=win-cpu-x64.zip"
) else if "%BACKEND%"=="vulkan" (
    set "ARCHIVE_POSTFIX=win-vulkan-x64.zip"
) else (
    echo Invalid backend=%BACKEND%
    exit /b 1
)

set "ARCHIVE_URL=https://github.com/%FORK%/releases/download/%VERSION%/%ASSET_PREFIX%-%VERSION%-bin-%ARCHIVE_POSTFIX%"
echo Downloading %ARCHIVE_URL%...
:: Release-asset downloads are intermittently 404 on GitHub; retry.
curl -sL --retry 5 --retry-delay 5 --retry-all-errors "%ARCHIVE_URL%" -o archive.zip || exit /b 1
:: The bare `tar` on the build PATH is Git-for-Windows GNU tar, which cannot
:: read zip; System32 bsdtar can.
"%SystemRoot%\System32\tar.exe" -xf archive.zip || exit /b 1
del archive.zip

:: The Windows release archives ship no LICENSE file; fetch it for the
:: recipe's license_file entry.
curl -sL --retry 5 --retry-delay 5 --retry-all-errors "https://raw.githubusercontent.com/%FORK%/%VERSION%/LICENSE" -o LICENSE || exit /b 1

if not exist "%PREFIX%\bin" mkdir "%PREFIX%\bin"
copy /y *.exe "%PREFIX%\bin" || exit /b 1
copy /y *.dll "%PREFIX%\bin" || exit /b 1
