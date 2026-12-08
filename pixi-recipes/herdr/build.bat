@echo off
setlocal

:: Installs the pre-built herdr binary (Windows; Linux is build.sh).
:: VERSION_PREVIEW and SHA256_PREVIEW_WIN_64 come from recipe.yaml.

set "TARGET=windows-x86_64.zip"
set "URL=https://github.com/herdrdev/herdr/releases/download/%VERSION_PREVIEW%/herdr-%TARGET%"

echo Downloading %URL%...
curl -fsSL --retry 3 --connect-timeout 10 --max-time 120 "%URL%" -o herdr.zip || exit /b 1

echo Verifying sha256...
for /f "tokens=1" %%i in ('certutil -hashfile herdr.zip SHA256 ^| findstr /v "hash"') do set "ACTUAL=%%i"
if /i not "%ACTUAL%"=="%SHA256_PREVIEW_WIN_64%" (
    echo sha256 mismatch!
    echo expected: %SHA256_PREVIEW_WIN_64%
    echo actual:   %ACTUAL%
    exit /b 1
)

echo Extracting herdr.exe from herdr.zip...
:: The bare `tar` on the build PATH is Git-for-Windows GNU tar, which cannot read
:: zip; System32 bsdtar can.
"%SystemRoot%\System32\tar.exe" -xf herdr.zip herdr.exe || exit /b 1

if not exist "%PREFIX%\bin" mkdir "%PREFIX%\bin"
move /y herdr.exe "%PREFIX%\bin\herdr.exe" || exit /b 1

echo herdr installed to %PREFIX%\bin\herdr.exe
