param([string]$PixiEnvironment = "default")

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

# Use the full LLVM development archive: the installer omits libraries and
# llvm-config required to build the same cdaunt/OpenVAF source used on Linux.
$llvmVersion = "18.1.8"
$archiveName = "clang+llvm-$llvmVersion-x86_64-pc-windows-msvc.tar.xz"
$archive = Join-Path $env:RUNNER_TEMP $archiveName
$llvm = Join-Path $env:RUNNER_TEMP "openvaf-llvm-$llvmVersion"
Invoke-WebRequest -Uri "https://github.com/llvm/llvm-project/releases/download/llvmorg-$llvmVersion/$archiveName" -OutFile $archive
New-Item -ItemType Directory -Force -Path $llvm | Out-Null
& tar -xf $archive -C $llvm --strip-components=1
if ($LASTEXITCODE -ne 0) { throw "LLVM archive extraction failed" }

$env:LLVM_SYS_181_PREFIX = $llvm
$env:PATH = "$(Join-Path $llvm 'bin');$env:PATH"
& (Join-Path $llvm "bin/llvm-config.exe") --version
if ($LASTEXITCODE -ne 0) { throw "LLVM configuration check failed" }

# This Pixi task builds https://github.com/cdaunt/OpenVAF with feature llvm18.
# --force prevents a cached compiler from hiding a source/toolchain update.
& pixi run -e $PixiEnvironment install-openvaf --force --rev 89a1f798c0768f30743ef7e9bf6cca6eebd24307
if ($LASTEXITCODE -ne 0) { throw "Building the OpenVAF fork failed" }

Join-Path $llvm "bin" | Out-File -Append -Encoding utf8 $env:GITHUB_PATH
Join-Path $env:USERPROFILE ".cargo/bin" | Out-File -Append -Encoding utf8 $env:GITHUB_PATH
