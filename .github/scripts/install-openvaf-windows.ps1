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

# LLVM's official development archive names libxml2s.lib in --system-libs
# but omits it. Build the same libxml2 version used by LLVM's release script.
# Use the Git tag archive: the Autotools release tarball omits a CMake
# template required by the MSVC build (xmlwin32version.h.in).
$xmlArchive = Join-Path $env:RUNNER_TEMP "libxml2-v2.9.12.tar.gz"
Invoke-WebRequest -Uri "https://codeload.github.com/GNOME/libxml2/tar.gz/refs/tags/v2.9.12" -OutFile $xmlArchive
if ((Get-FileHash $xmlArchive -Algorithm SHA256).Hash -ne "8a4ddd706419c210b30b8978a51388937fd9362c34fc9a3d69e4fcc6f8055ee0") {
    throw "libxml2 source SHA-256 mismatch"
}
& tar -xf $xmlArchive -C $env:RUNNER_TEMP
if ($LASTEXITCODE -ne 0) { throw "libxml2 extraction failed" }
$xmlBuild = Join-Path $env:RUNNER_TEMP "openvaf-libxml-build"
$xmlOptions = @(
    "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=cl"
)
# Match LLVM 18.1.8's llvm/utils/release/build_llvm_release.bat.
$disabledFeatures = @(
    "C14N", "CATALOG", "DEBUG", "DOCB", "FTP", "HTML", "HTTP", "ICONV",
    "ICU", "ISO8859X", "LEGACY", "LZMA", "MEM_DEBUG", "MODULES",
    "PATTERN", "PROGRAMS", "PUSH", "PYTHON", "READER", "REGEXPS", "RUN_DEBUG",
    "SAX1", "SCHEMAS", "SCHEMATRON", "TESTS", "THREAD_ALLOC", "VALID", "WRITER",
    "XINCLUDE", "XPATH", "XPTR", "ZLIB"
)
$xmlOptions += $disabledFeatures | ForEach-Object { "-DLIBXML2_WITH_$_=OFF" }
$xmlOptions += "-DLIBXML2_WITH_THREADS=ON", "-DLIBXML2_WITH_TREE=ON", "-DLIBXML2_WITH_OUTPUT=ON"
& cmake -G Ninja -S (Join-Path $env:RUNNER_TEMP "libxml2-2.9.12") -B $xmlBuild @xmlOptions
if ($LASTEXITCODE -ne 0) { throw "libxml2 configuration failed" }
& cmake --build $xmlBuild --config Release
if ($LASTEXITCODE -ne 0) { throw "libxml2 build failed" }
$env:LIB = "$xmlBuild;$env:LIB"

# This Pixi task builds https://github.com/cdaunt/OpenVAF with feature llvm18.
# --force prevents a cached compiler from hiding a source/toolchain update.
& pixi run -e $PixiEnvironment install-openvaf --force --rev 89a1f798c0768f30743ef7e9bf6cca6eebd24307
if ($LASTEXITCODE -ne 0) { throw "Building the OpenVAF fork failed" }

Join-Path $llvm "bin" | Out-File -Append -Encoding utf8 $env:GITHUB_PATH
Join-Path $env:USERPROFILE ".cargo/bin" | Out-File -Append -Encoding utf8 $env:GITHUB_PATH
