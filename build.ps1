$ErrorActionPreference = 'Stop'
$finder = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path -LiteralPath $finder) {
    $vs = & $finder -latest -prerelease -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}
if (!$vs) { throw 'Visual Studio C++ x64 tools not found' }
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
Set-Location $PSScriptRoot
$tools = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
$cmake = "$tools\CMake\bin\cmake.exe"
# Reuse existing source downloads while keeping the builds independent.
$previous = Join-Path ([Environment]::GetFolderPath('Desktop')) 'CG-Lab4-Ready\CG-Lab4\build-ninja-x64\_deps'
$localSources = @()
foreach ($dep in @('glfw', 'vk-bootstrap', 'vulkanmemoryallocator', 'imgui')) {
    $src = Join-Path $previous "$dep-src"
    $marker = if ($dep -eq 'imgui') { 'imgui.cpp' } else { 'CMakeLists.txt' }
    if (!(Test-Path "build-ninja-x64\_deps\$dep-src\$marker") -and (Test-Path "$src\$marker")) {
        New-Item -ItemType Directory -Force -Path 'build-ninja-x64\_deps' | Out-Null
        $target = Join-Path $PSScriptRoot "build-ninja-x64\_deps\$dep-src"
        if (!(Test-Path $target)) {
            Copy-Item -LiteralPath $src -Destination $target -Recurse -Force
        }
    }
    $local = Join-Path $PSScriptRoot "build-ninja-x64\_deps\$dep-src"
    if (Test-Path "$local\$marker") {
        $localSources += "-DFETCHCONTENT_SOURCE_DIR_$($dep.ToUpperInvariant())=$local"
    }
}
& $cmake @localSources -S . -B build-ninja-x64 -G Ninja "-DCMAKE_MAKE_PROGRAM=$tools\Ninja\ninja.exe" -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $cmake --build build-ninja-x64 --target vulkan-starter-app
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& '.\build-ninja-x64\vulkan-starter-app.exe'
exit $LASTEXITCODE
