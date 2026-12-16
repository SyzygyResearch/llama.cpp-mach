# Exercise the baseline CPU module even on a runner with AVX2.
$ErrorActionPreference = "Stop"
$bin = "build/bin/Release"
$test = New-Item -ItemType Directory -Path "$env:RUNNER_TEMP/mach1-cpu-x64"
Copy-Item "$bin/*.dll" -Exclude "ggml-cpu-*.dll" -Destination $test
Copy-Item "$bin/ggml-cpu-x64.dll", "$bin/llama-server.exe", "$bin/test-backend-ops.exe" -Destination $test

Push-Location $test
try {
    .\llama-server.exe --list-devices
    if ($LASTEXITCODE -ne 0) { throw "llama-server failed to start" }

    .\test-backend-ops.exe test -b CPU -o TRELLIS_GET_ROWS
    if ($LASTEXITCODE -ne 0) { throw "Baseline x64 CPU test failed" }
} finally {
    Pop-Location
}
