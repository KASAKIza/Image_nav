# Use the local Go2 image. "setup" initializes the extension and dependency volumes.
# No arguments opens the two-box demo. "gui" opens a browser on a free local port.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$runs = Join-Path $root 'runs'
# Docker cannot create nested volume mount points inside a read-only bind.
# Fresh clones and ZIP exports omit these ignored directories.
foreach ($directory in @($runs, (Join-Path $root '.deps'), (Join-Path $root '.torch_extensions'))) {
    if (-not (Test-Path -LiteralPath $directory -PathType Container)) {
        $null = New-Item -ItemType Directory -Force -Path $directory
    }
}
$work = '/workspace/go2_gs_image_nav'
$image = 'go2-gs-nav:local'
$mode = if ($args.Count) { $args[0] } else { '' }
$batch = @('sweep', 'verify', 'replay', 'physics', 'compare-long', 'test', 'gui-test', 'photos', 'matrix', 'validate')
$deps = "type=volume,source=go2-gs-nav_go2-deps,target=$work/.deps"
if ($mode -ne 'setup') { $deps += ',readonly' }
$options = @(
    'run', '--rm', '--init', '--pull=never', '--shm-size=2g',
    '--mount', "type=bind,source=$root,target=$work,readonly",
    '--mount', "type=bind,source=$runs,target=$work/runs",
    '--mount', $deps,
    '--mount', "type=volume,source=go2-gs-nav_go2-torch-ext,target=$work/.torch_extensions",
    '-e', 'MUJOCO_GL=osmesa', '-e', 'GS_NAV_PYTHON=/opt/venv/bin/python',
    '-e', 'GS_NAV_CUDA_HOME=/opt/cuda'
)
if ($mode -notin @('sweep', 'verify', 'replay', 'physics', 'test') -and
    -not ($mode -eq 'validate' -and $args -contains '--review')) {
    $options += @('--gpus', 'all')
}
if ($env:TORCH_CUDA_ARCH_LIST) {
    $options += @('-e', 'TORCH_CUDA_ARCH_LIST')
}
if ($mode -eq 'setup') {
    $options += @('--entrypoint', '/bin/bash', $image, 'scripts/prepare_docker.sh')
    & docker @options
    exit $LASTEXITCODE
} elseif ($mode -eq 'gui') {
    # A second double click returns to this checkout's editor. Leave existing
    # simulations (including the regular viewer on port 6080) undisturbed.
    $sources = @(Get-ChildItem -LiteralPath $root, (Join-Path $root 'gsnav') -File -Filter '*.py')
    $sources += @(Get-ChildItem -LiteralPath (Join-Path $root 'config') -File -Recurse -Filter '*.json')
    $hashes = ($sources | Sort-Object FullName | Get-FileHash -Algorithm SHA256).Hash -join ''
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $version = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::ASCII.GetBytes($hashes))).Replace('-', '')
    } finally {
        $sha.Dispose()
    }
    $label = "go2.layout.launcher=$root-$version"
    $id = & docker ps --filter "label=$label" --format '{{.ID}}' | Select-Object -First 1
    if ($LASTEXITCODE -ne 0) { throw 'Cannot connect to Docker Desktop.' }
    if (!$id) {
        $options += @('--detach', '--publish', '127.0.0.1::6080', '--label', $label,
                      $image, '--layout', 'config/layouts/corridor_slalom.json')
        $id = & docker @options
        if ($LASTEXITCODE -ne 0) { throw 'Could not start the Go2 simulator.' }
    }
    $address = & docker port $id 6080/tcp
    if ($LASTEXITCODE -ne 0 -or $address -notmatch '^127\.0\.0\.1:\d+$') {
        throw 'No loopback-only display was found for the Go2 simulator.'
    }
    $url = "http://$address/"
    Write-Host "Go2 is starting at $url"
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        $ready = $false
        try {
            $page = Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 2 -MaximumRedirection 0
            $ready = $page.Content -match 'vnc\.html'
        } catch {
            # websockify starts after the container's virtual display.
        }
        if ($ready) {
            Start-Process -FilePath $url
            exit 0
        }
        Start-Sleep -Milliseconds 500
    }
    throw "The simulator display did not become ready. Check Docker Desktop and $url"
} elseif ($mode -in @('layouts', 'check') -or $mode -in $batch -or $args -contains '--headless') {
    $options += @('--network', 'none', '--entrypoint', '/bin/bash', $image)
    if ($mode -in @('layouts', 'check')) {
        $options += @('scripts/python.sh', '-m', 'go2_gs_image_nav.gsnav.cli')
    } elseif ($mode -in $batch) {
        $tail = @($args | Select-Object -Skip 1)
        switch ($mode) {
            'sweep'        { $options += @('scripts/python.sh', 'scripts/check_layout_sweep.py') }
            'verify'       { $options += @('scripts/python.sh', 'scripts/verify_navigation.py') }
            'replay'       { $options += @('scripts/python.sh', 'scripts/export_replay.py') }
            'physics'      { $options += @('scripts/python.sh', 'scripts/replay_physics.py') }
            'compare-long' { $options += 'scripts/compare_long_navigation.sh' }
            'validate'     { $options += @('scripts/python.sh', 'scripts/validate_scenarios.py') }
            'photos'       { $options += @('scripts/python.sh', 'scripts/check_course_photos.py') }
            'matrix'       { $options += @('scripts/python.sh', '-m', 'go2_gs_image_nav.tests.strategy_matrix') }
            'gui-test'     { $options += 'scripts/test_desktop.sh' }
            'test'         { $options += @('scripts/python.sh', '-m', 'unittest', 'discover', '-s', 'tests', '-v') }
        }
        & docker @options @tail
        exit $LASTEXITCODE
    } else {
        $options += 'scripts/run_go2_sim.sh'
    }
} else {
    $options += @('--publish', '127.0.0.1:6080:6080', $image)
    if (!$args.Count) {
        $options += @('--layout', 'config/layouts/corridor_slalom.json')
    }
}
& docker @options @args
exit $LASTEXITCODE
