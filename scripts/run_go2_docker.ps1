# Run the already-built go2-gs-nav:local image from the docker branch.
# No arguments opens the two-box demo. "gui" opens a browser on a free local port.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$runs = Join-Path $root 'runs'
$null = New-Item -ItemType Directory -Force -Path $runs
$work = '/workspace/go2_gs_image_nav'
$image = 'go2-gs-nav:local'
$options = @(
    'run', '--rm', '--init', '--pull=never', '--gpus', 'all', '--shm-size=2g',
    '--mount', "type=bind,source=$root,target=$work,readonly",
    '--mount', "type=bind,source=$runs,target=$work/runs",
    '--mount', "type=volume,source=go2-gs-nav_go2-deps,target=$work/.deps,readonly",
    '--mount', "type=volume,source=go2-gs-nav_go2-torch-ext,target=$work/.torch_extensions",
    '-e', 'MUJOCO_GL=osmesa', '-e', 'GS_NAV_PYTHON=/opt/venv/bin/python',
    '-e', 'GS_NAV_CUDA_HOME=/opt/cuda'
)
if ($env:TORCH_CUDA_ARCH_LIST) {
    $options += @('-e', 'TORCH_CUDA_ARCH_LIST')
}
if ($args[0] -eq 'gui') {
    # A second double click returns to this checkout's editor. Leave existing
    # simulations (including the regular viewer on port 6080) undisturbed.
    $label = "go2.layout.launcher=$root"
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
} elseif ($args[0] -eq 'layouts' -or $args -contains '--headless') {
    $options += @('--network', 'none', '--entrypoint', '/bin/bash', $image)
    if ($args[0] -eq 'layouts') {
        $options += @('scripts/python.sh', '-m', 'go2_gs_image_nav.gsnav.cli')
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
