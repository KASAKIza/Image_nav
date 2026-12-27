# Run the already-built go2-gs-nav:local image from the docker branch.
# No arguments opens the two-box demo. Pass simulation flags or "layouts ...".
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
if ($args[0] -eq 'layouts' -or $args -contains '--headless') {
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
