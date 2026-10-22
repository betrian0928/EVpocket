param(
    [Parameter(Mandatory=$true)][string]$SourceRoot,
    [Parameter(Mandatory=$true)][string]$OutputRoot
)
$ErrorActionPreference = 'Stop'
$dagrStreams = [ordered]@{}
$dagrBundles = 'golden_block1','lut_layer1','block1_params','golden_deep','golden_head'
foreach ($dagrBundle in $dagrBundles) {
    $dagrSource = Join-Path $SourceRoot "app/src/androidTest/assets/$dagrBundle"
    $dagrManifest = Get-Content -LiteralPath (Join-Path $dagrSource 'manifest.json') -Raw | ConvertFrom-Json
    foreach ($dagrEntry in $dagrManifest.streams.PSObject.Properties) {
        $dagrName = $dagrEntry.Name
        $dagrAllowed = switch ($dagrBundle) {
            'golden_block1' { $dagrName -in 'W_spline','W_root' }
            'lut_layer1' { $dagrName -eq 'LUT_layer1' }
            'block1_params' { $dagrName -in 'LUT_conv2','R_conv2','W_skip_lin','BN1','BN2','BN_skip' }
            'golden_deep' { $dagrName -match '^W_backbone_layer[2-5]_conv_block[12]_conv_(weight|lin_weight)$' -or $dagrName -match '^P_backbone_layer[2-5]_conv_block[12]_norm_(module|skip_module)_(running_mean|running_var|weight|bias)$' }
            default { $dagrName -match '^(W_|P_)' }
        }
        if (-not $dagrAllowed) { continue }
        $dagrInput = Join-Path $dagrSource "$dagrName.bin"
        $dagrHash = (Get-FileHash -LiteralPath $dagrInput -Algorithm SHA256).Hash.ToLowerInvariant()
        if (-not $dagrHash.StartsWith($dagrEntry.Value.sha256_16)) { throw "Hash mismatch: $dagrBundle/$dagrName" }
        if ((Get-Item -LiteralPath $dagrInput).Length -ne $dagrEntry.Value.bytes) { throw "Size mismatch: $dagrName" }
        $dagrFolder = Join-Path $OutputRoot $dagrBundle
        New-Item -ItemType Directory -Force -Path $dagrFolder | Out-Null
        Copy-Item -LiteralPath $dagrInput -Destination (Join-Path $dagrFolder "$dagrName.bin")
        $dagrStreams["$dagrBundle/$dagrName"] = [ordered]@{ shape=$dagrEntry.Value.shape; dtype=$dagrEntry.Value.dtype; bytes=$dagrEntry.Value.bytes; sha256=$dagrHash }
    }
}
$dagrOut = [ordered]@{
    kind='dagr_s_50_parameters_only'
    checkpoint_sha256='1f9d0b7e408e2abd70aa014ab38073caa7a9019abf27d68240e24a3440678b17'
    streams=$dagrStreams
}
$dagrJson = $dagrOut | ConvertTo-Json -Depth 12
[IO.File]::WriteAllText((Join-Path $OutputRoot 'manifest.json'), $dagrJson, [Text.UTF8Encoding]::new($false))
Write-Output "Packaged $($dagrStreams.Count) frozen parameter/LUT streams; no golden activations."
