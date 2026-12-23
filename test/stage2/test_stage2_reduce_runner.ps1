# Replay saved logs or CSV rows against the actual A/B runner's validation blocks.
param(
    [Parameter(Mandatory)][ValidateSet('device_gleaf','fold_device','root_fold','resident_checks')][string]$Scenario,
    [Parameter(Mandatory, ParameterSetName='Csv')][string]$Results,
    [Parameter(Mandatory, ParameterSetName='Logs')][string]$BaselineLog,
    [Parameter(Mandatory, ParameterSetName='Logs')][string]$CandidateLog
)
$ErrorActionPreference = 'Stop'
if (($Scenario -eq 'device_gleaf') -ne ($PSCmdlet.ParameterSetName -eq 'Logs')) {
    throw 'Use -BaselineLog and -CandidateLog for device_gleaf, -Results for the other targets.'
}

# Extract complete sibling if statements. The resident guard also covers other targets.
$source = (Resolve-Path -LiteralPath "$PSScriptRoot/../../tools/bench/bench_stage2_reduce_ab.ps1").Path
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($source, [ref]$null, [ref]$errors)
if ($errors) { throw "Cannot parse $source - $errors" }
$common = @($ast.FindAll({param($node)
    $node -is [System.Management.Automation.Language.IfStatementAst] -and
    $node.Extent.Text.Contains('A/B results or coefficient count changed')
}, $true))
if ($common.Count -ne 1) { throw 'Expected one common A/B guard' }
function Get-RunnerGuard([string]$message) {
    $found = @($common[0].Parent.Statements | Where-Object {
        $_ -is [System.Management.Automation.Language.IfStatementAst] -and $_.Extent.Text.Contains($message)
    })
    if ($found.Count -ne 1) { throw "Expected one runner guard for '$message'" }
    $found[0].Extent.Text
}

function Read-LeafLog($path) {
    $text = Get-Content -LiteralPath $path -Raw
    $patterns = @{
        coeffs='s4_multiply_stats:.*?coeffs_reduced=(\d+)'
        oracle_samples='s4_oracle_stats:.*? samples=(\d+)'
        oracle_jobs='s4_oracle_stats:.*? selected=(\d+)'
        oracle_signature='s4_oracle_stats:.*? signature=(\S+)'
        carry_deferred='real_batched_carrydefer:.*?chunks_deferred=(\d+)'
        carry_slices='real_batched_carrydefer:.*?deferred_slices=(\d+)'
        h2d_gib='real_batched_rawupload:.*?volume=([0-9.]+)'
        d2h_gib='real_batched_coeffback:.*?volume=([0-9.]+)'
        device_leaf_device_leaf_words='(?m)^device_gleaf:.*?device_leaf_words=(\d+)'
    }
    foreach ($key in 'factors','hit_primes','hits','raw_async','out_async','pack_launches') {
        $patterns[$key] = "(?:^| )$key=(\S*)"
    }
    $values = @{}
    foreach ($key in $patterns.Keys) {
        $match = [regex]::Match($text, $patterns[$key])
        if (-not $match.Success) { throw "Missing $key in $path" }
        $values[$key] = $match.Groups[1].Value
        if ($key -notin $strings) { $values[$key] = [double]$values[$key] }
    }
    [pscustomobject]$values
}

$strings = @('oracle_signature','factors','hit_primes')
$guards = @($common[0].Extent.Text)
$changes = @('none','h2d_gib','d2h_gib','coeffs','oracle_signature')
if ($Scenario -ne 'resident_checks') { $changes += 'raw_async','legacy_target' }
if ($Results) {
    $data = @(Import-Csv -LiteralPath $Results)
    $rows = @($data[0])
    $candidate = $data[1]
    $changes += 'ntt_launches','ntt_pairs'
}
if ($Scenario -in 'root_fold','resident_checks') {
    $NHex = '7'+('f'*1105)
    $rootLine = 'digest_kind=mixsum_xor_v1'
    $strings += 'groot_root_hash','leaf_hash','root_fold_digest_sum','root_fold_digest_xor'
    $guards += Get-RunnerGuard 'A/B output changed'
    $changes += 'leaf_hash','root_fold_trees','root_fold_words','root_fold_digest_words','root_fold_digest_sum',
                'root_fold_digest_xor','root_fold_hash_complete','fold_device_h2d_bytes','fold_device_d2h_bytes'
}
switch ($Scenario) {
    'device_gleaf' {
        $guards += Get-RunnerGuard 'Device leaf raw H2D delta disagrees'
        $rows = @((Read-LeafLog $BaselineLog))
        $candidate = Read-LeafLog $CandidateLog
    }
    'fold_device' {
        if ($rows[0].mode -ne 'host_fold' -or $candidate.mode -ne 'device_fold') { throw 'Expected host/device evidence' }
        $guards += Get-RunnerGuard 'Device fold transfer delta disagrees'
        $guards += Get-RunnerGuard 'Output/readback accounting disagrees'
        $changes += 'flat_calls','flat_zero_bytes','fold_device_avoided_h2d_bytes','fold_device_avoided_d2h_bytes','final_copied_words'
    }
    'root_fold' {
        $mode = 'device_root'
        if ($rows[0].mode -ne 'host_root' -or $candidate.mode -ne $mode) { throw 'Expected host/device root evidence' }
        $guards += Get-RunnerGuard 'Root-fold checksum/workload/transfer delta disagrees'
        $changes += 'omitted_fnv','root_fold_avoided_h2d_bytes','root_fold_avoided_d2h_bytes','fold_device_avoided_h2d_bytes'
    }
    'resident_checks' {
        $candidate = $data[3]
        if ($data.Count -ne 8 -or $rows[0].mode -ne 'blocking' -or $candidate.mode -ne 'checks_both') {
            throw 'Mirrored matrix evidence missing'
        }
        $guards += Get-RunnerGuard 'Resident checks workload/traffic changed'
        $guards += Get-RunnerGuard 'oracle validation failed'
        $guards += Get-RunnerGuard 'carry/staging validation failed'
        $changes += 'root_fold_requested','oracle_async','oracle_samples','oracle_selected','oracle_compared',
                    'oracle_queued','oracle_pending','oracle_fallbacks','carry_checked','carry_finishes','carry_group'
    }
}
if ($Results) {
    foreach ($record in $rows[0],$candidate) {
        foreach ($field in @($record.PSObject.Properties)) {
            if ($field.Name -notin $strings -and $field.Value -match '^\d+(?:\.\d+)?$') {
                $record.($field.Name) = [double]$field.Value
            }
        }
    }
}

if ($Scenario -eq 'resident_checks') {
    $text = Get-Content -LiteralPath $candidate.log -Raw
    $line = [regex]::Match($text,'(?m)^s4_oracle_stats:.*').Value
    $baseOracle = @{}
    foreach ($field in 'async','selected','queued','compared','samples','pending','ring_waits','fallbacks','signature',
                       't_wait','t_copy_host','t_gmp','host_total','pack','t_num','t_mod') {
        $baseOracle[$field] = [regex]::Match($line,"(?:^| )$field=([^\s]+)").Groups[1].Value
    }
    $carryLine = [regex]::Match($text,'(?m)^real_batched_carrydefer:.*').Value
    $carryPattern = 'chunks_deferred=(\d+) finishes=(\d+) deferred_slices=(\d+) batch_enabled=(\d+) checked_chunks=(\d+) max_group=(\d+)'
    $checked = [regex]::Match("$($candidate.oracle_samples)",'(\d+)')
    $upload = $transfers = $rawVolume = $backVolume = $carryTime = $carryLedger = [regex]::Match('0 0 0','(\d+) (\d+) (\d+)')
    $oracleAsync = $oraclePack = $carryBatch = '1'
}

$guard = [scriptblock]::Create($guards -join [Environment]::NewLine)
$log = "saved $Scenario candidate"
$previous = $env:NTT_GROOT_TO_FOLD
try {
    if ($Scenario -eq 'root_fold') { $env:NTT_GROOT_TO_FOLD = '1' }
    foreach ($change in $changes) {
        $Target = $Scenario
        $row = $candidate.PSObject.Copy()
        if ($Scenario -eq 'resident_checks') {
            $oracle = $baseOracle.Clone()
            $cl = $carryLine
        }
        if ($change -eq 'legacy_target') { $Target = 'small_prime' }
        elseif ($change -eq 'omitted_fnv') { $row.groot_root_hash = '0000000000000001' }
        elseif ($change -in $strings) { $row.$change = 'corrupt' }
        elseif ($change -like 'oracle_*') {
            $field = $change.Substring(7)
            $oracle[$field] = ([UInt64]$oracle[$field]+1).ToString()
        }
        elseif ($change -eq 'carry_checked') { $cl = $cl -replace 'checked_chunks=\d+', 'checked_chunks=1' }
        elseif ($change -eq 'carry_finishes') { $cl = $cl -replace 'finishes=\d+', 'finishes=0' }
        elseif ($change -eq 'carry_group') { $cl = $cl -replace 'max_group=\d+', 'max_group=1' }
        elseif ($change -ne 'none') { $row.$change = [double]$row.$change+1 }
        if ($Scenario -eq 'resident_checks') { $carry = [regex]::Match($cl, $carryPattern) }
        $shouldReject = $change -notin 'none','omitted_fnv'
        try { & $guard } catch {
            if (-not $shouldReject -or -not $_.Exception.WasThrownFromThrowStatement) { throw }
            $shouldReject = $false
        }
        if ($shouldReject) { throw "$Scenario runner accepted $change" }
        Write-Output "PASS $Scenario runner $change"
    }
    Write-Output "passed: $($changes.Count) failed: 0"
} finally {
    if ($Scenario -eq 'root_fold') { $env:NTT_GROOT_TO_FOLD = $previous }
}
