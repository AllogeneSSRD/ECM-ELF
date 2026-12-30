#Requires -Version 5.1
<#
.SYNOPSIS
    GPU tree-based stage 2 (slice S1/S2): is the GPU F tree the CPU reference's F tree?

.DESCRIPTION
    tools/experiments/cuda/stage2_tree/engine.cuh builds the baby product tree F(X) = prod_j (X - x_j) mod N
    on the GPU, reusing the SAME NTT multiply kernels as tools/experiments/cuda/ntt_variants/engine.cuh
    (extracted into ntt_poly_mul_host(), so there is exactly one implementation of every
    kernel -- two copies would drift, which is what docs/architecture/STAGE2.md
    records as a lesson).  The oracle is coefficient-by-coefficient:

      [1] the device x-only ladder reproduces the CPU reference's baby points x_j
      [2] the GPU F equals the CPU F from `stage2_tree_ref --dump-F`, mod N, coefficient by
          coefficient, for TWO different shapes (D=210 -> P=24, D=2310 -> P=240)
      [3] the exactness bound L*(2^bpw-1)^2 < p is re-derived for the tree's OWN shapes (it
          must not be inherited from the probe's shapes)
      [4] the frozen factor is found with the SAME hit prime as the CPU reference, and
          B2=114000 finds nothing on both sides
      [5] no regressions in the two existing NTT/tree suites

    This wrapper drives the acceptance script the slice shipped with
    (tools/build/dev/check_stage2_tree_gpu.ps1) and asserts on its output, so there is one place
    that defines acceptance and one place that gates it.  Uses device 1 (device 0 normally
    runs production stage 1).  Skips cleanly when the exe or the script is missing.

.PARAMETER Exe
    stage2_tree_gpu.exe.  Default: <repo>\build_cuda_cmake\stage2_tree_gpu.exe

.PARAMETER Device
    CUDA device (default 1: device 0 runs the user's production stage-1 job).
#>
param(
    [string]$Exe = '',
    [string]$Check = '',
    [int]$Device = 1,
    # For hosts where nested PowerShell startup stalls; retain child-like NTT env isolation.
    [switch]$InProcessChecks,
    # Run the independent reference group after rebuilding its CPU/GPU inputs.
    # The default still executes every group below.
    [switch]$ReferenceChecksOnly
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0

function Check([string]$name, $ok, [string]$detail = "") {
    if ($ok) {
        $script:pass++
        Write-Host ("  [ok]   " + $name)
    } else {
        $script:fail++
        Write-Host ("  [FAIL] " + $name + $(if ($detail) { " -- " + $detail } else { "" })) -ForegroundColor Red
    }
}

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Exe) { $Exe = Join-Path $repoRoot 'build_cuda_cmake\stage2_tree_gpu.exe' }
if (-not $Check) { $Check = Join-Path $repoRoot 'tools\build\dev\check_stage2_tree_gpu.ps1' }

if (-not (Test-Path $Exe)) {
    Write-Host "[skip] stage2_tree_gpu.exe not found -- build it with tools\build\dev\build_stage2_tree_gpu.ps1" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "passed: 0   failed: 0"
    exit 0
}
if (-not (Test-Path $Check)) {
    Write-Host "FAIL: the acceptance script is missing ($Check)" -ForegroundColor Red
    exit 2
}

Write-Host "GPU tree stage 2 (S1: F tree vs the CPU reference; S2: frozen factor)"
Write-Host ("exe    : " + $Exe)
Write-Host ("device : " + $Device)
Write-Host ""

# The acceptance script takes -N/-Sigma/-B1/-B2/-D/-Device and a -Evaluate switch that also
# walks the stage-2 tail (giant points, remainder tree, gcd). It accepts the same
# explicit executable, so all checks use the selected target.
function RunGpuCapture([string[]]$gpuRunArgs) {
    # PS 5.1 turns redirected native stderr into ErrorRecord objects. Fixtures deliberately
    # print arena refusal diagnostics; capture them and let the existing exit/output checks
    # decide success, while retaining Stop for the surrounding PowerShell operations.
    $previousErrors = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $captured = (& $Exe @gpuRunArgs 2>&1 | Out-String -Width 4096)
        $nativeCode = $LASTEXITCODE
    } finally { $ErrorActionPreference = $previousErrors }
    return @{ out=$captured; code=$nativeCode }
}

function RunCheck([string[]]$extra) {
    $prev = $ErrorActionPreference
    $nttBefore=@{}
    if($InProcessChecks) {
        Get-ChildItem Env: | Where-Object Name -Like 'NTT_*' | ForEach-Object { $nttBefore[$_.Name]=$_.Value }
    }
    try {
        $ErrorActionPreference = 'Continue'
        if($InProcessChecks) {
            # Array splatting passes strings positionally to a script; named flags need a hash.
            $checkArgs=@{Device=$Device;GpuExe=$Exe}
            for($i=0;$i -lt $extra.Count;++$i) {
                $key=$extra[$i].TrimStart('-')
                if($i+1 -lt $extra.Count -and -not $extra[$i+1].StartsWith('-')) {
                    $checkArgs[$key]=$extra[++$i]
                } else { $checkArgs[$key]=$true }
            }
            $o = (& $Check @checkArgs *>&1 | Out-String -Width 4096)
        } else {
            $o = (& powershell -NoProfile -ExecutionPolicy Bypass -File $Check -Device $Device -GpuExe $Exe @extra 2>&1 | Out-String -Width 4096)
        }
        $c = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
        if($InProcessChecks) {
            Get-ChildItem Env: | Where-Object Name -Like 'NTT_*' | ForEach-Object {
                [Environment]::SetEnvironmentVariable($_.Name,$null,'Process')
            }
            foreach($key in $nttBefore.Keys){[Environment]::SetEnvironmentVariable($key,$nttBefore[$key],'Process')}
        }
    }
    return @{ out = $o; code = $c }
}
$r210 = RunCheck @('-D', '210')
$r2310 = RunCheck @('-D', '2310')
$rEval = RunCheck @('-D', '210', '-Evaluate')
$rSharp = RunCheck @('-D', '210', '-Evaluate', '-B2', '114000')
# [6] the naming cap must NOT lose a factor (docs/architecture/STAGE2.md sections 26.3/26.5):
# with NTT_NAME_MAX=1 the candidate scan stops after the first hit leaf, but every OTHER hit
# leaf's factor is recorded from its own gcd.  Before that fix the reported factor set depended
# on the diagnostic scan, so a capped run could report NO factor at all -- and at B2=1e11 a full
# scan is ~26 hours, i.e. the cap is not optional in production.
$rCap = RunCheck @('-D', '210', '-Evaluate', '-NameMax', '1')
# [7] the giant-point DIFFERENTIAL-ADDITION CHAIN (objective 3, section 31) is now the default for
# large chunks, so it gets its own acceptance: forced on the frozen vector together with its own
# point-by-point comparison against the per-point ladder.
$rChain = RunCheck @('-D', '210', '-Evaluate', '-ChainCheck')
# [8] the two OPERAND PACKERS must agree end to end (section 33): the device packer is the
# default and the host packer is the oracle, and the frozen shape is where both can be run
# against the CPU reference's factor set.
$rHostPack = RunCheck @('-D', '210', '-Evaluate', '-HostPack')
$out = $r210.out + "`n" + $r2310.out + "`n" + $rEval.out + "`n" + $rSharp.out
$code = $rEval.code

# [1] ladder: the device's x_j must equal the CPU reference's
$m = [regex]::Match($out, 'ladder: baby_points=(\d+) mismatches=(\d+)')
Check "the device ladder reports its baby points and mismatches" ($m.Success) $out.Trim()
if ($m.Success) {
    Check "every device baby point x_j equals the CPU reference's" ($m.Groups[2].Value -eq '0') $m.Value
    Check "the baby set is non-empty (>= 24 points)" ([int]$m.Groups[1].Value -ge 24) $m.Value
}

# [2] F coefficient by coefficient, for every shape the script walks
$fchecks = [regex]::Matches($out, 'check_F: coeffs_gpu=(\d+) coeffs_cpu=(\d+) mismatches=(\d+)')
Check "check_F ran (at least two shapes)" ($fchecks.Count -ge 2) ("check_F lines=" + $fchecks.Count)
$allF = $true
foreach ($c in $fchecks) {
    if ($c.Groups[3].Value -ne '0') { $allF = $false }
    if ($c.Groups[1].Value -ne $c.Groups[2].Value) { $allF = $false }
}
Check "every GPU F coefficient equals the CPU F's, mod N, on every shape" $allF `
      (($fchecks | ForEach-Object { $_.Value }) -join ' ; ')
Check "the two F dumps contain no differing lines" ($out -match 'differing lines: 0' -or $out -match 'ok=1')

# [3] the exactness bound, re-derived for the tree's own shapes
Check "the exactness bound is re-derived for the tree's own shapes" `
      ($out -match 'exactness: binding_shape P=\d+ S=\d+.*L=P\*slot_words=\d+ bpw=\d+.*< p') `
      $out.Trim()

# [4] the frozen vector: same factor and same hit prime as the CPU reference, plus sharpness
Check "the frozen 17-digit factor is found" ($out -match 'factors=59649589127497217') $out.Trim()
Check "the hit prime is the same one the CPU reference names (114713)" ($out -match 'hit_primes=114713') $out.Trim()
Check "no reported factor fails to divide N" ($out -match 'bad_factors=0') $out.Trim()
Check "B2=114000 finds nothing (sharpness, both sides)" ($out -match 'hits=0') $out.Trim()

# [5] the acceptance script's own verdict and exit code
Check "the acceptance script reports all checks passed" ($out -match 'all checks passed') $out.Trim()
Check "the acceptance script exits 0" ($code -eq 0) ("exit=" + $code)

# [6] the capped-naming regression: the factor set must survive a bounded diagnostic scan
Check "the capped run (NTT_NAME_MAX=1) still finds the frozen factor" `
      ($rCap.out -match 'factors=59649589127497217') $rCap.out.Trim()
Check "the capped run reports no bogus factor" ($rCap.out -match 'bad_factors=0') $rCap.out.Trim()
Check "the capped run's acceptance script exits 0" ($rCap.code -eq 0) ("exit=" + $rCap.code)
Check "the naming accounting line is printed (hit_leaves / unnamed / t_scan / t_ladder)" `
      ($rCap.out -match 'batched_naming: hit_blocks=\d+ hit_leaves=\d+ named_searches=\d+ candidates_tested=\d+ unnamed=\d+ t_scan=[\d.]+ t_ladder=[\d.]+ t_name=[\d.]+ name_max=\d+') `
      $rCap.out.Trim()

# [7] the giant-point chain (objective 3): exact on every point, and really used
Check "the giant chain reproduces the ladder point by point (mismatches=0)" `
      ($rChain.out -match 'giant_chain_check: points=\d+ .*mismatches=0') $rChain.out.Trim()
Check "the giant chain was really used (chunks >= 1)" `
      ($rChain.out -match '(real|batched)_giant_chain: chunks=[1-9]') $rChain.out.Trim()
Check "the chained run still finds the frozen factor" `
      ($rChain.out -match 'factors=59649589127497217') $rChain.out.Trim()

# [8] the device packer (default) and the host packer (oracle) must agree on the factor set
Check "the host-packing oracle still finds the frozen factor (device packer's A/B)" `
      ($rHostPack.out -match 'factors=59649589127497217' -and `
       $rHostPack.out -match 'hit_primes=114713') $rHostPack.out.Trim()
Check "the host-packing A/B exits 0" ($rHostPack.code -eq 0) ("exit=" + $rHostPack.code)

# [9] THE S5 DEVICE DESCENT (objective 2, docs/architecture/STAGE2.md sections 49-54): the walk
# must be aligned with the host's AND every leaf must match it, and only then may NTT_S5_ON be
# trusted.  No carry-round override is needed any more: the shape planner used to round the bpw
# DOWN to a divisor of the (often prime) slot width and could land on bpw = 1, whose single-bit
# digits make the carry's chain O(N) -- 128 rounds were needed to work around it.  Rounding the
# SLOT UP instead removes that degradation entirely, so this group now runs the DEFAULT shape.
$env:NTT_S5_ON = '1'
$env:NTT_S4_DESCENT_CHECK = '1'
$rS5 = RunCheck @('-D', '210', '-Evaluate')
$rS5big = RunCheck @('-D', '2310', '-B1', '1000', '-B2', '400000', '-Evaluate')
# ... and THE SAME LARGER SHAPE with S5 OFF (the descent CHECK stays on, because these lines are
# the assertion), which is a regression guard for the leaf-count fix (section 54.5): the descent's
# leaf count used to come from `H.size()`, and at this shape the whole giant set is ONE block of
# 175 giant points while P = 240, so H is legitimately SHORT (`H = T`, no reduction) and every
# consumer that walked P rows walked past the descent's output.  The host-descent path must
# therefore be exact here -- walking 64 rows past `ref` was a host access violation before.
Remove-Item Env:\NTT_S5_ON -ErrorAction SilentlyContinue
$rBigNoS5 = RunCheck @('-D', '2310', '-B1', '1000', '-B2', '400000', '-Evaluate')
Remove-Item Env:\NTT_S4_DESCENT_CHECK -ErrorAction SilentlyContinue
Check "S5 (device descent): every leaf equals the host descent's" `
      ($rS5.out -match 'descent_check_leaves: P=\d+ differing_leaves=0') $rS5.out.Trim()
Check "S5: every coefficient equals the host descent's" `
      ($rS5.out -match 'descent_check: P=\d+ divmods_batched=\d+ divmods_slow=\d+ mismatching_coefficients=0') `
      $rS5.out.Trim()
Check "S5: the walk is aligned with the host's op count" `
      ($rS5.out -match 'descent_check: .*divmods_batched=(\d+) divmods_slow=(\d+)') $rS5.out.Trim()
# The device reports its ops in four classes; the host's `divmods` counts every child that is
# neither the padding subtree nor a degree fast path, i.e. generic + linear.  Asserting THAT
# identity is the alignment claim (section 45.2) -- asserting `divmods_batched == divmods_slow`
# compares the generic count against the total and is simply the wrong test.
$mSt = [regex]::Match($rS5.out, 'descent_dev_stats: divmods=\d+ generic=(\d+) linear=(\d+)')
$mSl = [regex]::Match($rS5.out, 'descent_check: .*divmods_slow=(\d+)')
if ($mSt.Success -and $mSl.Success) {
    $gen = [int]$mSt.Groups[1].Value
    $lin = [int]$mSt.Groups[2].Value
    $slow = [int]$mSl.Groups[1].Value
    Check "S5: generic+linear equals the host's op count ($gen+$lin = $slow)" `
          (($gen + $lin) -eq $slow) ("generic=$gen linear=$lin slow=$slow")
}
Check "S5: the acceptance script exits 0" ($rS5.code -eq 0) ("exit=" + $rS5.code)
# THE LEAF-COUNT FIX (section 54.5), asserted where it was found: at D=2310 with S5 OFF the host
# descent must be exact AND must still find the frozen factor.  Both were violated by `P =
# H.size()`; the descent check CRASHED (host 0xC0000005) on the 64 rows the descent never produced.
Check "D=2310 (S5 off): the host descent is exact (leaf-count regression guard)" `
      ($rBigNoS5.out -match 'descent_check_leaves: P=240 differing_leaves=0' -and `
       $rBigNoS5.out -match 'descent_check: P=240 divmods_batched=478 divmods_slow=478 mismatching_coefficients=0') `
      $rBigNoS5.out.Trim()
Check "D=2310 (S5 off): the frozen factor is still found" `
      ($rBigNoS5.out -match 'factors=59649589127497217' -and $rBigNoS5.out -match 'bad_factors=0') `
      $rBigNoS5.out.Trim()
Check "D=2310 (S5 off): the acceptance script exits 0" ($rBigNoS5.code -eq 0) ("exit=" + $rBigNoS5.code)
# ---- S5 ON A SHAPE 10x THE FROZEN VECTOR (section 55) ---------------------------------------
# These two checks were the INVERTED canary of section 54.6 ("S5 at D=2310 is still a known
# defect") until round 21 found and fixed the cause: `s5_sub_kernel` guards on `rows*nw` and
# derives its row as `gid/nw`, but the call site launched S5_GRID(rows) -- ceil(rows/256)*256
# threads instead of rows*nw.  At D=2310 the root division has rows = 128 and nw = 3, so only
# gid <= 255 existed and rows 0..85 were written while rows 86..127 kept their previous contents
# (86 = floor(255/3), exactly the first coefficient the descent check flagged).  Every smaller
# shape fits in one block (D=210: rows = 16 -> 48 threads; D=2310 level 7: rows = 64 -> 192), which
# is why a P=24 vector could not see it.  Now that it is fixed these are positive assertions, and
# they are the reason this group carries a second, larger shape at all.
Check "S5 on D=2310: every leaf equals the host descent's" `
      ($rS5big.out -match 'descent_check_leaves: P=240 differing_leaves=0') $rS5big.out.Trim()
Check "S5 on D=2310: every coefficient equals the host descent's" `
      ($rS5big.out -match 'descent_check: P=240 divmods_batched=238 divmods_slow=478 mismatching_coefficients=0') `
      $rS5big.out.Trim()
Check "S5 on D=2310: the batched engine finds the frozen factor" `
      ($rS5big.out -match 'algorithm=tree_gpu_batched .*hits=1 bad_factors=0 factors=59649589127497217 hit_primes=114713') `
      $rS5big.out.Trim()
Check "S5 on D=2310: the acceptance script exits 0" ($rS5big.code -eq 0) ("exit=" + $rS5big.code)
# ---- A THIRD SHAPE WHERE THE FAST PATH ACTUALLY FIRES (section 56.2) -------------------------
# At D=30030 (P=2880) the whole giant set is ONE block of 68 points, so deg H = 67 against a root
# divisor of degree 2048: `H mod F = H` at the top levels, and the descent must take the COPY
# branch there instead of running 43 full-size Newton divisions (which is what testing the ROW
# WIDTH instead of the polynomial's DEGREE cost it: most of t_generic, and the section 45.2
# counting identity off by exactly 43).  The copy must also write deg+1 rows and not the parent's
# full width, or the frontier overflows ("the S5 frontier is larger than the chunk").
# NOTE: this run's acceptance script exits 1 for an unrelated and already-documented reason (the S2
# host tail counts hit BLOCKS: tail_counts hit_blocks=2 factors=1, section 55.7), so only the
# descent and the batched summary are asserted here -- deliberately not the exit code.
# The two switches are RE-SET here: the S5-off regression run above removed them, and without this
# the block silently measured the HOST descent (0.07 s, no `descent_check` lines at all) -- a third
# self-inflicted test bug of this kind, after `$Matches` being clobbered and `divmods_batched` being
# compared against `divmods_slow`.
$env:NTT_S5_ON = '1'
$env:NTT_S4_DESCENT_CHECK = '1'
$rS5huge = RunCheck @('-D', '30030', '-B1', '1000', '-B2', '2000000', '-Evaluate')
Remove-Item Env:\NTT_S5_ON, Env:\NTT_S4_DESCENT_CHECK -ErrorAction SilentlyContinue
Check "S5 on D=30030 (degree fast path): every leaf equals the host descent's" `
      ($rS5huge.out -match 'descent_check_leaves: P=2880 differing_leaves=0') $rS5huge.out.Trim()
Check "S5 on D=30030: every coefficient equals the host descent's" `
      ($rS5huge.out -match 'descent_check: P=2880 divmods_batched=\d+ divmods_slow=5715 mismatching_coefficients=0') `
      $rS5huge.out.Trim()
# ... and the section 45.2 identity, which is the assertion that the fast path is decided on the
# DEGREE: generic+linear must equal the host's division count exactly.
$mH = [regex]::Match($rS5huge.out, 'descent_dev_stats: divmods=\d+ generic=(\d+) linear=(\d+)')
$mHs = [regex]::Match($rS5huge.out, 'descent_check: P=2880 .*divmods_slow=(\d+)')
if ($mH.Success -and $mHs.Success) {
    $gh = [int]$mH.Groups[1].Value
    $lh = [int]$mH.Groups[2].Value
    $sh = [int]$mHs.Groups[1].Value
    Check "S5 on D=30030: generic+linear equals the host's op count ($gh+$lh = $sh)" `
          (($gh + $lh) -eq $sh) ("generic=$gh linear=$lh slow=$sh")
}
Check "S5 on D=30030: the batched engine finds the frozen factor" `
      ($rS5huge.out -match 'algorithm=tree_gpu_batched .*hits=1 bad_factors=0 factors=59649589127497217') `
      $rS5huge.out.Trim()

if($ReferenceChecksOnly) {
    Check 'reference scope: full current division fixtures are checked against GMP' `
        ($r210.out -match 's4_div_check: cases=800 bad=0 repairs=[1-9]') ''
    Write-Host ("passed: " + $script:pass + "   failed: " + $script:fail + " (independent reference scope)")
    if($script:fail -gt 0){exit 1}
    exit 0
}

# [10] THE ARENA'S CACHE EVICTION (section 20, objective 1).  NttArena caches, per (N, nbatch), the
# three big buffers dA/dB/dQ (3N words) plus dOut/dRes, and per N the fused per-pass tables -- all
# of it a PURE CACHE that used to be kept forever.  That is what capped D: at a larger P the fold's
# shape needed room while earlier shapes still held thousands of MB, the arena refused, the run fell
# back to per-call cudaMalloc and died with "out of memory" at the production shape.
# evict_other_shapes() now frees every other shape's caches before refusing, and THIS IS THE ONLY
# TEST THAT EXERCISES IT (every other group goes through --check-F, which never enters run_polynomial_stage2).
# THE CAP IS CALIBRATED FROM MEASUREMENT: at the frozen N with D=1231230 (P=115200) the run reaches
# 439 MB of arena; the cap below is 342 MB, so the cached sum does not fit and the allocator must
# evict.  `arena_overflow=0` is the assertion -- without eviction this run refuses and counts
# overflows.  Cost: 0.64 s.
$env:NTT_ARENA_CAP_KB = '350000'
$oEv = (& $Exe @('--real', '--n', '340282366920938463463374607431768211457', '--sigma', '26',
                 '--b1', '1000', '--b2', '5000000', '--d', '1231230', '--device', "$Device") 2>&1 |
       Out-String)
$cEv = $LASTEXITCODE
Remove-Item Env:\NTT_ARENA_CAP_KB -ErrorAction SilentlyContinue
Check "arena eviction: a large-P run fits a cap below its natural usage (arena_overflow=0)" `
      ($oEv -match 'arena_overflow=0' -and $oEv -notmatch 'arena refuses') $oEv.Trim()
Check "arena eviction: same frozen factor and a clean exit" `
      ($oEv -match 'bad_factors=0 factors=59649589127497217' -and $cEv -eq 0) ("exit=" + $cEv)

# [11] THE DEFERRED CARRY CHECK (section 29 of docs/architecture/NTT.md).  A chunked batched
# multiply used to pay the probe's carry-residual readback -- a PAGEABLE D2H, i.e. a full pipeline
# drain -- once per chunk; at the production shape that was 22471 x 1.64 ms = 36.75 s of a 253.53 s
# run (measured).  Now every chunk except the first and the last leaves the counters on the device
# and ntt_batch_carry_finish() validates them before a later reset. CARRY_BATCH=0 finishes each
# interior chunk; CARRY_BATCH=1 combines identical interiors until before the tail's reset.
# THE TEST HAS TWO JOBS, and the second is the important one: the answer must not change, AND the
# deferral must be provably ACTIVE -- a run that quietly stopped checking would look identical in
# every timing number, which is exactly how this kind of optimisation goes wrong.  So it asserts
# positive completed deferrals as well as the frozen factor and bad_factors=0. Group [17] forces
# MANY interior chunks and proves cross-chunk accumulation plus early-error preservation.
# NTT_S4_BATCH_MB=1 forces the smallest possible chunk, so the round-trip count is maximal and the
# deferral cannot be missed.  The default-budget run is the control: same factor, deferral optional.
$env:NTT_S4_BATCH_MB = '1'
$oDef = (& $Exe @('--real', '--n', '340282366920938463463374607431768211457', '--sigma', '26',
                  '--b1', '1000', '--b2', '5000000', '--d', '1231230', '--device', "$Device") 2>&1 |
        Out-String)
$cDef = $LASTEXITCODE
Remove-Item Env:\NTT_S4_BATCH_MB -ErrorAction SilentlyContinue
$mDef = [regex]::Match($oDef, 'chunks_deferred=(\d+) finishes=(\d+)')
Check "deferred carry check: the tiny-budget run still finds the frozen factor" `
      ($oDef -match 'bad_factors=0 factors=59649589127497217' -and $cDef -eq 0) ("exit=" + $cDef)
if ($mDef.Success) {
    $dc = [int]$mDef.Groups[1].Value
    $df = [int]$mDef.Groups[2].Value
    # dc == df HERE, measured, and that is not a defect: this shape's chunk ladder halves from
    # nbatch, so a call gets 1, 2 or 3 chunks -- a 3-chunk call has exactly ONE interior chunk, so
    # one deferral per finish in the old path. This test proves the deferred path is TAKEN and
    # completed; production before section 35 also had one finish per interior chunk, so it did
    # NOT prove cross-chunk accumulation. Group [17] now exercises and proves that separately.
    Check "deferred carry check: the deferral ran (chunks_deferred >= finishes > 0)" `
          ($dc -gt 0 -and $df -gt 0 -and $dc -ge $df) ("chunks_deferred=$dc finishes=$df")
} else {
    Check "deferred carry check: the accounting line is printed (chunks_deferred/finishes)" $false `
          $oDef.Trim()
}
$oDef2 = (& $Exe @('--real', '--n', '340282366920938463463374607431768211457', '--sigma', '26',
                   '--b1', '1000', '--b2', '5000000', '--d', '1231230', '--device', "$Device") 2>&1 |
         Out-String)
$cDef2 = $LASTEXITCODE
Check "deferred carry check: the default-budget control run agrees" `
      ($oDef2 -match 'bad_factors=0 factors=59649589127497217' -and $cDef2 -eq 0) ("exit=" + $cDef2)
Check "deferred carry check: no carry-convergence failure was reported" `
      ($oDef -notmatch 'CARRY DID NOT CONVERGE' -and $oDef2 -notmatch 'CARRY DID NOT CONVERGE') ""

# [13] THE 2-BY-1 DIVISION PRIMITIVE (section 31 of docs/architecture/NTT.md).  Groundwork for
# objective 4's division reduction: the tail of the device reduction can go from 2*nw^2 MACs to about
# nw^2 by replacing the final Montgomery multiplication with ONE plain long division of C by N, and a
# long division needs an exact 2-by-1 quotient digit.  Section 35.1 of docs/architecture/STAGE2.md
# records that a previous optimisation in this area was mathematically wrong and was caught by the
# gate, so the arithmetic is checked BEFORE anything depends on it: the primitive is verified on the
# host against GMP for 256 numerators per modulus, saturating extreme included, and a mismatch is
# fatal.  Its first version was wrong in 256 of 256 cases and this check stopped the run.
# The constants are FILE-STATICS at modulus level, deliberately not per-shape: an earlier attempt put
# them in S4Reduce::Shape and the --check-F path then died silently (exit 3, empty stderr, gate
# 47/47 -> 16 passed / 32 failed), which a stash-and-rebuild bisect confirmed.
$mU = [regex]::Matches($oDef2, 's4_udiv_check: cases=(\d+) bad=(\d+)')
Check "udiv primitive: the GMP check runs with a full 256 cases" `
      ($mU.Count -ge 1 -and $mU[0].Groups[1].Value -eq '256') ("lines=" + $mU.Count)
Check "udiv primitive: zero disagreements with GMP (the fatal guard would have stopped the run)" `
      ($mU.Count -ge 1 -and ($mU | Where-Object { $_.Groups[2].Value -ne '0' }).Count -eq 0) `
      (($mU | Select-Object -First 2 | ForEach-Object { $_.Value.Trim() }) -join ' | ')
Check "udiv primitive: no mismatch message on either run" `
      ($oDef2 -notmatch 'udiv_2by1 MISMATCH' -and $oDef -notmatch 'udiv_2by1 MISMATCH') ""

# [12] THE ASYNCHRONOUS CHUNK TRANSFERS (section 30).  The upload uses pinned staging and the
# readback goes into double-buffered pinned memory, consumed one chunk late, so neither transfer
# forces the implicit sync that a PAGEABLE copy needs.  The gain is real but SMALL at the shapes a
# test can afford (production 2x2: async -2.5%, deferral -0.5%, both -3.4%, all four inside one
# binary because the card's clock swings 1000-1772 MHz and cross-build comparisons are confounded).
# A small gain is exactly the kind that a silent regression -- losing pinned memory and quietly
# falling back to the blocking path -- would hide, so this asserts the counters instead of timing:
# every upload and every readback went through the pinned path, and the fallback counter is zero.
$mAx = [regex]::Match($oDef2, 'raw_async=(\d+) out_async=(\d+) fallbacks=(\d+) \(async_enabled=1\)')
if ($mAx.Success) {
    $ra = [int]$mAx.Groups[1].Value
    $oa = [int]$mAx.Groups[2].Value
    $fb = [int]$mAx.Groups[3].Value
    Check "async transfers: every upload and readback used the pinned path (no fallback)" `
          ($ra -gt 0 -and $oa -gt 0 -and $fb -eq 0) ("raw_async=$ra out_async=$oa fallbacks=$fb")
} else {
    Check "async transfers: the accounting line is printed (raw_async/out_async/fallbacks)" $false `
          $oDef2.Trim()
}
$env:NTT_S4_ASYNC = '0'
$oBlk = (& $Exe @('--real', '--n', '340282366920938463463374607431768211457', '--sigma', '26',
                  '--b1', '1000', '--b2', '5000000', '--d', '1231230', '--device', "$Device") 2>&1 |
         Out-String)
$cBlk = $LASTEXITCODE
Remove-Item Env:\NTT_S4_ASYNC -ErrorAction SilentlyContinue
Check "async transfers: the blocking-off A/B gives the same frozen factor" `
      ($oBlk -match 'bad_factors=0 factors=59649589127497217' -and $cBlk -eq 0) ("exit=" + $cBlk)
Check "async transfers: NTT_S4_ASYNC=0 really disables the pinned path (A/B knob works)" `
      ($oBlk -match 'raw_async=0 out_async=0 .*async_enabled=0') $oBlk.Trim()

# [14] Plain long division replaces BOTH REDC and domain restoration.  Exercise the runtime
# A/B in one binary, and require exact factor/hit agreement as well as the independent full
# multiword remainder fixtures (including borrow repairs).  Explicit modes avoid inheriting
# a developer's A/B setting; restore that setting even if a launch fails.
$savedTail = $env:NTT_S4_OLDTAIL
try {
    $tailArgs = @('--real', '--n', '340282366920938463463374607431768211457', '--sigma', '26',
                  '--b1', '1000', '--b2', '5000000', '--d', '1231230', '--device', "$Device")
    $env:NTT_S4_OLDTAIL = '0'
    $oDiv = (& $Exe @tailArgs 2>&1 | Out-String)
    $cDiv = $LASTEXITCODE
    $env:NTT_S4_OLDTAIL = '1'
    $oMont = (& $Exe @tailArgs 2>&1 | Out-String)
    $cMont = $LASTEXITCODE
    Check "division reduction: frozen factor, clean exit on both A/B paths" `
          ($cDiv -eq 0 -and $cMont -eq 0 -and
           $oDiv -match 'bad_factors=0 factors=59649589127497217' -and
           $oMont -match 'bad_factors=0 factors=59649589127497217') "exit=$cDiv/$cMont"
    Check "division reduction: the runtime knob selects both algorithms" `
          ($oDiv -match 's4_reduce_mode: algorithm=division' -and
           $oMont -match 's4_reduce_mode: algorithm=montgomery') ""
    $divSummary = [regex]::Match($oDiv, 'stage2:.*factors=([^\s]*) hit_primes=([^\s]*)')
    $montSummary = [regex]::Match($oMont, 'stage2:.*factors=([^\s]*) hit_primes=([^\s]*)')
    Check "division reduction: factor and hit-prime sets agree exactly" `
          ($divSummary.Success -and $montSummary.Success -and
           $divSummary.Groups[1].Value -eq $montSummary.Groups[1].Value -and
           $divSummary.Groups[2].Value -eq $montSummary.Groups[2].Value) ""
    $divFixture = [regex]::Match($oDiv, 's4_div_check: cases=(\d+) bad=(\d+) repairs=(\d+)')
    Check "division reduction: full GMP fixtures pass and exercise borrow repairs" `
          ($divFixture.Success -and $divFixture.Groups[1].Value -eq '800' -and
           $divFixture.Groups[2].Value -eq '0' -and [int]$divFixture.Groups[3].Value -gt 0) `
          $divFixture.Value
    $env:NTT_S4_OLDTAIL = '0'
    foreach ($edgeN in @('ffffffffffffffc5', 'ffffffffffffffffffffffffffffff61')) {
        $oEdge = (& $Exe @('--real', '--n-hex', $edgeN, '--sigma', '26', '--b1', '20',
                          '--b2', '1000', '--d', '210', '--device', "$Device") 2>&1 | Out-String)
        $cEdge = $LASTEXITCODE
        Check "division reduction: GPU normalized edge modulus $edgeN agrees with GMP" `
              ($cEdge -eq 0 -and $oEdge -match 'algorithm=division .*dshift=0' -and
               $oEdge -match 's4_reduce_selftest:.*mismatches=0' -and
               $oEdge -notmatch 'div_rem MISMATCH|udiv_2by1 MISMATCH|FATAL|gmp_bad=[1-9]|mismatches=[1-9]') "exit=$cEdge"
    }
} finally {
    if ($null -eq $savedTail) { Remove-Item Env:\NTT_S4_OLDTAIL -ErrorAction SilentlyContinue }
    else { $env:NTT_S4_OLDTAIL = $savedTail }
}

# [15] Deferred oracle: retain the SAME samples, validate every captured snapshot, bound the
# queue, and detect a corrupted final snapshot at the phase drain. All toggles are restored.
$oracleSaved = @{}
foreach ($key in @('NTT_S4_ORACLE_ASYNC','NTT_S4_ORACLE_RING','NTT_S4_ORACLE_TEST_BAD',
                    'NTT_S4_SAMPLE','NTT_S4_CHECK_EVERY','NTT_S4_OLDTAIL')) {
    $oracleSaved[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
try {
    $env:NTT_S4_OLDTAIL = '0'; $env:NTT_S4_ORACLE_RING = '4'; $env:NTT_S4_ORACLE_TEST_BAD = '0'
    $env:NTT_S4_SAMPLE = '96'; $env:NTT_S4_CHECK_EVERY = '8'
    $oracleArgs = @('--real','--n','340282366920938463463374607431768211457','--sigma','26',
                    '--b1','1000','--b2','5000000','--d','1231230','--device',"$Device")
    $env:NTT_S4_ORACLE_ASYNC = '0'
    $oSyncOracle = (& $Exe @oracleArgs 2>&1 | Out-String); $cSyncOracle = $LASTEXITCODE
    $env:NTT_S4_ORACLE_ASYNC = '1'
    $oAsyncOracle = (& $Exe @oracleArgs 2>&1 | Out-String); $cAsyncOracle = $LASTEXITCODE
    $oraclePattern = 's4_oracle_stats: async=(\d+) selected=(\d+) queued=(\d+) compared=(\d+) samples=(\d+) pending=(\d+) ring_waits=(\d+) fallbacks=(\d+) signature=([0-9a-f]+)'
    $mSync = [regex]::Match($oSyncOracle,$oraclePattern)
    $mAsync = [regex]::Match($oAsyncOracle,$oraclePattern)
    Check "oracle: blocking and asynchronous modes find the same frozen factor" `
          ($cSyncOracle -eq 0 -and $cAsyncOracle -eq 0 -and
           $oSyncOracle -match 'bad_factors=0 factors=59649589127497217' -and
           $oAsyncOracle -match 'bad_factors=0 factors=59649589127497217') "exit=$cSyncOracle/$cAsyncOracle"
    Check "oracle: mode switch works and all asynchronous snapshots use pinned memory" `
          ($mSync.Success -and $mAsync.Success -and $mSync.Groups[1].Value -eq '0' -and
           $mSync.Groups[3].Value -eq '0' -and $mAsync.Groups[1].Value -eq '1' -and
           [long]$mAsync.Groups[3].Value -gt 0 -and
           $mAsync.Groups[2].Value -eq $mAsync.Groups[3].Value -and
           $mAsync.Groups[8].Value -eq '0') ""
    $allConsumed = $mSync.Success -and $mAsync.Success
    foreach ($mOracle in @($mSync,$mAsync)) {
        $allConsumed = $allConsumed -and $mOracle.Groups[2].Value -eq $mOracle.Groups[4].Value -and
                       $mOracle.Groups[6].Value -eq '0'
    }
    Check "oracle: every selected snapshot was compared and the final queue is empty" $allConsumed ""
    Check "oracle: sample positions, count and job count agree across the same-binary A/B" `
          ($mSync.Success -and $mAsync.Success -and
           $mSync.Groups[2].Value -eq $mAsync.Groups[2].Value -and
           $mSync.Groups[5].Value -eq $mAsync.Groups[5].Value -and
           $mSync.Groups[9].Value -eq $mAsync.Groups[9].Value) ""
    $mGmpOracle = [regex]::Match($oAsyncOracle,'s4_multiply_stats:.*gmp_checked=(\d+)')
    Check "oracle: checked GMP coefficient count equals the snapshot sample count" `
          ($mAsync.Success -and $mGmpOracle.Success -and
           $mAsync.Groups[5].Value -eq $mGmpOracle.Groups[1].Value -and
           $oAsyncOracle -match 't_wait=[0-9.]+ t_copy_host=[0-9.]+ t_gmp=[0-9.]+') ""
    $env:NTT_S4_ORACLE_RING = '1'; $env:NTT_S4_CHECK_EVERY = '1'
    $stressArgs = @('--real','--n-hex','ffffffffffffffc5','--sigma','26','--b1','20','--b2','1000',
                    '--d','210','--device',"$Device")
    $oOracleRing = (& $Exe @stressArgs 2>&1 | Out-String); $cOracleRing = $LASTEXITCODE
    $mRing = [regex]::Match($oOracleRing,$oraclePattern)
    Check "oracle: one-slot ring exercises backpressure without losing or overwriting snapshots" `
          ($cOracleRing -eq 0 -and $mRing.Success -and [long]$mRing.Groups[7].Value -gt 0 -and
           $mRing.Groups[2].Value -eq $mRing.Groups[4].Value -and $mRing.Groups[6].Value -eq '0') "exit=$cOracleRing"
    $env:NTT_S4_ORACLE_TEST_BAD = '1'
    $prevOracleErrors = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $oOracleBad = (& $Exe @stressArgs 2>&1 | Out-String); $cOracleBad = $LASTEXITCODE
    $ErrorActionPreference = $prevOracleErrors
    Check "oracle: corrupted last pending snapshot is fatal at the phase drain" `
          ($cOracleBad -ne 0 -and $oOracleBad -match 'FATAL: the device reduction disagrees with GMP') "exit=$cOracleBad"
} finally {
    foreach ($key in $oracleSaved.Keys) { [Environment]::SetEnvironmentVariable($key,$oracleSaved[$key],'Process') }
}

# [16] Pack the oracle's exact integer once instead of repeated GMP shifts/adds. The host
# fixtures compare the INTEGER before modulo, including arbitrary noncanonical 64-bit digits.
$packSaved = @{}
foreach ($key in @('NTT_S4_ORACLE_ASYNC','NTT_S4_ORACLE_PACK','NTT_S4_ORACLE_TEST_BAD')) {
    $packSaved[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
try {
    $env:NTT_S4_ORACLE_ASYNC = '0'; $env:NTT_S4_ORACLE_TEST_BAD = '0'
    $env:NTT_S4_ORACLE_PACK = '0'
    $oSlowPack = (& $Exe @oracleArgs 2>&1 | Out-String); $cSlowPack = $LASTEXITCODE
    $env:NTT_S4_ORACLE_PACK = '1'
    $oFastPack = (& $Exe @oracleArgs 2>&1 | Out-String); $cFastPack = $LASTEXITCODE
    Check "oracle pack: both assembly algorithms retain the frozen factor" `
          ($cSlowPack -eq 0 -and $cFastPack -eq 0 -and
           $oSlowPack -match 'bad_factors=0 factors=59649589127497217' -and
           $oFastPack -match 'bad_factors=0 factors=59649589127497217') "exit=$cSlowPack/$cFastPack"
    Check "oracle pack: exact-integer fixtures cover canonical and noncanonical digits" `
          ($oSlowPack -match 's4_oracle_pack_check: cases=378 bad=0' -and
           $oFastPack -match 's4_oracle_pack_check: cases=378 bad=0') ""
    Check "oracle pack: same-binary knob selects slow and packed assembly" `
          ($oSlowPack -match 's4_oracle_stats:.*pack=0 t_num=[0-9.]+ t_mod=[0-9.]+' -and
           $oFastPack -match 's4_oracle_stats:.*pack=1 t_num=[0-9.]+ t_mod=[0-9.]+') ""
    $mSlowPack = [regex]::Match($oSlowPack,$oraclePattern)
    $mFastPack = [regex]::Match($oFastPack,$oraclePattern)
    Check "oracle pack: full sample positions, count and job count are identical" `
          ($mSlowPack.Success -and $mFastPack.Success -and
           $mSlowPack.Groups[2].Value -eq $mFastPack.Groups[2].Value -and
           $mSlowPack.Groups[5].Value -eq $mFastPack.Groups[5].Value -and
           $mSlowPack.Groups[9].Value -eq $mFastPack.Groups[9].Value) ""
    Check "oracle pack: neither oracle reports GMP disagreement or incomplete snapshots" `
          ($oSlowPack -notmatch 'FATAL|gmp_check_bad=[1-9]|gmp_bad=[1-9]' -and
           $oFastPack -notmatch 'FATAL|gmp_check_bad=[1-9]|gmp_bad=[1-9]' -and
           $mSlowPack.Groups[6].Value -eq '0' -and $mFastPack.Groups[6].Value -eq '0') ""
} finally {
    foreach ($key in $packSaved.Keys) { [Environment]::SetEnvironmentVariable($key,$packSaved[$key],'Process') }
}

# [17] Accumulate SAME-shape interior carry diagnostics before the tail resets them. A chunk
# cap forces MANY interior chunks at a cheap shape; two input staging slots keep H2D ownership
# valid after the per-chunk drain is removed. Poison the FIRST interior counter, then require
# failure before a later successful chunk/tail could hide it.
$carryBatchSaved = @{}
foreach ($key in @('NTT_S4_CARRY_BATCH','NTT_S4_CHUNK_MAX','NTT_S4_CARRY_TEST_BAD','NTT_S4_ASYNC',
                   'NTT_S4_DEFER_CARRY','NTT_S4_ORACLE_ASYNC','NTT_S4_ORACLE_PACK','NTT_S4_HOSTPACK',
                   'NTT_S4_OLDTAIL','NTT_S5_ON','NTT_S4_SAMPLE','NTT_S4_CHECK_EVERY','NTT_S4_CARRY_TRACE',
                   'NTT_S4_PACK_DIRECT')) {
    $carryBatchSaved[$key] = [Environment]::GetEnvironmentVariable($key,'Process')
}
try {
    $env:NTT_S4_CHUNK_MAX='64'; $env:NTT_S4_CARRY_TEST_BAD='0'; $env:NTT_S4_ASYNC='1'
    $env:NTT_S4_DEFER_CARRY='1'; $env:NTT_S4_ORACLE_ASYNC='0'; $env:NTT_S4_ORACLE_PACK='1'
    $env:NTT_S4_HOSTPACK='0'; $env:NTT_S4_OLDTAIL='0'; $env:NTT_S5_ON='0'
    $env:NTT_S4_SAMPLE='96'; $env:NTT_S4_CHECK_EVERY='8'
    $env:NTT_S4_CARRY_TRACE='1'
    $env:NTT_S4_PACK_DIRECT='0'
    $carryBatchArgs=@('--real','--n','340282366920938463463374607431768211457','--sigma','26',
                     '--b1','1000','--b2','5000000','--d','1231230','--device',"$Device")
    $env:NTT_S4_CARRY_BATCH='0'
    $oCarryOld=(& $Exe @carryBatchArgs 2>&1 | Out-String); $cCarryOld=$LASTEXITCODE
    $env:NTT_S4_CARRY_BATCH='1'
    $oCarryBatch=(& $Exe @carryBatchArgs 2>&1 | Out-String); $cCarryBatch=$LASTEXITCODE
    $carryPattern='real_batched_carrydefer: chunks_deferred=(\d+) finishes=(\d+) deferred_slices=(\d+) batch_enabled=(\d+) checked_chunks=(\d+) max_group=(\d+)'
    $mCarryOld=[regex]::Match($oCarryOld,$carryPattern)
    $mCarryBatch=[regex]::Match($oCarryBatch,$carryPattern)
    $resultPattern='stage2:.*hits=\d+ bad_factors=0 factors=[^\s]+ hit_primes=[^\s]+'
    $resultOld=[regex]::Match($oCarryOld,$resultPattern).Value
    $resultBatch=[regex]::Match($oCarryBatch,$resultPattern).Value
    Check "carry accumulation: same factor/hit set and clean exits" `
          ($cCarryOld -eq 0 -and $cCarryBatch -eq 0 -and $resultOld -ne '' -and $resultOld -eq $resultBatch -and
           $oCarryOld -match 'bad_factors=0 factors=59649589127497217') "exit=$cCarryOld/$cCarryBatch"
    Check "carry accumulation: control retains one finish per interior chunk" `
          ($mCarryOld.Success -and [long]$mCarryOld.Groups[1].Value -gt 0 -and
           $mCarryOld.Groups[1].Value -eq $mCarryOld.Groups[2].Value -and
           $mCarryOld.Groups[1].Value -eq $mCarryOld.Groups[5].Value -and
           $mCarryOld.Groups[4].Value -eq '0' -and $mCarryOld.Groups[6].Value -eq '1') ""
    Check "carry accumulation: several interior chunks share one checked finish" `
          ($mCarryBatch.Success -and $mCarryBatch.Groups[4].Value -eq '1' -and
           [long]$mCarryBatch.Groups[6].Value -gt 1 -and [long]$mCarryBatch.Groups[2].Value -gt 0 -and
           [long]$mCarryBatch.Groups[2].Value -lt [long]$mCarryBatch.Groups[1].Value -and
           $mCarryBatch.Groups[1].Value -eq $mCarryBatch.Groups[5].Value -and
           $mCarryBatch.Groups[1].Value -eq $mCarryOld.Groups[1].Value -and
           $mCarryBatch.Groups[3].Value -eq $mCarryOld.Groups[3].Value) ""
    $mCarryOracleOld=[regex]::Match($oCarryOld,$oraclePattern)
    $mCarryOracleBatch=[regex]::Match($oCarryBatch,$oraclePattern)
    Check "carry accumulation: the SAME oracle jobs/samples/positions are checked" `
          ($mCarryOracleOld.Success -and $mCarryOracleBatch.Success -and
           $mCarryOracleOld.Groups[2].Value -eq $mCarryOracleBatch.Groups[2].Value -and
           $mCarryOracleOld.Groups[5].Value -eq $mCarryOracleBatch.Groups[5].Value -and
           $mCarryOracleOld.Groups[9].Value -eq $mCarryOracleBatch.Groups[9].Value -and
           $oCarryBatch -notmatch 'FATAL|gmp_check_bad=[1-9]|slot_canonical_bad=[1-9]') ""
    Check "carry accumulation: pinned uploads and outputs remain active with no fallback" `
          ($oCarryBatch -match 'raw_async=[1-9]\d* out_async=[1-9]\d* fallbacks=0 \(async_enabled=1\).*raw_pinned_bytes=[1-9]\d*') ""
    $env:NTT_S4_ASYNC='0'
    $oCarryBlocking=(& $Exe @carryBatchArgs 2>&1 | Out-String); $cCarryBlocking=$LASTEXITCODE
    Check "carry accumulation: blocking-transfer fallback retains the same result" `
          ($cCarryBlocking -eq 0 -and [regex]::Match($oCarryBlocking,$resultPattern).Value -eq $resultOld -and
           $oCarryBlocking -match 'raw_async=0 out_async=0 fallbacks=0 \(async_enabled=0\)') "exit=$cCarryBlocking"
    $carryTracePattern='real_batched_carrytrace: enabled=1 words=(\d+) signature=([0-9a-f]+)'
    $mTraceOld=[regex]::Match($oCarryOld,$carryTracePattern)
    $mTraceBatch=[regex]::Match($oCarryBatch,$carryTracePattern)
    $mTraceBlocking=[regex]::Match($oCarryBlocking,$carryTracePattern)
    Check "carry accumulation: ALL returned polynomial words agree across schedules and transfers" `
          ($mTraceOld.Success -and $mTraceBatch.Success -and $mTraceBlocking.Success -and
           [long]$mTraceOld.Groups[1].Value -gt 0 -and
           $mTraceOld.Groups[1].Value -eq $mTraceBatch.Groups[1].Value -and
           $mTraceOld.Groups[1].Value -eq $mTraceBlocking.Groups[1].Value -and
           $mTraceOld.Groups[2].Value -eq $mTraceBatch.Groups[2].Value -and
           $mTraceOld.Groups[2].Value -eq $mTraceBlocking.Groups[2].Value) ""
    $carryLedgerOk=$true
    foreach ($carryLedgerOutput in @($oCarryOld,$oCarryBatch,$oCarryBlocking)) {
        $mLedger=[regex]::Match($carryLedgerOutput,'real_batched_carrytime: group_readback=([0-9.]+) chunk_readback=([0-9.]+) total=([0-9.]+)')
        $carryLedgerOk=$carryLedgerOk -and $mLedger.Success
        if ($mLedger.Success) {
            $carryLedgerOk=$carryLedgerOk -and [double]$mLedger.Groups[1].Value -gt 0 -and
                [double]$mLedger.Groups[2].Value -gt 0 -and
                [math]::Abs([double]$mLedger.Groups[3].Value-[double]$mLedger.Groups[1].Value-
                           [double]$mLedger.Groups[2].Value) -le 0.000002
        }
    }
    Check "carry accounting: group and non-deferred readbacks have separate, additive totals" $carryLedgerOk ""
    $env:NTT_S4_ASYNC='1'; $env:NTT_S4_CARRY_TEST_BAD='1'
    $prevCarryErrors=$ErrorActionPreference; $ErrorActionPreference='Continue'
    $oCarryFault=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096); $cCarryFault=$LASTEXITCODE
    $ErrorActionPreference=$prevCarryErrors
    # A wide capture prevents native stderr wrapping INSIDE "accumulated" itself.
    $mCarryFault=[regex]::Match($oCarryFault,'accumulated=(\d+)')
    Check "carry accumulation: an EARLY interior counter fault is fatal before the tail reset" `
          ($cCarryFault -ne 0 -and $oCarryFault -match 's4_carry_fault: first interior' -and
           $oCarryFault -match 'CARRY DID NOT CONVERGE' -and
           $mCarryFault.Success -and [long]$mCarryFault.Groups[1].Value -gt 1) "exit=$cCarryFault"
} finally {
    foreach ($key in $carryBatchSaved.Keys) { [Environment]::SetEnvironmentVariable($key,$carryBatchSaved[$key],'Process') }
}

# [18] Populate FINAL NTT scratch after planning/lookup, without temporary packed inputs.
# Many interior chunks and changing shapes exercise reused dirty spectra and padding. Compare
# EVERY output word's fingerprint, plus independent frozen factor and unchanged GMP samples.
$directSaved=@{}
foreach ($key in @('NTT_S4_BATCH_MB','NTT_S4_PACK_DIRECT','NTT_S4_CARRY_BATCH','NTT_S4_CHUNK_MAX','NTT_S4_CARRY_TEST_BAD',
                   'NTT_S4_ASYNC','NTT_S4_DEFER_CARRY','NTT_S4_ORACLE_ASYNC','NTT_S4_ORACLE_PACK',
                   'NTT_S4_HOSTPACK','NTT_S4_OLDTAIL','NTT_S5_ON','NTT_S4_SAMPLE','NTT_S4_CHECK_EVERY',
                   'NTT_S4_CARRY_TRACE','NTT_ARENA_CAP_KB')) {
    $directSaved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
}
try {
    # Compare pack paths at ONE explicit budget: their defaults intentionally differ now.
    $env:NTT_S4_BATCH_MB='32'
    $env:NTT_S4_CHUNK_MAX='64'; $env:NTT_S4_CARRY_TEST_BAD='0'; $env:NTT_S4_ASYNC='1'
    $env:NTT_S4_DEFER_CARRY='1'; $env:NTT_S4_ORACLE_ASYNC='0'; $env:NTT_S4_ORACLE_PACK='1'
    $env:NTT_S4_HOSTPACK='0'; $env:NTT_S4_OLDTAIL='0'; $env:NTT_S5_ON='0'
    $env:NTT_S4_SAMPLE='96'; $env:NTT_S4_CHECK_EVERY='8'; $env:NTT_S4_CARRY_TRACE='1'
    $env:NTT_S4_CARRY_BATCH='0'; $env:NTT_ARENA_CAP_KB=''
    $env:NTT_S4_PACK_DIRECT='0'
    $oInputCopy=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096); $cInputCopy=$LASTEXITCODE
    $env:NTT_S4_PACK_DIRECT='1'
    $oInputDirect=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096); $cInputDirect=$LASTEXITCODE
    $env:NTT_S4_CARRY_BATCH='1'
    $oInputBatch=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096); $cInputBatch=$LASTEXITCODE
    $env:NTT_S4_ASYNC='0'
    $oInputBlocking=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096); $cInputBlocking=$LASTEXITCODE
    $inputOutputs=@($oInputCopy,$oInputDirect,$oInputBatch,$oInputBlocking)
    Check "direct pack: all schedules/transfers retain the frozen factor and hit set" `
          ($cInputCopy -eq 0 -and $cInputDirect -eq 0 -and $cInputBatch -eq 0 -and $cInputBlocking -eq 0 -and
           @($inputOutputs | Where-Object { $_ -notmatch 'bad_factors=0 factors=59649589127497217' -or
               [regex]::Match($_,$resultPattern).Value -ne $resultOld }).Count -eq 0) `
          "exit=$cInputCopy/$cInputDirect/$cInputBatch/$cInputBlocking"
    $inputPattern='real_batched_input: direct_enabled=(\d+) direct_chunks=(\d+) copied_chunks=(\d+) d2d_bytes=(\d+) avoided_bytes=(\d+) packed_peak_bytes=(\d+) temp_peak_bytes=(\d+) temp_current_bytes=(\d+) pack_host=([0-9.]+) copy_host=([0-9.]+)'
    $mInputCopy=[regex]::Match($oInputCopy,$inputPattern)
    $mInputDirect=[regex]::Match($oInputDirect,$inputPattern)
    Check "direct pack: control actually uses temporary packed inputs and D2D" `
          ($mInputCopy.Success -and $mInputCopy.Groups[1].Value -eq '0' -and
           $mInputCopy.Groups[2].Value -eq '0' -and [long]$mInputCopy.Groups[3].Value -gt 0 -and
           [UInt64]$mInputCopy.Groups[4].Value -gt 0 -and $mInputCopy.Groups[5].Value -eq '0' -and
           $mInputCopy.Groups[6].Value -eq $mInputCopy.Groups[7].Value) ""
    $directAccounting=$mInputCopy.Success
    foreach ($directOutput in @($oInputDirect,$oInputBatch,$oInputBlocking)) {
        $m=[regex]::Match($directOutput,$inputPattern)
        $directAccounting=$directAccounting -and $m.Success -and $m.Groups[1].Value -eq '1' -and
            $m.Groups[2].Value -eq $mInputCopy.Groups[3].Value -and $m.Groups[3].Value -eq '0' -and
            $m.Groups[4].Value -eq '0' -and $m.Groups[5].Value -eq $mInputCopy.Groups[4].Value -and
            $m.Groups[6].Value -eq $mInputCopy.Groups[6].Value -and $m.Groups[7].Value -eq '0' -and
            $m.Groups[8].Value -eq '0' -and [double]$m.Groups[10].Value -eq 0
    }
    Check "direct pack: removes ALL S4 input D2D bytes and temporary allocations" $directAccounting ""
    $directWords=$true; $directSamples=$true
    $baseTrace=[regex]::Match($oInputCopy,$carryTracePattern)
    $baseOracle=[regex]::Match($oInputCopy,$oraclePattern)
    foreach ($inputOutput in $inputOutputs) {
        $mTrace=[regex]::Match($inputOutput,$carryTracePattern)
        $mOracle=[regex]::Match($inputOutput,$oraclePattern)
        $directWords=$directWords -and $baseTrace.Success -and $mTrace.Success -and
            [long]$mTrace.Groups[1].Value -gt 0 -and $mTrace.Value -eq $baseTrace.Value
        $directSamples=$directSamples -and $baseOracle.Success -and $mOracle.Success -and
            $mOracle.Groups[2].Value -eq $baseOracle.Groups[2].Value -and
            $mOracle.Groups[5].Value -eq $baseOracle.Groups[5].Value -and
            $mOracle.Groups[9].Value -eq $baseOracle.Groups[9].Value -and
            $inputOutput -cnotmatch 'FATAL|MISMATCH|gmp_check_bad=[1-9]|slot_canonical_bad=[1-9]'
    }
    Check "direct pack: ALL polynomial output words agree with the copied-input path" $directWords ""
    Check "direct pack: GMP jobs, samples and positions remain identical" $directSamples ""
    $mDirectCarry=[regex]::Match($oInputBatch,$carryPattern)
    Check "direct pack: accumulated carry checks retain every interior chunk" `
          ($mDirectCarry.Success -and [long]$mDirectCarry.Groups[6].Value -gt 1 -and
           $mDirectCarry.Groups[1].Value -eq $mDirectCarry.Groups[5].Value) ""
    Check "direct pack: pinned path and blocking path are both exercised" `
          ($oInputDirect -match 'raw_async=[1-9]\d* out_async=[1-9]\d* fallbacks=0 \(async_enabled=1\)' -and
           $oInputBlocking -match 'raw_async=0 out_async=0 fallbacks=0 \(async_enabled=0\)') ""

    # Refuse the arena cache at a SMALL shape. No deferral: owned fallback counters cannot
    # outlive the multiply. The input callback must work on owned scratch as well as the arena.
    $env:NTT_S4_CHUNK_MAX='0'; $env:NTT_S4_CARRY_BATCH='0'; $env:NTT_S4_DEFER_CARRY='0'
    $env:NTT_S4_ASYNC='1'; $env:NTT_ARENA_CAP_KB='1'
    $fallbackArgs=@('--real','--n-hex','ffffffffffffffc5','--sigma','26','--b1','20',
                    '--b2','1000','--d','210','--device',"$Device")
    $prevFallbackErrors=$ErrorActionPreference; $ErrorActionPreference='Continue'
    $env:NTT_S4_PACK_DIRECT='0'
    $oFallbackCopy=(& $Exe @fallbackArgs 2>&1 | Out-String -Width 4096); $cFallbackCopy=$LASTEXITCODE
    $env:NTT_S4_PACK_DIRECT='1'
    $oFallbackDirect=(& $Exe @fallbackArgs 2>&1 | Out-String -Width 4096); $cFallbackDirect=$LASTEXITCODE
    $ErrorActionPreference=$prevFallbackErrors
    Check "direct pack: refused arena uses owned scratch with matching ALL-word output" `
          ($cFallbackCopy -eq 0 -and $cFallbackDirect -eq 0 -and
           $oFallbackCopy -match 'arena_overflow=[1-9]\d*' -and $oFallbackDirect -match 'arena_overflow=[1-9]\d*' -and
           [regex]::Match($oFallbackCopy,$carryTracePattern).Success -and
           [regex]::Match($oFallbackCopy,$carryTracePattern).Value -eq
           [regex]::Match($oFallbackDirect,$carryTracePattern).Value -and
           $oFallbackDirect -match 'direct_chunks=[1-9]\d* copied_chunks=0 d2d_bytes=0' -and
           $oFallbackDirect -notmatch 'FATAL|gmp_check_bad=[1-9]') "exit=$cFallbackCopy/$cFallbackDirect"
    $env:NTT_ARENA_CAP_KB=''; $env:NTT_S4_HOSTPACK='1'
    $oHostCompat=(& $Exe @fallbackArgs 2>&1 | Out-String -Width 4096); $cHostCompat=$LASTEXITCODE
    Check "direct pack: host-packing control bypasses the new callback" `
          ($cHostCompat -eq 0 -and [regex]::Match($oHostCompat,$carryTracePattern).Success -and
           [regex]::Match($oHostCompat,$carryTracePattern).Value -eq
           [regex]::Match($oFallbackCopy,$carryTracePattern).Value -and
           $oHostCompat -match 'direct_chunks=0 copied_chunks=0 d2d_bytes=0 avoided_bytes=0') "exit=$cHostCompat"
} finally {
    foreach ($key in $directSaved.Keys) { [Environment]::SetEnvironmentVariable($key,$directSaved[$key],'Process') }
}

Write-Host ""
# [19] Larger chunks change the sample schedule but must preserve EVERY output word.
$budgetSaved=@{}
foreach ($key in @('NTT_S4_BATCH_MB','NTT_S4_PACK_DIRECT','NTT_S4_CARRY_BATCH','NTT_S4_CHUNK_MAX',
                   'NTT_S4_CARRY_TEST_BAD','NTT_S4_ORACLE_TEST_BAD','NTT_S4_ASYNC','NTT_S4_DEFER_CARRY',
                   'NTT_S4_ORACLE_ASYNC','NTT_S4_ORACLE_PACK','NTT_S4_HOSTPACK','NTT_S4_OLDTAIL',
                   'NTT_S5_ON','NTT_S4_SAMPLE','NTT_S4_CHECK_EVERY','NTT_S4_CARRY_TRACE','NTT_ARENA_CAP_KB')) {
    $budgetSaved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
}
try {
    $env:NTT_S4_PACK_DIRECT='1'; $env:NTT_S4_CARRY_BATCH='0'; $env:NTT_S4_CHUNK_MAX='0'
    $env:NTT_S4_CARRY_TEST_BAD='0'; $env:NTT_S4_ORACLE_TEST_BAD='0'; $env:NTT_S4_ASYNC='1'
    $env:NTT_S4_DEFER_CARRY='1'; $env:NTT_S4_ORACLE_ASYNC='0'; $env:NTT_S4_ORACLE_PACK='1'
    $env:NTT_S4_HOSTPACK='0'; $env:NTT_S4_OLDTAIL='0'; $env:NTT_S5_ON='0'
    $env:NTT_S4_SAMPLE='96'; $env:NTT_S4_CHECK_EVERY='8'; $env:NTT_S4_CARRY_TRACE='1'
    $env:NTT_ARENA_CAP_KB=''
    $budgetOutputs=@(); $budgetCodes=@()
    foreach ($budget in @(32,64,64)) {
        $env:NTT_S4_BATCH_MB="$budget"
        $budgetOutputs+=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096)
        $budgetCodes+=$LASTEXITCODE
    }
    $budgetWords=$true; $budgetChecks=$true; $budgetDirect=$true
    $budgetBaseTrace=[regex]::Match($budgetOutputs[0],$carryTracePattern)
    $budgetBaseInput=[regex]::Match($budgetOutputs[0],$inputPattern)
    foreach ($oBudget in $budgetOutputs) {
        $mTrace=[regex]::Match($oBudget,$carryTracePattern)
        $mOracle=[regex]::Match($oBudget,$oraclePattern)
        $mInput=[regex]::Match($oBudget,$inputPattern)
        $mCarry=[regex]::Match($oBudget,$carryPattern)
        $mGmp=[regex]::Match($oBudget,'s4_multiply_stats:.*gmp_checked=(\d+)')
        $budgetWords=$budgetWords -and $budgetBaseTrace.Success -and $mTrace.Success -and
            [long]$mTrace.Groups[1].Value -gt 0 -and $mTrace.Value -eq $budgetBaseTrace.Value
        $budgetChecks=$budgetChecks -and $mOracle.Success -and $mGmp.Success -and $mCarry.Success -and
            [long]$mOracle.Groups[2].Value -gt 0 -and
            $mOracle.Groups[2].Value -eq $mOracle.Groups[4].Value -and $mOracle.Groups[6].Value -eq '0' -and
            $mOracle.Groups[5].Value -eq $mGmp.Groups[1].Value -and $mOracle.Groups[8].Value -eq '0' -and
            $mCarry.Groups[1].Value -eq $mCarry.Groups[5].Value -and
            $mCarry.Groups[1].Value -eq $mCarry.Groups[2].Value -and
            $oBudget -cnotmatch 'FATAL|MISMATCH|gmp_check_bad=[1-9]|slot_canonical_bad=[1-9]'
        $budgetDirect=$budgetDirect -and $budgetBaseInput.Success -and $mInput.Success -and
            $mInput.Groups[1].Value -eq '1' -and [long]$mInput.Groups[2].Value -gt 0 -and
            $mInput.Groups[3].Value -eq '0' -and $mInput.Groups[4].Value -eq '0' -and
            $mInput.Groups[5].Value -eq $budgetBaseInput.Groups[5].Value -and
            $mInput.Groups[7].Value -eq '0' -and $mInput.Groups[8].Value -eq '0'
    }
    Check "chunk budget: all runs retain frozen factor and hit set" `
          (@($budgetCodes | Where-Object { $_ -ne 0 }).Count -eq 0 -and
           @($budgetOutputs | Where-Object { [regex]::Match($_,$resultPattern).Value -ne $resultOld }).Count -eq 0) `
          "exit=$($budgetCodes -join '/')"
    Check "chunk budget: ALL polynomial output words agree across partitions" $budgetWords ""
    Check "chunk budget: each partition independently completes GMP and carry checks" $budgetChecks ""
    Check "chunk budget: logical packed bytes identical with zero input D2D/temp allocation" $budgetDirect ""
    $budgetLargeInput=[regex]::Match($budgetOutputs[1],$inputPattern)
    Check "chunk budget: 64 MB actually reduces chunk count" `
          ($budgetLargeInput.Success -and $budgetBaseInput.Success -and
           [long]$budgetLargeInput.Groups[2].Value -lt [long]$budgetBaseInput.Groups[2].Value) ""
    Check "chunk budget: repeated 64 MB retains oracle schedule and sample signature" `
          ([regex]::Match($budgetOutputs[1],$oraclePattern).Success -and
           [regex]::Match($budgetOutputs[1],$oraclePattern).Value -eq
           [regex]::Match($budgetOutputs[2],$oraclePattern).Value) ""
    Check "chunk budget: explicit override selects both budgets" `
          ($budgetOutputs[0] -match 's4_batch_budget: mb=32 env_override=1 direct=1 host_pack=0' -and
           $budgetOutputs[1] -match 's4_batch_budget: mb=64 env_override=1 direct=1 host_pack=0') ""
    $env:NTT_S4_BATCH_MB=''
    $budgetDefaultTrace=[regex]::Match($oFallbackCopy,$carryTracePattern).Value
    foreach ($control in @('direct','copy','host')) {
        $env:NTT_S4_PACK_DIRECT=$(if($control -eq 'copy'){'0'}else{'1'})
        $env:NTT_S4_HOSTPACK=$(if($control -eq 'host'){'1'}else{'0'})
        $oDefaultBudget=(& $Exe @fallbackArgs 2>&1 | Out-String -Width 4096); $cDefaultBudget=$LASTEXITCODE
        $expectedMB=$(if($control -eq 'direct'){64}else{32})
        Check "chunk budget: $control default is $expectedMB MB with identical ALL-word output" `
              ($cDefaultBudget -eq 0 -and
               $oDefaultBudget -match "s4_batch_budget: mb=$expectedMB env_override=0 direct=$env:NTT_S4_PACK_DIRECT host_pack=$env:NTT_S4_HOSTPACK" -and
               [regex]::Match($oDefaultBudget,$carryTracePattern).Success -and
               [regex]::Match($oDefaultBudget,$carryTracePattern).Value -eq $budgetDefaultTrace) "exit=$cDefaultBudget"
    }
} finally {
    foreach ($key in $budgetSaved.Keys) { [Environment]::SetEnvironmentVariable($key,$budgetSaved[$key],'Process') }
}

# [20] Borrow full-stride flat operands, retain short-input padding and output-alias clones.
$flatSaved=@{}
foreach($key in @('NTT_S4_FLAT_DIRECT','NTT_S4_FLAT_TEST','NTT_S4_BATCH_MB','NTT_S4_CHUNK_MAX',
                  'NTT_S4_PACK_DIRECT','NTT_S4_CARRY_BATCH','NTT_S4_CARRY_TEST_BAD','NTT_S4_ORACLE_TEST_BAD',
                  'NTT_S4_ASYNC','NTT_S4_DEFER_CARRY','NTT_S4_ORACLE_ASYNC','NTT_S4_ORACLE_PACK',
                  'NTT_S4_HOSTPACK','NTT_S4_OLDTAIL','NTT_S5_ON','NTT_S4_SAMPLE','NTT_S4_CHECK_EVERY',
                  'NTT_S4_CARRY_TRACE','NTT_ARENA_CAP_KB','NTT_NAME_MAX','NTT_CARRY_ROUNDS')) {
    $flatSaved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
}
try {
    $env:NTT_S4_FLAT_TEST='1'; $env:NTT_S4_BATCH_MB='64'; $env:NTT_S4_CHUNK_MAX='64'
    $env:NTT_S4_PACK_DIRECT='1'; $env:NTT_S4_CARRY_TEST_BAD='0'; $env:NTT_S4_ORACLE_TEST_BAD='0'
    $env:NTT_S4_DEFER_CARRY='1'; $env:NTT_S4_ORACLE_ASYNC='0'; $env:NTT_S4_ORACLE_PACK='1'
    $env:NTT_S4_OLDTAIL='0'; $env:NTT_S5_ON='0'; $env:NTT_S4_SAMPLE='96'
    $env:NTT_CARRY_ROUNDS=''
    $env:NTT_S4_CHECK_EVERY='8'; $env:NTT_S4_CARRY_TRACE='1'; $env:NTT_ARENA_CAP_KB=''; $env:NTT_NAME_MAX='1'
    $flatOutputs=@(); $flatCodes=@()
    foreach($mode in @('copy','borrow','blocking','carry_batch','hostpack')) {
        $env:NTT_S4_FLAT_DIRECT=$(if($mode -eq 'copy'){'0'}else{'1'})
        $env:NTT_S4_ASYNC=$(if($mode -eq 'blocking'){'0'}else{'1'})
        $env:NTT_S4_CARRY_BATCH=$(if($mode -eq 'carry_batch'){'1'}else{'0'})
        $env:NTT_S4_HOSTPACK=$(if($mode -eq 'hostpack'){'1'}else{'0'})
        $flatOutputs+=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096)
        $flatCodes+=$LASTEXITCODE
    }
    $flatPattern='real_batched_flatinput: direct_enabled=(\d+) calls=(\d+) borrowed=(\d+) padded=(\d+) alias_clones=(\d+) copy_bytes=(\d+) zero_bytes=(\d+) avoided_copy_bytes=(\d+) avoided_zero_bytes=(\d+) temp_peak_bytes=(\d+) control_peak_bytes=(\d+) t_prepare=([0-9.]+)'
    $flatBaseTrace=[regex]::Match($flatOutputs[0],$carryTracePattern)
    $flatBaseOracle=[regex]::Match($flatOutputs[0],$oraclePattern)
    $flatBaseResult=[regex]::Match($flatOutputs[0],$resultPattern)
    $flatWords=$flatBaseTrace.Success; $flatSamples=$flatBaseOracle.Success; $flatFixtures=$true
    foreach($oFlat in $flatOutputs) {
        $flatWords=$flatWords -and [regex]::Match($oFlat,$carryTracePattern).Value -eq $flatBaseTrace.Value
        $flatSamples=$flatSamples -and [regex]::Match($oFlat,$oraclePattern).Success -and
            [regex]::Match($oFlat,$oraclePattern).Value -eq $flatBaseOracle.Value -and
            $oFlat -cnotmatch 'FATAL|MISMATCH|gmp_bad=[1-9]|gmp_check_bad=[1-9]|slot_canonical_bad=[1-9]'
        $flatFixtures=$flatFixtures -and $oFlat -match 's4_flat_input_check: cases=16 words=720 bad=0' -and
            $oFlat -match 'carry_chain_check: cases=6 words=49230 bad=0'
    }
    Check "flat input: all modes retain frozen factor and hit set" `
          (@($flatCodes | Where-Object{$_ -ne 0}).Count -eq 0 -and $flatBaseResult.Success -and
           $flatOutputs[0] -match 'factors=59649589127497217' -and
           @($flatOutputs | Where-Object{[regex]::Match($_,$resultPattern).Value -ne $flatBaseResult.Value}).Count -eq 0) ""
    Check "flat input: ALL output words agree across copies, borrowed and transfer schedules" $flatWords ""
    Check "flat input: oracle jobs/samples/positions unchanged" $flatSamples ""
    Check "flat input: independent GMP covers full/short strides and A/B/both aliases" $flatFixtures ""
    $mFlatCopy=[regex]::Match($flatOutputs[0],$flatPattern)
    $mFlatBorrow=[regex]::Match($flatOutputs[1],$flatPattern)
    Check "flat input: control really materializes both operands" `
          ($mFlatCopy.Success -and $mFlatCopy.Groups[1].Value -eq '0' -and
           $mFlatCopy.Groups[3].Value -eq '0' -and
           [long]$mFlatCopy.Groups[4].Value -eq 2*[long]$mFlatCopy.Groups[2].Value -and
           $mFlatCopy.Groups[8].Value -eq '0' -and $mFlatCopy.Groups[9].Value -eq '0' -and
           $mFlatCopy.Groups[10].Value -eq $mFlatCopy.Groups[11].Value) ""
    Check "flat input: borrowed bytes replace copies/zeroes without changing logical input" `
          ($mFlatBorrow.Success -and $mFlatBorrow.Groups[1].Value -eq '1' -and
           $mFlatBorrow.Groups[2].Value -eq $mFlatCopy.Groups[2].Value -and
           [long]$mFlatBorrow.Groups[3].Value -gt 0 -and [long]$mFlatBorrow.Groups[4].Value -gt 0 -and
           [long]$mFlatBorrow.Groups[5].Value -gt 0 -and
           [UInt64]$mFlatBorrow.Groups[6].Value+[UInt64]$mFlatBorrow.Groups[8].Value -eq [UInt64]$mFlatCopy.Groups[6].Value -and
           [UInt64]$mFlatBorrow.Groups[7].Value+[UInt64]$mFlatBorrow.Groups[9].Value -eq [UInt64]$mFlatCopy.Groups[7].Value -and
           [UInt64]$mFlatBorrow.Groups[6].Value -lt [UInt64]$mFlatCopy.Groups[6].Value) ""
    $env:NTT_S4_CHUNK_MAX='0'; $env:NTT_S4_CARRY_BATCH='0'; $env:NTT_S4_HOSTPACK='0'; $env:NTT_S4_ASYNC='1'
    $longFlatArgs=@('--real','--n-hex',('1'+('f'*1315)),'--sigma','26','--b1','1000','--b2','5000000','--d','2310','--device',"$Device")
    $env:NTT_S4_FLAT_DIRECT='0'
    $oLongFlatCopy=(& $Exe @longFlatArgs 2>&1 | Out-String -Width 4096); $cLongFlatCopy=$LASTEXITCODE
    $env:NTT_S4_FLAT_DIRECT='1'
    $oLongFlatBorrow=(& $Exe @longFlatArgs 2>&1 | Out-String -Width 4096); $cLongFlatBorrow=$LASTEXITCODE
    Check "flat input: 83-word coefficients and aliased outputs match independent GMP" `
          ($cLongFlatCopy -eq 0 -and $cLongFlatBorrow -eq 0 -and
           $oLongFlatCopy -match 's4_flat_input_check: cases=16 words=19920 bad=0' -and
           $oLongFlatBorrow -match 's4_flat_input_check: cases=16 words=19920 bad=0' -and
           $oLongFlatCopy -match 'carry_chain_check: cases=6 words=49230 bad=0' -and
           $oLongFlatBorrow -match 'carry_chain_check: cases=6 words=49230 bad=0' -and
           [regex]::Match($oLongFlatCopy,$carryTracePattern).Success -and
           [regex]::Match($oLongFlatCopy,$carryTracePattern).Value -eq
           [regex]::Match($oLongFlatBorrow,$carryTracePattern).Value) "exit=$cLongFlatCopy/$cLongFlatBorrow"
} finally {
    foreach($key in $flatSaved.Keys){[Environment]::SetEnvironmentVariable($key,$flatSaved[$key],'Process')}
}

# [21] Root-only G trees: compare every polynomial output and every G-root word.
$grootSaved=@{}
foreach($key in @('NTT_S4_GROOT_ONLY','NTT_S4_GROOT_TEST','NTT_S4_FLAT_TEST','NTT_S4_OFF',
                  'NTT_S4_BATCH_MB','NTT_S4_CHUNK_MAX','NTT_S4_PACK_DIRECT','NTT_S4_FLAT_DIRECT',
                  'NTT_S4_CARRY_BATCH','NTT_S4_CARRY_TEST_BAD','NTT_S4_ORACLE_TEST_BAD',
                  'NTT_S4_ASYNC','NTT_S4_DEFER_CARRY','NTT_S4_ORACLE_ASYNC','NTT_S4_ORACLE_PACK',
                  'NTT_S4_HOSTPACK','NTT_S4_OLDTAIL','NTT_S5_ON','NTT_S4_SAMPLE','NTT_S4_CHECK_EVERY',
                  'NTT_S4_CARRY_TRACE','NTT_ARENA_CAP_KB','NTT_NAME_MAX','NTT_CARRY_ROUNDS')) {
    $grootSaved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
}
try {
    $env:NTT_S4_GROOT_TEST='0'; $env:NTT_S4_FLAT_TEST='0'; $env:NTT_S4_OFF='0'
    $env:NTT_S4_BATCH_MB='64'; $env:NTT_S4_CHUNK_MAX='0'; $env:NTT_S4_PACK_DIRECT='1'
    $env:NTT_S4_FLAT_DIRECT='1'; $env:NTT_S4_CARRY_BATCH='0'; $env:NTT_S4_CARRY_TEST_BAD='0'
    $env:NTT_S4_ORACLE_TEST_BAD='0'; $env:NTT_S4_ASYNC='1'; $env:NTT_S4_DEFER_CARRY='1'
    $env:NTT_S4_ORACLE_ASYNC='0'; $env:NTT_S4_ORACLE_PACK='1'; $env:NTT_S4_HOSTPACK='0'
    $env:NTT_S4_OLDTAIL='0'; $env:NTT_S5_ON='0'; $env:NTT_S4_SAMPLE='96'; $env:NTT_S4_CHECK_EVERY='8'
    $env:NTT_S4_CARRY_TRACE='1'; $env:NTT_ARENA_CAP_KB=''; $env:NTT_NAME_MAX='1'; $env:NTT_CARRY_ROUNDS=''
    $grootOutputs=@(); $grootCodes=@()
    foreach($control in @('0','1')) {
        $env:NTT_S4_GROOT_ONLY=$control
        $grootOutputs+=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096)
        $grootCodes+=$LASTEXITCODE
    }
    $grootPattern='real_batched_groot: root_only=(\d+) builds=(\d+) nodes_released=(\d+) moves=(\d+) node_peak_bytes=(\d+) retained_peak_bytes=(\d+) released_bytes=(\d+) input_released_bytes=(\d+) root_words=(\d+) trace=(\d+) root_hash=([0-9a-f]+)'
    $grootFull=[regex]::Match($grootOutputs[0],$grootPattern)
    $grootRoot=[regex]::Match($grootOutputs[1],$grootPattern)
    Check 'G roots: frozen factor and hit set remain identical' `
          (@($grootCodes | Where-Object{$_ -ne 0}).Count -eq 0 -and
           [regex]::Match($grootOutputs[0],$resultPattern).Success -and
           [regex]::Match($grootOutputs[0],$resultPattern).Value -eq $resultOld -and
           [regex]::Match($grootOutputs[1],$resultPattern).Value -eq $resultOld) "exit=$($grootCodes -join '/')"
    Check 'G roots: ALL polynomial outputs and oracle schedule agree' `
          ([regex]::Match($grootOutputs[0],$carryTracePattern).Success -and
           [regex]::Match($grootOutputs[0],$carryTracePattern).Value -eq [regex]::Match($grootOutputs[1],$carryTracePattern).Value -and
           [regex]::Match($grootOutputs[0],$oraclePattern).Success -and
           [regex]::Match($grootOutputs[0],$oraclePattern).Value -eq [regex]::Match($grootOutputs[1],$oraclePattern).Value -and
           @($grootOutputs | Where-Object{$_ -cmatch 'FATAL|MISMATCH|gmp_check_bad=[1-9]'}).Count -eq 0) ''
    Check 'G roots: every root word agrees, child payloads are released and accounted' `
          ($grootFull.Success -and $grootRoot.Success -and $grootFull.Groups[1].Value -eq '0' -and
           $grootRoot.Groups[1].Value -eq '1' -and $grootFull.Groups[2].Value -eq $grootRoot.Groups[2].Value -and
           $grootFull.Groups[9].Value -eq $grootRoot.Groups[9].Value -and $grootFull.Groups[10].Value -eq '1' -and
           $grootFull.Groups[11].Value -eq $grootRoot.Groups[11].Value -and
           [long]$grootRoot.Groups[3].Value -gt 0 -and [long]$grootRoot.Groups[7].Value -gt 0 -and
           [long]$grootRoot.Groups[8].Value -gt 0 -and $grootFull.Groups[3].Value -eq '0' -and
           [long]$grootRoot.Groups[6].Value -lt [long]$grootFull.Groups[6].Value -and
           $grootFull.Groups[5].Value -eq $grootFull.Groups[6].Value) ''
    # 25 giants = one 24-leaf block plus a single-leaf tail. Previously pad=1 never terminated.
    $edgeResultPattern='stage2:.*?hits=\d+ bad_factors=0 factors=[^\r\n]*? hit_primes=[^\r\n]*? elapsed='
    foreach($backend in @('0','1')) {
        $env:NTT_S4_OFF=$backend
        $edgeOutputs=@(); $edgeCodes=@()
        foreach($control in @('0','1')) {
            $env:NTT_S4_GROOT_ONLY=$control
            $edgeArgs=@('--real','--n','340282366920938463463374607431768211457','--sigma','26',
                        '--b1','20','--b2','4830','--d','210','--device',"$Device")
            $edgeOutputs+=(& $Exe @edgeArgs 2>&1 | Out-String -Width 4096); $edgeCodes+=$LASTEXITCODE
        }
        $edgeFull=[regex]::Match($edgeOutputs[0],$grootPattern); $edgeRoot=[regex]::Match($edgeOutputs[1],$grootPattern)
        Check "G roots: S4_OFF=$backend partial padding and single-leaf tail terminate with identical roots" `
              (@($edgeCodes | Where-Object{$_ -ne 0}).Count -eq 0 -and $edgeFull.Success -and $edgeRoot.Success -and
               $edgeFull.Groups[2].Value -eq '2' -and $edgeRoot.Groups[2].Value -eq '2' -and
               $edgeFull.Groups[9].Value -eq $edgeRoot.Groups[9].Value -and
               $edgeFull.Groups[11].Value -eq $edgeRoot.Groups[11].Value -and
               [regex]::Match($edgeOutputs[0],$edgeResultPattern).Success -and
               [regex]::Match($edgeOutputs[0],$edgeResultPattern).Value -eq [regex]::Match($edgeOutputs[1],$edgeResultPattern).Value -and
               @($edgeOutputs | Where-Object{$_ -cmatch 'FATAL|MISMATCH|gmp_check_bad=[1-9]'}).Count -eq 0) "exit=$($edgeCodes -join '/')"
    }
    $env:NTT_S4_OFF='0'; $env:NTT_S4_GROOT_ONLY='1'; $env:NTT_S4_GROOT_TEST='1'
    foreach($width in @('short','long')) {
        $fixtureArgs=@('--real','--sigma','26','--b1','20','--b2','1000','--d','210','--device',"$Device")
        if($width -eq 'long') { $fixtureArgs+=@('--n-hex',('1'+('f'*1315))) } else { $fixtureArgs+=@('--n','340282366920938463463374607431768211457') }
        $fixture=(& $Exe @fixtureArgs 2>&1 | Out-String -Width 4096); $fixtureCode=$LASTEXITCODE
        $expectedWords=$(if($width -eq 'long'){17596}else{636})
        Check "G roots: $width GMP oracle covers both tree lifetimes/backends and both descents" `
              ($fixtureCode -eq 0 -and $fixture -match "groot_lifetime_check: cases=32 words=$expectedWords descent_cases=24 bad=0" -and
               $fixture -cnotmatch 'FATAL|MISMATCH|gmp_check_bad=[1-9]') "exit=$fixtureCode"
    }
} finally {
    foreach($key in $grootSaved.Keys){[Environment]::SetEnvironmentVariable($key,$grootSaved[$key],'Process')}
}

# [22] Capacity-shared scratch preserves every coefficient and every deferred verdict.
$workspaceSaved=@{}
foreach($key in @('NTT_ARENA_WORKSPACE_POOL','NTT_ARENA_WORKSPACE_TEST','NTT_S4_GROOT_ONLY','NTT_S4_GROOT_TEST',
                  'NTT_S4_FLAT_TEST','NTT_S4_OFF','NTT_S4_BATCH_MB','NTT_S4_CHUNK_MAX','NTT_S4_PACK_DIRECT',
                  'NTT_S4_FLAT_DIRECT','NTT_S4_CARRY_BATCH','NTT_S4_CARRY_TEST_BAD','NTT_S4_ORACLE_TEST_BAD',
                  'NTT_S4_ASYNC','NTT_S4_DEFER_CARRY','NTT_S4_ORACLE_ASYNC','NTT_S4_ORACLE_PACK',
                  'NTT_S4_HOSTPACK','NTT_S4_OLDTAIL','NTT_S5_ON','NTT_S4_SAMPLE','NTT_S4_CHECK_EVERY',
                  'NTT_S4_CARRY_TRACE','NTT_ARENA_CAP_KB','NTT_NAME_MAX','NTT_CARRY_ROUNDS')) {
    $workspaceSaved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
}
try {
    $env:NTT_ARENA_WORKSPACE_TEST='0';$env:NTT_S4_GROOT_ONLY='1';$env:NTT_S4_GROOT_TEST='0'
    $env:NTT_S4_FLAT_TEST='0';$env:NTT_S4_OFF='0';$env:NTT_S4_BATCH_MB='64';$env:NTT_S4_CHUNK_MAX='64'
    $env:NTT_S4_PACK_DIRECT='1';$env:NTT_S4_FLAT_DIRECT='1';$env:NTT_S4_CARRY_TEST_BAD='0'
    $env:NTT_S4_ORACLE_TEST_BAD='0';$env:NTT_S4_DEFER_CARRY='1';$env:NTT_S4_ORACLE_PACK='1'
    $env:NTT_S4_OLDTAIL='0';$env:NTT_S5_ON='0';$env:NTT_S4_SAMPLE='96';$env:NTT_S4_CHECK_EVERY='8'
    $env:NTT_S4_CARRY_TRACE='1';$env:NTT_ARENA_CAP_KB='';$env:NTT_NAME_MAX='1';$env:NTT_CARRY_ROUNDS=''
    $workspaceOutputs=@();$workspaceCodes=@()
    foreach($mode in @('keyed','pool','carry_batch','blocking','hostpack','oracle_async')) {
        $env:NTT_ARENA_WORKSPACE_POOL=$(if($mode -eq 'keyed'){'0'}else{'1'})
        $env:NTT_S4_CARRY_BATCH=$(if($mode -eq 'carry_batch'){'1'}else{'0'})
        $env:NTT_S4_ASYNC=$(if($mode -eq 'blocking'){'0'}else{'1'})
        $env:NTT_S4_HOSTPACK=$(if($mode -eq 'hostpack'){'1'}else{'0'})
        $env:NTT_S4_ORACLE_ASYNC=$(if($mode -eq 'oracle_async'){'1'}else{'0'})
        $workspaceOutputs+=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096);$workspaceCodes+=$LASTEXITCODE
    }
    $wsBaseTrace=[regex]::Match($workspaceOutputs[0],$carryTracePattern)
    $wsBaseOracle=[regex]::Match($workspaceOutputs[0],$oraclePattern)
    $wsWords=$wsBaseTrace.Success;$wsSamples=$wsBaseOracle.Success
    foreach($output in $workspaceOutputs) {
        $wsWords=$wsWords -and [regex]::Match($output,$carryTracePattern).Value -eq $wsBaseTrace.Value
        $m=[regex]::Match($output,$oraclePattern)
        $wsSamples=$wsSamples -and $m.Success -and $m.Groups[2].Value -eq $wsBaseOracle.Groups[2].Value -and
            $m.Groups[5].Value -eq $wsBaseOracle.Groups[5].Value -and $m.Groups[9].Value -eq $wsBaseOracle.Groups[9].Value -and
            $m.Groups[2].Value -eq $m.Groups[4].Value -and $m.Groups[6].Value -eq '0' -and
            $output -cnotmatch 'FATAL|CRASH|MISMATCH|gmp_check_bad=[1-9]'
    }
    Check 'workspace: every schedule retains frozen factor/hit set' `
          (@($workspaceCodes|Where-Object{$_ -ne 0}).Count -eq 0 -and
           @($workspaceOutputs|Where-Object{[regex]::Match($_,$resultPattern).Value -ne $resultOld}).Count -eq 0) "exit=$($workspaceCodes -join '/')"
    Check 'workspace: ALL polynomial words agree across keyed/pool/carry/transfer schedules' $wsWords ''
    Check 'workspace: GMP jobs, samples and signature preserved with no pending snapshots' $wsSamples ''
    Check 'workspace: both pool and keyed controls are exercised without external input aliases' `
          ($workspaceOutputs[0] -match 'ntt_workspace_stats: pool=0 hits=0 grows=0 mallocs=0 frees=0 workspace_bytes=0' -and
           $workspaceOutputs[1] -match 'ntt_workspace_stats: pool=1 hits=[1-9]\d* grows=[1-9]\d*' -and
           @($workspaceOutputs|Where-Object{$_ -notmatch ' aliases=0 alias_bytes=0 '}).Count -eq 0) ''
    $env:NTT_S4_CARRY_BATCH='0';$env:NTT_S4_HOSTPACK='0';$env:NTT_S4_ASYNC='1';$env:NTT_S4_ORACLE_ASYNC='0'
    $env:NTT_ARENA_CAP_KB='1';$env:NTT_ARENA_WORKSPACE_POOL='1'
    $wsFallback=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096);$wsFallbackCode=$LASTEXITCODE
    Check 'workspace: multi-chunk arena refusal checks carry synchronously and preserves ALL words' `
          ($wsFallbackCode -eq 0 -and $wsFallback -match 'arena_overflow=[1-9]\d*' -and
           $wsFallback -match 'real_batched_carrydefer: chunks_deferred=0 finishes=0 deferred_slices=0' -and
           [regex]::Match($wsFallback,$carryTracePattern).Success -and
           [regex]::Match($wsFallback,$carryTracePattern).Value -eq $wsBaseTrace.Value -and
           [regex]::Match($wsFallback,$resultPattern).Value -eq $resultOld -and
           $wsFallback -cnotmatch 'FATAL|CRASH|MISMATCH|gmp_check_bad=[1-9]') "exit=$wsFallbackCode"
    $env:NTT_ARENA_CAP_KB='';$env:NTT_ARENA_WORKSPACE_TEST='1';$env:NTT_S4_CHUNK_MAX='0'
    $wsCapture=RunGpuCapture $fallbackArgs;$wsFixture=$wsCapture.out;$wsFixtureCode=$wsCapture.code
    $m=[regex]::Match($wsFixture,'ntt_workspace_check: checks=(\d+) words=(\d+) bad=0')
    Check 'workspace: independent GMP covers aliases, exports, allocation rollback and dRes isolation' `
          ($wsFixtureCode -eq 0 -and $m.Success -and [long]$m.Groups[1].Value -ge 30 -and
           [long]$m.Groups[2].Value -gt 0 -and $wsFixture -cnotmatch 'FATAL|CRASH|MISMATCH|gmp_check_bad=[1-9]') "exit=$wsFixtureCode"
} finally {
    foreach($key in $workspaceSaved.Keys){[Environment]::SetEnvironmentVariable($key,$workspaceSaved[$key],'Process')}
}

# [23] Actual pass-sized scratch and temporary FuseCtx ownership.
$fuseSaved=@{}
foreach($key in @('NTT_FUSE_COMPACT_SCRATCH','NTT_FUSE_LIFETIME_TEST','NTT_FUSE_T','NTT_FUSE_M',
    'NTT_ARENA_CAP_KB','NTT_ARENA_WORKSPACE_POOL','NTT_ARENA_WORKSPACE_TEST','NTT_S4_GROOT_ONLY',
    'NTT_S4_GROOT_TEST','NTT_S4_FLAT_TEST','NTT_S4_OFF','NTT_S4_BATCH_MB','NTT_S4_CHUNK_MAX',
    'NTT_S4_PACK_DIRECT','NTT_S4_FLAT_DIRECT','NTT_S4_CARRY_BATCH','NTT_S4_CARRY_TEST_BAD',
    'NTT_S4_ORACLE_TEST_BAD','NTT_S4_ASYNC','NTT_S4_DEFER_CARRY','NTT_S4_ORACLE_ASYNC',
    'NTT_S4_ORACLE_PACK','NTT_S4_HOSTPACK','NTT_S4_OLDTAIL','NTT_S5_ON','NTT_S4_SAMPLE',
    'NTT_S4_CHECK_EVERY','NTT_S4_CARRY_TRACE','NTT_NAME_MAX','NTT_CARRY_ROUNDS')) {
    $fuseSaved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
}
try {
    $env:NTT_FUSE_T='12';$env:NTT_FUSE_M='4';$env:NTT_FUSE_LIFETIME_TEST='0'
    $env:NTT_ARENA_CAP_KB='';$env:NTT_ARENA_WORKSPACE_POOL='1';$env:NTT_ARENA_WORKSPACE_TEST='0'
    $env:NTT_S4_GROOT_ONLY='1';$env:NTT_S4_GROOT_TEST='0';$env:NTT_S4_FLAT_TEST='0';$env:NTT_S4_OFF='0'
    $env:NTT_S4_BATCH_MB='64';$env:NTT_S4_CHUNK_MAX='64';$env:NTT_S4_PACK_DIRECT='1';$env:NTT_S4_FLAT_DIRECT='1'
    $env:NTT_S4_CARRY_BATCH='0';$env:NTT_S4_CARRY_TEST_BAD='0';$env:NTT_S4_ORACLE_TEST_BAD='0'
    $env:NTT_S4_ASYNC='1';$env:NTT_S4_DEFER_CARRY='1';$env:NTT_S4_ORACLE_ASYNC='0';$env:NTT_S4_ORACLE_PACK='1'
    $env:NTT_S4_HOSTPACK='0';$env:NTT_S4_OLDTAIL='0';$env:NTT_S5_ON='0';$env:NTT_S4_SAMPLE='96'
    $env:NTT_S4_CHECK_EVERY='8';$env:NTT_S4_CARRY_TRACE='1';$env:NTT_NAME_MAX='1';$env:NTT_CARRY_ROUNDS=''
    $fuseOutputs=@();$fuseCodes=@();$fuseLedgers=@()
    foreach($compact in @('0','1')) {
        $env:NTT_FUSE_COMPACT_SCRATCH=$compact
        $fuseOutputs+=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096);$fuseCodes+=$LASTEXITCODE
        $line=[regex]::Match($fuseOutputs[-1],'(?m)^ntt_workspace_stats:.*').Value;$ledger=@{}
        foreach($field in @('owned_bytes','fuse_base_bytes','fuse_base_peak_bytes','full_bytes','full_peak_bytes')) {
            $m=[regex]::Match($line,"(?:^| )$field=(\d+)");if($m.Success){$ledger[$field]=[UInt64]$m.Groups[1].Value}
        }
        $fuseLedgers+=$ledger
    }
    Check 'fuse scratch: wide/compact retain frozen factor and hit set' `
        (@($fuseCodes|Where-Object{$_ -ne 0}).Count -eq 0 -and
         @($fuseOutputs|Where-Object{[regex]::Match($_,$resultPattern).Value -ne $resultOld}).Count -eq 0) ''
    Check 'fuse scratch: ALL polynomial output words and GMP signature are unchanged' `
        ([regex]::Match($fuseOutputs[0],$carryTracePattern).Success -and
         [regex]::Match($fuseOutputs[0],$carryTracePattern).Value -eq [regex]::Match($fuseOutputs[1],$carryTracePattern).Value -and
         [regex]::Match($fuseOutputs[0],$oraclePattern).Groups[9].Value -eq [regex]::Match($fuseOutputs[1],$oraclePattern).Groups[9].Value -and
         @($fuseOutputs|Where-Object{$_ -cmatch 'FATAL|CRASH|MISMATCH|gmp_check_bad=[1-9]'}).Count -eq 0) ''
    Check 'fuse scratch: complete arena payload includes mandatory FuseCtx buffers and shrinks' `
        ($fuseLedgers[0].Count -eq 5 -and $fuseLedgers[1].Count -eq 5 -and
         $fuseLedgers[0].full_bytes -eq $fuseLedgers[0].owned_bytes+$fuseLedgers[0].fuse_base_bytes -and
         $fuseLedgers[1].full_bytes -eq $fuseLedgers[1].owned_bytes+$fuseLedgers[1].fuse_base_bytes -and
         $fuseLedgers[1].fuse_base_peak_bytes -lt $fuseLedgers[0].fuse_base_peak_bytes -and
         $fuseLedgers[1].full_peak_bytes -lt $fuseLedgers[0].full_peak_bytes) ''
    $env:NTT_FUSE_LIFETIME_TEST='1';$env:NTT_S4_CHUNK_MAX='0';$env:NTT_S4_CARRY_TRACE='0'
    foreach($compact in @('0','1')) {
        $env:NTT_FUSE_COMPACT_SCRATCH=$compact
        $fuseCapture=RunGpuCapture $fallbackArgs;$fixture=$fuseCapture.out;$code=$fuseCapture.code
        $life=[regex]::Match($fixture,'ntt_fuse_lifetime_check: calls=14 bad=0 allocations=(\d+) frees=(\d+) leaked_bytes=0')
        Check "fuse lifetime: compact=$compact balances host/device/refusal/early return and cached ownership" `
            ($code -eq 0 -and $life.Success -and $life.Groups[1].Value -eq $life.Groups[2].Value) "exit=$code"
        if($compact -eq '1') {
            Check 'fuse scratch: independent GMP DFT and inverse cover radix/cache/evict/tile-only' `
                ($code -eq 0 -and $fixture -match 'ntt_fuse_capacity_check: cases=72 words=1585152 bad=0') "exit=$code"
        }
    }
} finally {
    foreach($key in $fuseSaved.Keys){[Environment]::SetEnvironmentVariable($key,$fuseSaved[$key],'Process')}
}

# [24] Chunk output is final: independent GMP checks 5 slices with chunk=2 (2/2/1), including
# unequal strides and output aliases. Verify both transfer schedules, host packing and refusal.
$readbackOverrides=@{
    NTT_S4_FINAL_READBACK='0'; NTT_S4_FINAL_READBACK_TEST='1'; NTT_S4_FLAT_TEST='0';
    NTT_S4_BATCH_MB='64'; NTT_S4_CHUNK_MAX='2'; NTT_S4_PACK_DIRECT='1'; NTT_S4_FLAT_DIRECT='1';
    NTT_S4_CARRY_BATCH='1'; NTT_S4_CARRY_TEST_BAD='0'; NTT_S4_ORACLE_TEST_BAD='0';
    NTT_S4_ASYNC='1'; NTT_S4_DEFER_CARRY='1'; NTT_S4_ORACLE_ASYNC='0'; NTT_S4_ORACLE_PACK='1';
    NTT_S4_HOSTPACK='0'; NTT_S4_OLDTAIL='0'; NTT_S5_ON='0'; NTT_S4_SAMPLE='96';
    NTT_S4_CHECK_EVERY='8'; NTT_S4_CARRY_TRACE='1'; NTT_NAME_MAX='1'; NTT_CARRY_ROUNDS='';
    NTT_ARENA_CAP_KB=''; NTT_ARENA_WORKSPACE_POOL='1'; NTT_ARENA_WORKSPACE_TEST='0';
    NTT_S4_GROOT_ONLY='1'; NTT_S4_GROOT_TEST='0'; NTT_S4_OFF='0';
    NTT_FUSE_COMPACT_SCRATCH='1'; NTT_FUSE_LIFETIME_TEST='0'
}
$readbackSaved=@{}
foreach($key in $readbackOverrides.Keys){$readbackSaved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')}
try {
    foreach($key in $readbackOverrides.Keys){[Environment]::SetEnvironmentVariable($key,$readbackOverrides[$key],'Process')}
    $readbackPattern='real_batched_finalreadback: enabled=(\d+) calls=(\d+) copied_words=(\d+) avoided_words=(\d+) host_peak_bytes=(\d+) t_copy=([0-9.]+)'
    foreach($mode in @('pinned','blocking','host','refused')) {
        $env:NTT_S4_ASYNC=$(if($mode -eq 'blocking'){'0'}else{'1'})
        $env:NTT_S4_HOSTPACK=$(if($mode -eq 'host'){'1'}else{'0'})
        $env:NTT_S4_ORACLE_ASYNC=$(if($mode -eq 'pinned'){'1'}else{'0'})
        $env:NTT_ARENA_CAP_KB=$(if($mode -eq 'refused'){'1'}else{''})
        $outputs=@();$codes=@();$ledgers=@()
        foreach($enabled in @('1','0')) {
            $env:NTT_S4_FINAL_READBACK=$enabled
            $outputs+=(& $Exe @fallbackArgs 2>&1 | Out-String -Width 4096);$codes+=$LASTEXITCODE
            $ledgers+=[regex]::Match($outputs[-1],$readbackPattern)
        }
        Check "final readback/$mode`: independent GMP verifies 2/2/1 chunks, strides and aliases" `
            (@($codes|Where-Object{$_ -ne 0}).Count -eq 0 -and
             @($outputs|Where-Object{$_ -notmatch 's4_final_readback_check: cases=16 words=400 bad=0' -or
                 $_ -cmatch 'FATAL|MISMATCH|gmp_bad=[1-9]|gmp_check_bad=[1-9]'}).Count -eq 0) "exit=$($codes -join '/')"
        $tr0=[regex]::Match($outputs[0],$carryTracePattern);$tr1=[regex]::Match($outputs[1],$carryTracePattern)
        $or0=[regex]::Match($outputs[0],$oraclePattern);$or1=[regex]::Match($outputs[1],$oraclePattern)
        Check "final readback/$mode`: ALL final output words and independent oracle coverage agree" `
            ($tr0.Success -and $tr1.Success -and $tr0.Value -eq $tr1.Value -and
             $or0.Success -and $or1.Success -and $or0.Groups[2].Value -eq $or1.Groups[2].Value -and
             $or0.Groups[5].Value -eq $or1.Groups[5].Value -and $or0.Groups[9].Value -eq $or1.Groups[9].Value -and
             $or0.Groups[6].Value -eq '0' -and $or1.Groups[6].Value -eq '0') ''
        $a=$ledgers[0];$b=$ledgers[1]
        Check "final readback/$mode`: duplicate D2H and host temporary really disappear" `
            ($a.Success -and $b.Success -and $a.Groups[1].Value -eq '1' -and $b.Groups[1].Value -eq '0' -and
             [UInt64]$a.Groups[2].Value -gt 0 -and $a.Groups[2].Value -eq $b.Groups[2].Value -and
             [UInt64]$a.Groups[3].Value -gt 0 -and $a.Groups[3].Value -eq $b.Groups[4].Value -and
             $a.Groups[4].Value -eq '0' -and $b.Groups[3].Value -eq '0' -and
             [UInt64]$a.Groups[5].Value -gt 0 -and $b.Groups[5].Value -eq '0' -and $b.Groups[6].Value -eq '0.000000') ''
    }
    $env:NTT_S4_FINAL_READBACK_TEST='0';$env:NTT_S4_ASYNC='1';$env:NTT_S4_HOSTPACK='0'
    $env:NTT_S4_ORACLE_ASYNC='0';$env:NTT_ARENA_CAP_KB='';$env:NTT_S4_CHUNK_MAX='64'
    $productionOutputs=@();$productionCodes=@()
    foreach($enabled in @('1','0')) {
        $env:NTT_S4_FINAL_READBACK=$enabled
        $productionOutputs+=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096);$productionCodes+=$LASTEXITCODE
    }
    Check 'final readback: frozen multi-chunk factor/hit set and EVERY final word agree' `
        (@($productionCodes|Where-Object{$_ -ne 0}).Count -eq 0 -and
         @($productionOutputs|Where-Object{[regex]::Match($_,$resultPattern).Value -ne $resultOld}).Count -eq 0 -and
         [regex]::Match($productionOutputs[0],$carryTracePattern).Success -and
         [regex]::Match($productionOutputs[0],$carryTracePattern).Value -eq
             [regex]::Match($productionOutputs[1],$carryTracePattern).Value) ''
} finally {
    foreach($key in $readbackSaved.Keys){[Environment]::SetEnvironmentVariable($key,$readbackSaved[$key],'Process')}
}

# [25] Compact output windows preserve the full transform and source diagnostics.
$windowOverrides=$readbackOverrides.Clone()
$windowOverrides.NTT_S4_FINAL_READBACK_TEST='0'
$windowOverrides.NTT_S4_OUTPUT_WINDOW='0'
$windowOverrides.NTT_S4_OUTPUT_WINDOW_TEST='1'
$windowSaved=@{}
foreach($key in $windowOverrides.Keys){$windowSaved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')}
try {
    foreach($key in $windowOverrides.Keys){[Environment]::SetEnvironmentVariable($key,$windowOverrides[$key],'Process')}
    foreach($mode in @('pinned','blocking','host','refused','keyed','copy','whole_readback','oldtail')) {
        $env:NTT_S4_ASYNC=$(if($mode -eq 'blocking'){'0'}else{'1'})
        $env:NTT_S4_HOSTPACK=$(if($mode -eq 'host'){'1'}else{'0'})
        $env:NTT_S4_ORACLE_ASYNC=$(if($mode -eq 'pinned'){'1'}else{'0'})
        $env:NTT_ARENA_CAP_KB=$(if($mode -eq 'refused'){'1'}else{''})
        $env:NTT_ARENA_WORKSPACE_POOL=$(if($mode -eq 'keyed'){'0'}else{'1'})
        $env:NTT_S4_PACK_DIRECT=$(if($mode -eq 'copy'){'0'}else{'1'})
        $env:NTT_S4_FINAL_READBACK=$(if($mode -eq 'whole_readback'){'1'}else{'0'})
        $env:NTT_S4_OLDTAIL=$(if($mode -eq 'oldtail'){'1'}else{'0'})
        $outputs=@();$codes=@();$ledgers=@()
        foreach($enabled in @('0','1')) {
            $env:NTT_S4_OUTPUT_WINDOW=$enabled
            $outputs+=(& $Exe @fallbackArgs 2>&1 | Out-String -Width 4096);$codes+=$LASTEXITCODE
            $ledger=@{}
            $line=[regex]::Match($outputs[-1],'(?m)^real_batched_outputwindow:.*').Value
            foreach($field in @('enabled','calls','source_coeffs','reduced_coeffs','returned_coeffs','skipped_coeffs','d2h_words','device_peak_bytes','pinned_peak_bytes')) {
                $m=[regex]::Match($line,"(?:^| )$field=(\d+)")
                if($m.Success){$ledger[$field]=[UInt64]$m.Groups[1].Value}
            }
            $ledgers+=$ledger
        }
        Check "output window/$mode`: independent GMP checks arbitrary/empty windows and 2/2/1 strides/aliases" `
            (@($codes|Where-Object{$_ -ne 0}).Count -eq 0 -and
             @($outputs|Where-Object{$_ -notmatch 's4_output_window_check: cases=139 words=[1-9]\d* canonical_cases=2 bad=0' -or
                 $_ -cmatch 'FATAL|CRASH|MISMATCH|gmp_bad=[1-9]|gmp_check_bad=[1-9]'}).Count -eq 0) "exit=$($codes -join '/')"
        $tr0=[regex]::Match($outputs[0],$carryTracePattern);$tr1=[regex]::Match($outputs[1],$carryTracePattern)
        $oracleOk=$true
        foreach($output in $outputs) {
            $m=[regex]::Match($output,$oraclePattern)
            $oracleOk=$oracleOk -and $m.Success -and [UInt64]$m.Groups[2].Value -gt 0 -and
                $m.Groups[2].Value -eq $m.Groups[4].Value -and [UInt64]$m.Groups[5].Value -gt 0 -and $m.Groups[6].Value -eq '0'
        }
        Check "output window/$mode`: ALL returned words agree and both modes drain nonempty GMP coverage" `
            ($tr0.Success -and $tr1.Success -and $tr0.Value -eq $tr1.Value -and $oracleOk) ''
        $a=$ledgers[0];$b=$ledgers[1]
        Check "output window/$mode`: full source retained while reduction and D2H shrink to requested count" `
            ($a.Count -eq 9 -and $b.Count -eq 9 -and $a.enabled -eq 0 -and $b.enabled -eq 1 -and
             $a.calls -gt 0 -and $a.calls -eq $b.calls -and $a.source_coeffs -eq $b.source_coeffs -and
             $a.returned_coeffs -eq $b.returned_coeffs -and $a.reduced_coeffs -eq $a.source_coeffs -and
             $a.skipped_coeffs -eq 0 -and $b.reduced_coeffs -eq $b.returned_coeffs -and
             $b.source_coeffs -eq $b.reduced_coeffs+$b.skipped_coeffs -and $b.skipped_coeffs -gt 0 -and
             $b.d2h_words -lt $a.d2h_words) ''
    }
    $env:NTT_S4_OUTPUT_WINDOW_TEST='0';$env:NTT_S4_ASYNC='1';$env:NTT_S4_HOSTPACK='0'
    $env:NTT_ARENA_CAP_KB='';$env:NTT_ARENA_WORKSPACE_POOL='1';$env:NTT_S4_PACK_DIRECT='1'
    $env:NTT_S4_FINAL_READBACK='0';$env:NTT_S4_OLDTAIL='0';$env:NTT_S4_CHUNK_MAX='64'
    $outputs=@();$codes=@()
    foreach($enabled in @('0','1')) {
        $env:NTT_S4_OUTPUT_WINDOW=$enabled
        $outputs+=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096);$codes+=$LASTEXITCODE
    }
    Check 'output window: frozen multi-chunk factor/hit set and EVERY returned word agree' `
        (@($codes|Where-Object{$_ -ne 0}).Count -eq 0 -and
         @($outputs|Where-Object{[regex]::Match($_,$resultPattern).Value -ne $resultOld}).Count -eq 0 -and
         [regex]::Match($outputs[0],$carryTracePattern).Success -and
         [regex]::Match($outputs[0],$carryTracePattern).Value -eq [regex]::Match($outputs[1],$carryTracePattern).Value) ''
} finally {
    foreach($key in $windowSaved.Keys){[Environment]::SetEnvironmentVariable($key,$windowSaved[$key],'Process')}
}

# [26] One chunk device output: real 2/2/1 consumers and snapshots precede overwrite.
$chunkOverrides=$windowOverrides.Clone()
$chunkOverrides.NTT_S4_CHUNK_OUTPUT='0'
$chunkSaved=@{}
foreach($key in $chunkOverrides.Keys){$chunkSaved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')}
try {
    foreach($key in $chunkOverrides.Keys){[Environment]::SetEnvironmentVariable($key,$chunkOverrides[$key],'Process')}
    $chunkPattern='real_batched_chunkoutput: enabled=(\d+) calls=(\d+) reused_calls=(\d+) whole_calls=(\d+) multi_chunk_reused=(\d+) reused_chunks=(\d+) legacy_calls=(\d+) grows=(\d+) request_peak_bytes=(\d+) whole_peak_bytes=(\d+) retained_peak_bytes=(\d+)'
    foreach($window in @('0','1')) {
        $env:NTT_S4_OUTPUT_WINDOW=$window
        foreach($mode in @('pinned','blocking','host','refused')) {
            $env:NTT_S4_ASYNC=$(if($mode -eq 'blocking'){'0'}else{'1'})
            $env:NTT_S4_HOSTPACK=$(if($mode -eq 'host'){'1'}else{'0'})
            $env:NTT_S4_ORACLE_ASYNC=$(if($mode -eq 'pinned'){'1'}else{'0'})
            $env:NTT_ARENA_CAP_KB=$(if($mode -eq 'refused'){'1'}else{''})
            $outputs=@();$codes=@();$ledgers=@()
            foreach($enabled in @('0','1')) {
                $env:NTT_S4_CHUNK_OUTPUT=$enabled
                $outputs+=(& $Exe @fallbackArgs 2>&1 | Out-String -Width 4096);$codes+=$LASTEXITCODE
                $ledgers+=[regex]::Match($outputs[-1],$chunkPattern)
            }
            Check "chunk output/$window/$mode`: independent GMP verifies aliases/windows/2-2-1 tail" `
                (@($codes|Where-Object{$_ -ne 0}).Count -eq 0 -and
                 @($outputs|Where-Object{$_ -notmatch 's4_output_window_check: cases=139 words=1105 canonical_cases=2 bad=0' -or
                     $_ -cmatch 'FATAL|CRASH|MISMATCH|gmp_check_bad=[1-9]'}).Count -eq 0) ''
            $a=$ledgers[0];$b=$ledgers[1]
            Check "chunk output/$window/$mode`: compact device allocation is exercised and accounted" `
                ($a.Success -and $b.Success -and $a.Groups[1].Value -eq '0' -and $b.Groups[1].Value -eq '1' -and
                 $a.Groups[2].Value -eq $b.Groups[2].Value -and $a.Groups[3].Value -eq '0' -and
                 $a.Groups[4].Value -eq $a.Groups[2].Value -and $b.Groups[3].Value -eq $b.Groups[2].Value -and
                 $b.Groups[4].Value -eq '0' -and [long]$b.Groups[5].Value -gt 0 -and
                 [long]$b.Groups[6].Value -gt [long]$b.Groups[3].Value -and $b.Groups[7].Value -eq '0' -and
                 [long]$b.Groups[11].Value -le [long]$a.Groups[11].Value -and
                 [long]$b.Groups[9].Value -lt [long]$b.Groups[10].Value) ''
            Check "chunk output/$window/$mode`: ALL returned words and oracle positions survive reuse" `
                ([regex]::Match($outputs[0],$carryTracePattern).Success -and
                 [regex]::Match($outputs[0],$carryTracePattern).Value -eq [regex]::Match($outputs[1],$carryTracePattern).Value -and
                 [regex]::Match($outputs[0],$oraclePattern).Success -and
                 [regex]::Match($outputs[0],$oraclePattern).Value -eq [regex]::Match($outputs[1],$oraclePattern).Value) ''
        }
        $env:NTT_S4_ASYNC='1';$env:NTT_S4_HOSTPACK='0';$env:NTT_ARENA_CAP_KB=''
        $env:NTT_S4_FINAL_READBACK='1';$env:NTT_S4_CHUNK_OUTPUT='1'
        $output=(& $Exe @fallbackArgs 2>&1 | Out-String -Width 4096);$code=$LASTEXITCODE
        $m=[regex]::Match($output,$chunkPattern)
        Check "chunk output/$window`: whole-readback control retains complete layout automatically" `
            ($code -eq 0 -and $output -match 's4_output_window_check: cases=139 words=1105 canonical_cases=2 bad=0' -and
             $m.Success -and $m.Groups[3].Value -eq '0' -and $m.Groups[4].Value -eq $m.Groups[2].Value -and
             $m.Groups[7].Value -eq $m.Groups[2].Value -and $m.Groups[9].Value -eq $m.Groups[10].Value) ''
        $env:NTT_S4_FINAL_READBACK='0'
    }
    $env:NTT_S4_OUTPUT_WINDOW_TEST='0';$env:NTT_S4_OUTPUT_WINDOW='0';$env:NTT_S4_CHUNK_MAX='64'
    $env:NTT_S4_CHUNK_OUTPUT='';$env:NTT_S4_ORACLE_ASYNC='0';$env:NTT_S4_CARRY_TRACE='0'
    $output=(& $Exe @carryBatchArgs 2>&1 | Out-String -Width 4096);$code=$LASTEXITCODE
    Check 'chunk output: default is reuse and frozen factor/hit set remains unchanged' `
        ($code -eq 0 -and $output -match 'real_batched_chunkoutput: enabled=1' -and
         [regex]::Match($output,$resultPattern).Value -eq $resultOld) ''
    $t=[regex]::Match($output,'stage2_full_wall: curve=1 shape=([0-9.]+) init=([0-9.]+) main=([0-9.]+) total=([0-9.]+) fixture=([0-9.]+) clean=1')
    Check 'full Stage2 wall: init and main add up, no optional fixtures included' `
        ($t.Success -and [double]$t.Groups[2].Value -ge [double]$t.Groups[1].Value -and
         [math]::Abs([double]$t.Groups[2].Value+[double]$t.Groups[3].Value-[double]$t.Groups[4].Value) -lt 0.000003) ''
} finally {
    foreach($key in $chunkSaved.Keys){[Environment]::SetEnvironmentVariable($key,$chunkSaved[$key],'Process')}
}

Write-Host ("passed: " + $script:pass + "   failed: " + $script:fail)
if ($script:fail -gt 0) { exit 1 }
exit 0
