# Creates the successor of the Quest app's release signing key and the proof that
# the current key hands over to it (APK Signature Scheme v3 key rotation).
#
#   pwsh -File scripts\build\rotate_quest_signing_key.ps1
#
# Why: a self-signed APK key cannot be revoked. What Android offers instead is a
# signed hand-over: the release is then signed by both keys, a device that knows
# the old key installs it as an ordinary update, and from that update on the
# device accepts the new key only. Run this once, when the current key has to be
# retired.
#
# What it writes, all beside the Gradle project and none of it ever published
# (.gitignore and tools_dev/make_github_release.py leave them out):
#   sylc-release-v2.keystore   the new key
#   sylc-release.lineage       the hand-over, signed by the current key
#   keystore.properties        gains the "rotated*" entries the build reads
#
# The password is asked for here and typed by the person who owns the key.
# Losing the new key or its password means no further update of the installed
# app is possible: keep a copy of the four files somewhere safe.
param(
    [string]$QuestDir = (Join-Path (Split-Path (Split-Path $PSScriptRoot)) 'quest_app_native'),
    [string]$NewKeystoreName = 'sylc-release-v2.keystore',
    [string]$LineageName = 'sylc-release.lineage',
    [int]$ValidityDays = 10000
)
$ErrorActionPreference = 'Stop'

function Read-Properties([string]$path) {
    $map = [ordered]@{}
    foreach ($line in Get-Content -LiteralPath $path -Encoding utf8) {
        if ($line -match '^\s*[#!]' -or $line -notmatch '^\s*([^=:\s]+)\s*[=:]\s?(.*)$') { continue }
        $key = $Matches[1]; $raw = $Matches[2]
        $value = [regex]::Replace($raw, '\\u([0-9a-fA-F]{4})|\\(.)', {
            param($m) if ($m.Groups[1].Success) { [string][char][Convert]::ToInt32($m.Groups[1].Value, 16) } else { $m.Groups[2].Value } })
        $map[$key] = $value
    }
    $map
}

# java.util.Properties reads this file as ISO-8859-1 with backslash escapes.
function ConvertTo-PropertyValue([string]$value) {
    $out = [System.Text.StringBuilder]::new()
    $index = 0
    foreach ($ch in $value.ToCharArray()) {
        $code = [int]$ch
        if ($ch -eq '\') { [void]$out.Append('\\') }
        elseif ($ch -eq ' ' -and $index -eq 0) { [void]$out.Append('\ ') }
        elseif ($ch -in '#', '!', '=', ':') { [void]$out.Append('\').Append($ch) }
        elseif ($code -lt 0x20 -or $code -gt 0x7e) { [void]$out.Append('\u' + $code.ToString('x4')) }
        else { [void]$out.Append($ch) }
        $index++
    }
    $out.ToString()
}

function Find-Keytool {
    $candidates = @(
        (Join-Path $env:ProgramFiles 'Android\Android Studio\jbr\bin\keytool.exe'),
        $(if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME 'bin\keytool.exe' }),
        (Get-Command keytool -ErrorAction SilentlyContinue | ForEach-Object Source)
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
    if (-not $candidates) { throw 'keytool not found: install Android Studio or a JDK.' }
    @($candidates)[0]
}

function Find-Apksigner([string]$questDir) {
    $roots = @($env:ANDROID_HOME, $env:ANDROID_SDK_ROOT, (Join-Path $env:LOCALAPPDATA 'Android\Sdk'))
    $local = Join-Path $questDir 'local.properties'
    if (Test-Path -LiteralPath $local) { $roots += (Read-Properties $local)['sdk.dir'] }
    foreach ($root in $roots | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ 'build-tools')) }) {
        $tools = Get-ChildItem -LiteralPath (Join-Path $root 'build-tools') -Directory |
            Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'apksigner.bat') } |
            Sort-Object { [version](($_.Name -replace '[^\d.]', '') -replace '\.+$', '') } | Select-Object -Last 1
        if ($tools) { return (Join-Path $tools.FullName 'apksigner.bat') }
    }
    throw 'apksigner not found: install the Android SDK build-tools.'
}

# A PKCS12 password outside ASCII is read differently by keytool, apksigner and
# Gradle ("Password is not ASCII" at signing time, long after the key exists).
function Test-PasswordIsPortable([string]$password) { $password -cmatch '^[\x21-\x7e]([\x20-\x7e]*[\x21-\x7e])?$' }

function Read-NewPassword {
    if ($env:SYLC_NEW_KEY_PASSWORD) {   # unattended runs
        if (-not (Test-PasswordIsPortable $env:SYLC_NEW_KEY_PASSWORD) -or $env:SYLC_NEW_KEY_PASSWORD.Length -lt 8) {
            throw 'SYLC_NEW_KEY_PASSWORD must be 8 or more unaccented characters (letters, digits, punctuation).'
        }
        return $env:SYLC_NEW_KEY_PASSWORD
    }
    while ($true) {
        $first = Read-Host -AsSecureString 'Password for the NEW key (8 characters or more)'
        $again = Read-Host -AsSecureString 'Type it again'
        $a = [System.Net.NetworkCredential]::new('', $first).Password
        $b = [System.Net.NetworkCredential]::new('', $again).Password
        if ($a -cne $b) { Write-Host 'The two entries differ.' -ForegroundColor Yellow; continue }
        if ($a.Length -lt 8) { Write-Host 'Too short.' -ForegroundColor Yellow; continue }
        if (-not (Test-PasswordIsPortable $a)) {
            Write-Host 'Unaccented letters, digits and punctuation only, no space at either end.' -ForegroundColor Yellow; continue
        }
        return $a
    }
}

function Get-CertificateLine([string]$keytool, [string]$store, [string]$passwordVariable, [string]$pattern) {
    $text = & $keytool '-J-Duser.language=en' -list -v -keystore $store "-storepass:env" $passwordVariable 2>&1
    if ($LASTEXITCODE -ne 0) { throw "keytool could not open $store (wrong password?)" }
    (@($text) | ForEach-Object { "$_".Trim() } | Where-Object { $_ -match $pattern } | Select-Object -First 1)
}

$oldStore = Join-Path $QuestDir 'sylc-release.keystore'
$propsPath = Join-Path $QuestDir 'keystore.properties'
$newStore = Join-Path $QuestDir $NewKeystoreName
$lineage = Join-Path $QuestDir $LineageName
if (-not (Test-Path -LiteralPath $oldStore)) { throw "current key not found: $oldStore" }
if (-not (Test-Path -LiteralPath $propsPath)) { throw "keystore.properties not found beside it: $propsPath" }
$props = Read-Properties $propsPath
if (-not $props['storePassword']) { throw 'keystore.properties has no storePassword for the current key.' }
if ($props['rotatedStoreFile'] -or (Test-Path -LiteralPath $newStore) -or (Test-Path -LiteralPath $lineage)) {
    throw "a rotation is already in place here ($NewKeystoreName / $LineageName): nothing was changed."
}
$alias = if ($props['keyAlias']) { $props['keyAlias'] } else { 'sylc' }
$keytool = Find-Keytool
$apksigner = Find-Apksigner $QuestDir

try {
    $env:SYLC_OLD_STORE_PW = $props['storePassword']
    $env:SYLC_OLD_KEY_PW = if ($props['keyPassword']) { $props['keyPassword'] } else { $props['storePassword'] }
    $owner = Get-CertificateLine $keytool $oldStore 'SYLC_OLD_STORE_PW' '^Owner:'
    $dname = ($owner -replace '^Owner:\s*', '')
    if (-not $dname) { throw 'could not read the current certificate.' }
    Write-Host "Current key : $dname"
    Write-Host ("              " + (Get-CertificateLine $keytool $oldStore 'SYLC_OLD_STORE_PW' '^SHA256:'))

    $env:SYLC_NEW_PW = Read-NewPassword

    & $keytool -genkeypair -storetype PKCS12 -keystore $newStore -alias $alias `
        -keyalg RSA -keysize 4096 -sigalg SHA384withRSA -validity $ValidityDays -dname $dname `
        "-storepass:env" SYLC_NEW_PW "-keypass:env" SYLC_NEW_PW 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $newStore)) { throw 'keytool did not create the new key.' }

    $rotation = & $apksigner rotate --out $lineage `
        --old-signer --ks $oldStore --ks-key-alias $alias --ks-pass env:SYLC_OLD_STORE_PW --key-pass env:SYLC_OLD_KEY_PW `
        --new-signer --ks $newStore --ks-key-alias $alias --ks-pass env:SYLC_NEW_PW --key-pass env:SYLC_NEW_PW 2>&1
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $lineage)) {
        Remove-Item -LiteralPath $newStore -Force -ErrorAction SilentlyContinue
        throw "apksigner did not write the hand-over: $(@($rotation) -join ' ')"
    }

    $existing = Get-Content -LiteralPath $propsPath -Raw -Encoding utf8
    $block = @(
        '',
        "# Successor key, created $(Get-Date -Format yyyy-MM-dd) by scripts/build/rotate_quest_signing_key.ps1.",
        '# The release is signed by the key above AND by this one, with the hand-over.',
        "rotatedStoreFile=$(ConvertTo-PropertyValue $NewKeystoreName)",
        "rotatedStorePassword=$(ConvertTo-PropertyValue $env:SYLC_NEW_PW)",
        "rotatedKeyAlias=$(ConvertTo-PropertyValue $alias)",
        "rotatedKeyPassword=$(ConvertTo-PropertyValue $env:SYLC_NEW_PW)",
        "rotatedLineageFile=$(ConvertTo-PropertyValue $LineageName)",
        ''
    ) -join "`n"
    [IO.File]::WriteAllText($propsPath, ($existing.TrimEnd("`r", "`n") + "`n" + $block), [Text.UTF8Encoding]::new($false))

    Write-Host "New key     : $dname"
    Write-Host ("              " + (Get-CertificateLine $keytool $newStore 'SYLC_NEW_PW' '^SHA256:'))
    Write-Host ''
    Write-Host "Written in $QuestDir :" -ForegroundColor Green
    Write-Host "  $NewKeystoreName, $LineageName, keystore.properties (rotated* entries)"
    Write-Host 'Keep a copy of these, with sylc-release.keystore, somewhere safe: without the new key'
    Write-Host 'and its password the installed app can no longer be updated.'
}
finally {
    Remove-Item Env:SYLC_OLD_STORE_PW, Env:SYLC_OLD_KEY_PW, Env:SYLC_NEW_PW -ErrorAction SilentlyContinue
}
