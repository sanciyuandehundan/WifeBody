param(
    [int]$DurationSeconds = 0,
    [int]$IntervalMilliseconds = 100,
    [switch]$SummaryOnly
)

$source = @'
using System;
using System.Runtime.InteropServices;

public enum EDataFlow
{
    Render = 0,
    Capture = 1,
    All = 2
}

public enum ERole
{
    Console = 0,
    Multimedia = 1,
    Communications = 2
}

[ComImport]
[Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
internal class MMDeviceEnumeratorComObject
{
}

[ComImport]
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IMMDeviceEnumerator
{
    [PreserveSig]
    int EnumAudioEndpoints(EDataFlow dataFlow, uint stateMask, IntPtr devices);

    [PreserveSig]
    int GetDefaultAudioEndpoint(
        EDataFlow dataFlow,
        ERole role,
        out IMMDevice endpoint
    );

    [PreserveSig]
    int GetDevice([MarshalAs(UnmanagedType.LPWStr)] string id, out IMMDevice device);

    [PreserveSig]
    int RegisterEndpointNotificationCallback(IntPtr client);

    [PreserveSig]
    int UnregisterEndpointNotificationCallback(IntPtr client);
}

[ComImport]
[Guid("D666063F-1587-4E43-81F1-B948E807363F")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IMMDevice
{
    [PreserveSig]
    int Activate(ref Guid iid, uint context, IntPtr activationParams, out IntPtr instance);

    [PreserveSig]
    int OpenPropertyStore(uint access, out IntPtr properties);

    [PreserveSig]
    int GetId([MarshalAs(UnmanagedType.LPWStr)] out string id);

    [PreserveSig]
    int GetState(out uint state);
}

[ComImport]
[Guid("5CDF2C82-841E-4546-9722-0CF74078229A")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IAudioEndpointVolume
{
    [PreserveSig] int RegisterControlChangeNotify(IntPtr notify);
    [PreserveSig] int UnregisterControlChangeNotify(IntPtr notify);
    [PreserveSig] int GetChannelCount(out uint count);
    [PreserveSig] int SetMasterVolumeLevel(float levelDb, IntPtr context);
    [PreserveSig] int SetMasterVolumeLevelScalar(float level, IntPtr context);
    [PreserveSig] int GetMasterVolumeLevel(out float levelDb);
    [PreserveSig] int GetMasterVolumeLevelScalar(out float level);
    [PreserveSig] int SetChannelVolumeLevel(uint channel, float levelDb, IntPtr context);
    [PreserveSig] int SetChannelVolumeLevelScalar(uint channel, float level, IntPtr context);
    [PreserveSig] int GetChannelVolumeLevel(uint channel, out float levelDb);
    [PreserveSig] int GetChannelVolumeLevelScalar(uint channel, out float level);
    [PreserveSig] int SetMute([MarshalAs(UnmanagedType.Bool)] bool mute, IntPtr context);
    [PreserveSig] int GetMute([MarshalAs(UnmanagedType.Bool)] out bool mute);
    [PreserveSig] int GetVolumeStepInfo(out uint step, out uint stepCount);
    [PreserveSig] int VolumeStepUp(IntPtr context);
    [PreserveSig] int VolumeStepDown(IntPtr context);
    [PreserveSig] int QueryHardwareSupport(out uint mask);
    [PreserveSig] int GetVolumeRange(out float minDb, out float maxDb, out float incrementDb);
}

public static class WindowsAudioDefaults
{
    public static string GetId(EDataFlow flow, ERole role)
    {
        IMMDeviceEnumerator enumerator = null;
        IMMDevice endpoint = null;
        try
        {
            enumerator = (IMMDeviceEnumerator)new MMDeviceEnumeratorComObject();
            int hr = enumerator.GetDefaultAudioEndpoint(flow, role, out endpoint);
            if (hr != 0 || endpoint == null)
            {
                return "HRESULT:" + hr.ToString("X8");
            }
            string id;
            hr = endpoint.GetId(out id);
            return hr == 0 ? id : "HRESULT:" + hr.ToString("X8");
        }
        finally
        {
            if (endpoint != null && Marshal.IsComObject(endpoint))
            {
                Marshal.ReleaseComObject(endpoint);
            }
            if (enumerator != null && Marshal.IsComObject(enumerator))
            {
                Marshal.ReleaseComObject(enumerator);
            }
        }
    }

    public static string GetVolumeState(EDataFlow flow, ERole role)
    {
        IMMDeviceEnumerator enumerator = null;
        IMMDevice endpoint = null;
        IAudioEndpointVolume volume = null;
        IntPtr instance = IntPtr.Zero;
        try
        {
            enumerator = (IMMDeviceEnumerator)new MMDeviceEnumeratorComObject();
            int hr = enumerator.GetDefaultAudioEndpoint(flow, role, out endpoint);
            if (hr != 0 || endpoint == null)
            {
                return "HRESULT:" + hr.ToString("X8");
            }
            Guid iid = typeof(IAudioEndpointVolume).GUID;
            hr = endpoint.Activate(ref iid, 23, IntPtr.Zero, out instance);
            if (hr != 0 || instance == IntPtr.Zero)
            {
                return "HRESULT:" + hr.ToString("X8");
            }
            volume = (IAudioEndpointVolume)Marshal.GetObjectForIUnknown(instance);
            float scalar;
            bool muted;
            int volumeHr = volume.GetMasterVolumeLevelScalar(out scalar);
            int muteHr = volume.GetMute(out muted);
            if (volumeHr != 0 || muteHr != 0)
            {
                return "HRESULT:" + volumeHr.ToString("X8") + "/" + muteHr.ToString("X8");
            }
            return scalar.ToString("0.0000", System.Globalization.CultureInfo.InvariantCulture)
                + "|muted=" + muted.ToString().ToLowerInvariant();
        }
        finally
        {
            if (volume != null && Marshal.IsComObject(volume))
            {
                Marshal.ReleaseComObject(volume);
            }
            if (instance != IntPtr.Zero)
            {
                Marshal.Release(instance);
            }
            if (endpoint != null && Marshal.IsComObject(endpoint))
            {
                Marshal.ReleaseComObject(endpoint);
            }
            if (enumerator != null && Marshal.IsComObject(enumerator))
            {
                Marshal.ReleaseComObject(enumerator);
            }
        }
    }
}
'@

if (-not ('WindowsAudioDefaults' -as [type])) {
    Add-Type -TypeDefinition $source -Language CSharp
}

function Get-AudioDefaultSnapshot {
    $snapshot = [ordered]@{
        timestamp = [DateTimeOffset]::Now.ToUnixTimeMilliseconds()
    }
    foreach ($flow in @([EDataFlow]::Render, [EDataFlow]::Capture)) {
        foreach ($role in @([ERole]::Console, [ERole]::Multimedia, [ERole]::Communications)) {
            $key = "$($flow.ToString().ToLower())_$($role.ToString().ToLower())"
            $snapshot[$key] = [WindowsAudioDefaults]::GetId($flow, $role)
            $snapshot["${key}_volume"] = [WindowsAudioDefaults]::GetVolumeState($flow, $role)
        }
    }
    [pscustomobject]$snapshot
}

if ($DurationSeconds -le 0) {
    Get-AudioDefaultSnapshot | ConvertTo-Json -Compress
    exit 0
}

$deadline = [DateTime]::UtcNow.AddSeconds($DurationSeconds)
$snapshots = [System.Collections.Generic.List[object]]::new()
while ([DateTime]::UtcNow -lt $deadline) {
    $snapshots.Add((Get-AudioDefaultSnapshot))
    Start-Sleep -Milliseconds $IntervalMilliseconds
}
if (-not $SummaryOnly) {
    $snapshots | ConvertTo-Json -Compress
    exit 0
}

$summary = [ordered]@{
    samples = $snapshots.Count
    changed = $false
    transitions = [System.Collections.Generic.List[object]]::new()
}
foreach ($key in @(
    'render_console',
    'render_multimedia',
    'render_communications',
    'capture_console',
    'capture_multimedia',
    'capture_communications'
)) {
    $values = @($snapshots | ForEach-Object { $_.$key } | Select-Object -Unique)
    $summary[$key] = $values
    if ($values.Count -gt 1) {
        $summary.changed = $true
    }
}
$previousSignature = $null
foreach ($snapshot in $snapshots) {
    $signature = @(
        $snapshot.render_console,
        $snapshot.render_multimedia,
        $snapshot.render_communications,
        $snapshot.capture_console,
        $snapshot.capture_multimedia,
        $snapshot.capture_communications
    ) -join '|'
    if ($signature -ne $previousSignature) {
        $summary.transitions.Add($snapshot)
        $previousSignature = $signature
    }
}
[pscustomobject]$summary | ConvertTo-Json -Compress
